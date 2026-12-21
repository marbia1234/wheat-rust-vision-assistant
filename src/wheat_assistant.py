"""Wheat rust vision assistant: vision tools (classifier, segmentation, severity, uncertainty), RAG, topic guard and agent."""
import json, re, time, hashlib
from pathlib import Path
import numpy as np, cv2
try:                                   # PyTorch is needed only for the GPU / PyTorch vision tools; the edge app runs ONNX models without it
    import torch, timm
    _no_grad = torch.no_grad()
except ImportError:
    torch = timm = None
    def _no_grad(f): return f
from PIL import Image, ImageOps
Image.MAX_IMAGE_PIXELS = None

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
SEG_W, SEG_H, PATCH = 768, 512, 224
ROWS, COLS = ['top', 'middle', 'bottom'], ['left', 'centre', 'right']
DISEASES = ['healthy', 'septoria', 'rust']
LEVELS = [(0, 1, 'none'), (1, 10, 'low'), (10, 30, 'moderate'), (30, 101, 'high')]     # % of leaf area infected
VEG_HUE, VEG_SV = (20, 95), 35                                                          # plant-coloured pixels (OpenCV HSV)
STOP = set('''a an the and or of to in on at for with by from is are was were be been being this that these those it its as
into than then there their they them can could should would may might will shall not no yes do does did have has had which
what when where who how why your you our we i if also more most less very such any some each other only about over after
before during under between per same both either'''.split())


def severity_level(pct):
    return next(n for lo, hi, n in LEVELS if lo <= pct < hi)


def location_word(cy, cx):
    r, c = ROWS[min(int(cy * 3), 2)], COLS[min(int(cx * 3), 2)]
    return 'centre' if (r == 'middle' and c == 'centre') else f'{r}-{c}'


def norm(img):
    return torch.from_numpy(((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())


def read_photo(path):
    """Photo as an RGB array in landscape orientation, and whether it was turned."""
    img = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    if img.size[1] > img.size[0]:
        return np.asarray(img.transpose(Image.ROTATE_90)), True
    return np.asarray(img), False


class VisionTools:
    """Classifier, segmentation, severity and uncertainty for one photo.

    seg: {fold: (unet_ckpt, dinov2_ckpt, threshold)}; cls: {fold: (ckpt, threshold)} or None;
    flags: {fold: (caution_cut, not_sure_cut)} for the disagreement score.
    rule: how the photo decision is made: 'classifier', 'segmentation' or 'both' (rust only if both tools find rust).
    disease: {fold: ckpt} of the healthy / septoria / rust classifier trained on Mendeley (whole photo), or None.
      If it calls the photo septoria (probability >= septoria_min), the decision is 'septoria' instead of rust / no rust.
      If it is very sure the leaf is healthy (healthy >= healthy_min), a 'rust' result becomes 'no rust' (rule R3, chosen in the
      healthy-rule check with limits fixed before the results were seen). healthy_min=None switches this off.
    The models of the folds passed to analyze() are averaged (one fold for fair evaluation, all folds in the app)."""

    def __init__(self, build_seg, seg, flags, cls=None, cls_model='vit_small_patch14_dinov2.lvd142m', rule='both', k_photo=5,
                 photo_rust_pct=0.05, seg_names=('unet__resnet34', 'dinov2__vit_small_patch14_dinov2.lvd142m'),
                 disease=None, disease_model='vit_small_patch14_dinov2.lvd142m', disease_size=392, septoria_min=0.5, abstain=False, device=None,
                 healthy_min=0.9):
        self.healthy_min = healthy_min
        self.abstain = abstain      # True: no diagnosis when the flag is 'not sure'; False: diagnose, with a strong warning
        self.seg_names = seg_names
        self.disease, self.disease_model, self.disease_size, self.septoria_min = disease, disease_model, disease_size, septoria_min
        self.build_seg, self.seg, self.cls, self.cls_model, self.flags = build_seg, seg, cls, cls_model, flags
        self.rule, self.k_photo, self.photo_rust_pct = rule, k_photo, photo_rust_pct
        self.device = device or ('cuda' if torch is not None and torch.cuda.is_available() else 'cpu')
        self.amp = self.device == 'cuda'
        self._cache = {}

    def _load(self, key, make, ckpt):
        if key not in self._cache:
            m = make().to(self.device)
            m.load_state_dict(torch.load(ckpt, map_location=self.device)); self._cache[key] = m.eval()
        return self._cache[key]

    def _seg_models(self, fold):
        u, d, _ = self.seg[fold]
        return (self._load(('U', fold), lambda: self.build_seg(self.seg_names[0], pretrained=False), u),
                self._load(('D', fold), lambda: self.build_seg(self.seg_names[1], pretrained=False), d))

    def _cls_model(self, fold):
        ck, _ = self.cls[fold]
        return self._load(('C', fold), lambda: timm.create_model(self.cls_model, pretrained=False, num_classes=1, img_size=PATCH), ck)

    @_no_grad
    def segment_probs(self, img, folds):
        x = norm(np.asarray(Image.fromarray(img).resize((SEG_W, SEG_H), Image.BILINEAR)))[None].to(self.device)
        pu, pd_ = [], []
        for f in folds:
            U, D = self._seg_models(f)
            with torch.autocast('cuda', enabled=self.amp):
                pu.append(torch.sigmoid(U(x)).float()[0, 0].cpu().numpy()); pd_.append(torch.sigmoid(D(x)).float()[0, 0].cpu().numpy())
        return np.mean(pu, 0), np.mean(pd_, 0)

    @_no_grad
    def classify(self, img, folds):
        H, W = img.shape[:2]; Hp, Wp = -(-H // PATCH) * PATCH, -(-W // PATCH) * PATCH
        pad = np.zeros((Hp, Wp, 3), np.uint8); pad[:H, :W] = img
        tiles = pad.reshape(Hp // PATCH, PATCH, Wp // PATCH, PATCH, 3).transpose(0, 2, 1, 3, 4).reshape(-1, PATCH, PATCH, 3)
        votes = []
        for f in folds:
            m, thr = self._cls_model(f), self.cls[f][1]; p = []
            for s in range(0, len(tiles), 256):
                xb = torch.stack([norm(t) for t in tiles[s:s + 256]]).to(self.device)
                with torch.autocast('cuda', enabled=self.amp):
                    p.append(torch.sigmoid(m(xb)).float()[:, 0].cpu().numpy())
            p = np.concatenate(p); votes.append(int((p >= thr).sum()))
        n = int(round(np.mean(votes)))
        return dict(rust_patches=n, patches=len(tiles), rust=n >= self.k_photo)

    @_no_grad
    def disease_probs(self, img, dfolds):
        """Whole photo -> probabilities of healthy / septoria / rust (same resizing as in training)."""
        s = int(self.disease_size * 1.15)
        x = cv2.resize(np.asarray(Image.fromarray(img).resize((s, s), Image.BILINEAR)), (self.disease_size,) * 2, interpolation=cv2.INTER_AREA)
        x = norm(x)[None].to(self.device); ps = []
        for f in dfolds:
            m = self._load(('M', f), lambda: timm.create_model(self.disease_model, pretrained=False, num_classes=3, img_size=self.disease_size),
                           self.disease[f])
            with torch.autocast('cuda', enabled=self.amp):
                ps.append(torch.softmax(m(x).float(), 1)[0].cpu().numpy())
        p = np.mean(ps, 0)
        return dict(healthy=round(float(p[0]), 3), septoria=round(float(p[1]), 3), rust=round(float(p[2]), 3), top=DISEASES[int(p.argmax())])

    def analyze(self, photo, folds, overlay_path=None, disease_folds=None):
        t0 = time.time()
        img, turned = read_photo(photo)
        pu, pd_ = self.segment_probs(img, folds)
        thr = float(np.mean([self.seg[f][2] for f in folds]))
        pbar = (pu + pd_) / 2; mask = pbar >= thr
        small = np.asarray(Image.fromarray(img).resize((SEG_W, SEG_H), Image.BILINEAR))
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        plant = (hsv[..., 0] >= VEG_HUE[0]) & (hsv[..., 0] <= VEG_HUE[1]) & (hsv[..., 1] >= VEG_SV) & (hsv[..., 2] >= VEG_SV)
        rust_pct = 100 * mask.mean(); sev = 100 * mask.sum() / max((plant | mask).sum(), 1)
        a, b = pu >= 0.5, pd_ >= 0.5; s = a.sum() + b.sum()
        disagreement = 0.0 if s == 0 else float(1 - 2 * (a & b).sum() / s)
        c1, c2 = (float(np.mean([self.flags[f][i] for f in folds])) for i in (0, 1))
        flag = 'not sure' if disagreement > c2 else ('caution' if disagreement > c1 else 'ok')
        # location (in the photo's original orientation): share of the rust in each cell of a 3 x 3 grid, and separate regions
        m_o = np.rot90(mask, k=-1) if turned else mask; Ho, Wo = m_o.shape
        share = {}
        if m_o.any():
            ys, xs = np.nonzero(m_o)
            cells = np.minimum(ys * 3 // Ho, 2) * 3 + np.minimum(xs * 3 // Wo, 2)
            for c, n in zip(*np.unique(cells, return_counts=True)):
                share[location_word((c // 3 + 0.5) / 3, (c % 3 + 0.5) / 3)] = 100 * n / len(ys)
        n_reg, lab, st, cen = cv2.connectedComponentsWithStats(np.ascontiguousarray(m_o).astype(np.uint8), connectivity=8)
        regions = sorted([dict(pct=100 * st[i, cv2.CC_STAT_AREA] / m_o.size, where=location_word(cen[i][1] / Ho, cen[i][0] / Wo))
                          for i in range(1, n_reg) if 100 * st[i, cv2.CC_STAT_AREA] / m_o.size >= 0.05], key=lambda r: -r['pct'])
        main = [w for w, v in sorted(share.items(), key=lambda kv: -kv[1]) if v >= 15][:3]
        out = dict(image=str(photo), rust_pct_of_photo=round(rust_pct, 2), severity_pct_of_leaf=round(sev, 1), severity_level=severity_level(sev),
                   main_areas=main, n_regions=len(regions), regions=regions[:5], disagreement=round(disagreement, 3), flag=flag, seg_flag=flag,
                   seg_rust=bool(rust_pct >= self.photo_rust_pct), turned=turned, folds=list(folds))
        if self.cls is not None:
            c = self.classify(img, folds); out['classifier'] = c
            out['tools_agree'] = c['rust'] == out['seg_rust']
            out['rust_present'] = {'classifier': c['rust'], 'segmentation': out['seg_rust'], 'both': c['rust'] and out['seg_rust']}[self.rule]
            if not out['tools_agree'] and flag == 'ok':
                out['flag'] = flag = 'caution'
        else:
            out['rust_present'] = out['seg_rust']
        if self.disease is not None:
            out['disease'] = self.disease_probs(np.rot90(img, k=-1).copy() if turned else img,
                                                disease_folds if isinstance(disease_folds, (list, tuple)) else folds)
        if out.get('disease') and out['disease']['septoria'] >= self.septoria_min:
            out['decision'] = 'septoria'
        else:
            out['decision'] = 'not sure' if (flag == 'not sure' and self.abstain) else ('rust' if out['rust_present'] else 'no rust')
            dz = out.get('disease')
            if out['decision'] == 'rust' and dz and self.healthy_min is not None and dz['healthy'] >= self.healthy_min:
                out['decision'], out['healthy_override'] = 'no rust', True     # the disease check is very sure the leaf is healthy
            # the two segmenters disagree about the area, but the separate disease check clearly agrees with the decision: a milder warning
            d = out.get('disease')
            if flag == 'not sure' and d and d[d['top']] >= 0.9 and (d['top'], out['decision']) in {('rust', 'rust'), ('healthy', 'no rust')}:
                out['flag'] = 'caution'
        out['facts'] = self.facts_text(out)
        if overlay_path is not None:
            ov = small.astype(np.float32).copy(); ov[mask] = 0.45 * ov[mask] + 0.55 * np.array([220, 40, 40])
            ov = ov.astype(np.uint8)
            if turned:
                ov = np.rot90(ov, k=-1).copy()
            Image.fromarray(ov).save(overlay_path, quality=92); out['overlay'] = str(overlay_path)
        out['seconds'] = round(time.time() - t0, 2)
        return out

    @staticmethod
    def facts_text(r):
        lines = []
        if 'classifier' in r:
            c = r['classifier']
            lines.append(f"Rust classifier: rust found in {c['rust_patches']} of {c['patches']} small image patches "
                         f"(decision: {'rust present' if c['rust'] else 'no rust'}).")
        lines.append(f"Segmentation: predicted rust covers {r['rust_pct_of_photo']}% of the whole photo and {r['severity_pct_of_leaf']}% of the "
                     f"leaf area; severity level: {r['severity_level']} (none < 1%, low 1-10%, moderate 10-30%, high > 30% of leaf area).")
        if r['main_areas']:
            lines.append(f"Most of the rust is in the {', '.join(r['main_areas'])} part of the photo; {r['n_regions']} separate rust region{'s' if r['n_regions'] != 1 else ''}.")
        else:
            lines.append('No area of the photo has a notable amount of predicted rust.')
        msg = {'ok': 'the two segmentation models agree well', 'caution': 'the two segmentation models partly disagree, so the result is less certain',
               'not sure': 'the two segmentation models disagree strongly; the photo may be unlike the training photos (another disease, a healthy crop, '
                           'a different camera or distance), so the result is not reliable'}[r.get('seg_flag', r['flag'])]
        if r.get('seg_flag') == 'not sure' and r['flag'] == 'caution':
            msg = ('the two segmentation models disagree on the exact rust area, but the separate disease check agrees strongly with the '
                   'decision, so the result is less certain, not unreliable')
        lines.append(f"Model agreement: {msg} (disagreement {r['disagreement']}).")
        if r.get('tools_agree') is False:
            lines.append('The rust classifier and the segmentation models do not agree on whether rust is present, so the result is less certain.')
        if r.get('disease'):
            d = r['disease']
            lines.append(f"Disease check (whole photo; a classifier trained on another wheat leaf dataset to tell healthy leaves, septoria leaf blotch and "
                         f"stripe rust apart): healthy {d['healthy']:.0%}, septoria {d['septoria']:.0%}, rust {d['rust']:.0%}.")
        if r['decision'] == 'septoria':
            lines.append('Overall decision: the photo looks like septoria leaf blotch, another wheat leaf disease, not rust. The rust measurements above '
                         'are probably the septoria spots. An expert should confirm.')
        elif r.get('healthy_override'):
            lines.append('Overall decision: no rust. The disease check is very sure the leaf is healthy, so the small areas marked by the '
                         'segmentation models are probably not rust.')
        else:
            lines.append(f"Overall decision: {r['decision']}.")
        return '\n'.join(lines)


# ---------------------------------------------------------------- RAG
class WheatRAG:
    """Retrieval over the wheat rust documents (chunks of about 300 words with page numbers), nomic-embed-text vectors, cosine similarity."""

    def __init__(self, docs_dir, index_dir, embed, chunk_words=300, overlap_words=60):
        self.docs_dir, self.index_dir, self.embed = Path(docs_dir), Path(index_dir), embed
        self.cw, self.ow = chunk_words, overlap_words
        self.chunks, self.V = None, None

    def _files(self):
        return sorted(p for p in self.docs_dir.rglob('*') if p.suffix.lower() in {'.pdf', '.txt'})

    @staticmethod
    def _pages(path):
        if path.suffix.lower() == '.txt':
            return [(1, path.read_text(errors='ignore'))]
        import fitz
        with fitz.open(path) as d:
            return [(i + 1, pg.get_text()) for i, pg in enumerate(d)]

    def build_or_load(self):
        files = self._files()
        fp = hashlib.md5(('|'.join(f'{p.name}:{p.stat().st_size}' for p in files) + f'|{self.cw}|{self.ow}').encode()).hexdigest()
        meta, cf, vf = self.index_dir / 'index_meta.json', self.index_dir / 'chunks.json', self.index_dir / 'vectors.npy'
        if meta.exists() and cf.exists() and vf.exists() and json.loads(meta.read_text()).get('fingerprint') == fp:
            self.chunks, self.V = json.loads(cf.read_text()), np.load(vf)
            return f'Loaded index: {len(self.chunks)} chunks from {len(files)} documents'
        chunks = []
        for f in files:
            words = []
            for page, text in self._pages(f):
                text = re.sub(r'-\n(\w)', r'\1', text); words += [(w, page) for w in text.split()]
            for start in range(0, max(len(words) - self.ow, 1), self.cw - self.ow):
                part = words[start:start + self.cw]
                if len(part) < 40: continue
                pages = sorted({p for _, p in part})
                chunks.append(dict(doc=f.name, pages=f'{pages[0]}' if len(pages) == 1 else f'{pages[0]}-{pages[-1]}', text=' '.join(w for w, _ in part)))
        self.chunks = chunks; self.V = self.embed([c['text'] for c in chunks], 'search_document: ')
        self.index_dir.mkdir(parents=True, exist_ok=True); cf.write_text(json.dumps(chunks)); np.save(vf, self.V)
        meta.write_text(json.dumps(dict(fingerprint=fp, documents=[f.name for f in files], n_chunks=len(chunks))))
        return f'Built index: {len(chunks)} chunks from {len(files)} documents'

    def retrieve(self, question, k=5):
        q = self.embed([question], 'search_query: ')[0]; s = self.V @ q; top = np.argsort(-s)[:k]
        return [dict(rank=r + 1, score=float(s[i]), **self.chunks[i]) for r, i in enumerate(top)]


# ---------------------------------------------------------------- support check (claims must be found in the cited passage)
def content_words(text):
    return {w for w in re.findall(r'[a-z][a-z\-]{2,}', text.lower()) if w not in STOP}


CITE = re.compile(r'\[(\d+(?:\s*,\s*\d+)*)\]')          # [2] or [1, 3]
NUM = re.compile(r'(?<![\w.])\d+(?:\.\d+)?')


def cite_nums(text):
    return [int(c) for g in CITE.findall(text) for c in re.split(r'\s*,\s*', g)]


def numbers(text):
    return set(NUM.findall(CITE.sub(' ', text)))


NUM_WORDS = ['', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve']
ORDINALS = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4}


def with_conversions(nums):
    """The passage numbers plus their Fahrenheit <-> Celsius conversions (rounded, +-1), which the model often adds."""
    out = set(nums)
    for n in nums:
        x = float(n)
        for y in ((x - 32) * 5 / 9, x * 9 / 5 + 32):
            out |= {str(round(y) + k) for k in (-1, 0, 1)}
    return out


def sentence_support(answer, passages, allowed_numbers=()):
    """For each sentence with citations: the share of its content words found in the cited passages, the numbers that are in
    neither the cited passages nor allowed_numbers (the photo measurements and the question), and whether it is only a photo fact."""
    out, allowed = [], set(allowed_numbers)
    for sent in re.split(r'(?<=[.!?])\s+(?!\[)|\n+', answer):      # a citation after the full stop stays with its sentence
        cites = cite_nums(sent)
        if not cites:
            continue
        words = content_words(CITE.sub(' ', sent)); nums = numbers(sent)
        text = ' '.join(passages[c - 1]['text'] for c in cites if 1 <= c <= len(passages)).lower()
        pnums = numbers(text) | {str(i) for i, w in enumerate(NUM_WORDS) if w and re.search(rf'\b{w}\b', text)}
        pnums |= {str(v) for w, v in ORDINALS.items() if v and re.search(rf'\b{w}\b', text)}
        missing = sorted(nums - with_conversions(pnums) - allowed, key=float)
        photo_fact = bool(nums) and nums <= allowed
        if len(words) < 3 and not nums:
            continue
        out.append(dict(sentence=sent.strip(), cites=cites, support=len(words & content_words(text)) / max(len(words), 1),
                        missing_numbers=missing, photo_fact=photo_fact))
    return out


# ---------------------------------------------------------------- prompts
GUARD = '''You decide whether a message is within the scope of a wheat disease assistant.
IN SCOPE: wheat diseases, especially wheat rust (stripe/yellow, leaf/brown and stem/black rust): symptoms, identification, the analysed wheat photo,
severity, spread, weather conditions that favour wheat diseases, fungicides and spraying, prevention, resistant varieties, crop management against
disease, and short follow-up messages that continue the conversation below (such as "and what about organic options?").
OUT OF SCOPE: everything else, for example mathematics, general knowledge, other crops or animals, programming, news, sports, personal matters,
or the current weather forecast of a city that is not asked in relation to wheat disease.
Any question about wheat, its leaves or its diseases, fungicides or sprays for wheat, rust fungi, their hosts, survival or spread, or weather in
relation to wheat disease is IN SCOPE. When you are unsure, answer true.
A GREETING is small talk such as "hi", "how are you?", "thank you" or "goodbye".
PHOTO: {photo_line} "photo" is true if the answer depends on that photo (its disease, severity, location, what is visible, "my leaf", "it").
Reply with JSON only: {{"in_scope": true or false, "greeting": true or false, "photo": true or false}}

Conversation so far:
{history}

Message: {question}'''

GREETING_REPLY = ("I'm doing well, thank you! I can check a wheat photo for rust, measure how much of the leaf is infected, and answer "
                  "questions about wheat rust. How can I help you today?")

REFUSAL = ("I'm a wheat rust assistant, so I can only help with questions about wheat diseases, especially rust: how to recognise it, "
           "how severe it is, remedies, prevention, and the wheat photo you analysed. Please ask me something about your wheat crop.")

DESCRIBE = '''You are helping to analyse wheat disease in a field photo.
Image 1 is the photo. Image 2 is the same photo where trained segmentation models have highlighted predicted rust in red.
Measurements (copy these numbers and locations exactly when you use them; never change them):
{facts}
In 4 to 6 sentences describe: what is visible (leaves, stems, heads, background); how the affected areas look (colour, stripes along veins or
scattered pustules, which leaves); where they are, using the measured locations. Do not repeat the numbers (percentages, counts, scores):
they are shown to the farmer separately. Only describe what can be seen. Do not guess causes and do not recommend treatment.'''

ROUTE = '''A farmer is chatting with a wheat rust assistant. {photo_line}
Decide what evidence is needed to answer the question. Reply with JSON only: {{"photo": true or false, "documents": true or false}}
"photo" = the answer depends on the analysed photo (its rust, severity, location, what is visible). Always false if no photo was analysed.
"documents" = the answer needs general knowledge about wheat rust (identification, causes, fungicides, timing, prevention, weather).
Question: {question}'''

ANSWER = '''You are a wheat disease assistant. Answer the farmer's question in simple English, briefly (at most 6 sentences or bullets).
Rules:
- Facts about the photo may come only from the photo analysis below; copy its numbers exactly.
- Every general fact or piece of advice must come from a numbered passage and end with its number, like [2]. Write only what the passage says.
- Copy numbers exactly as the passage writes them; do not convert units (for example days to weeks).
- Answer every part of the question (for example both "how much" and "where").
- The documents are mostly from the USA and Australia, plus one Pakistani newspaper article. When a fact is only about one region
  (for example "the central Great Plains" or "the state"), say which country it is from, or leave it out.
- Use plain words a farmer understands; do not mention patches, classifiers or models.
- Photo facts (percentages, levels, locations) come from the photo analysis and get no [n] citation.
- Put [n] citations only on sentences that use a passage; never cite passages if none are given.
- If the evidence does not answer the question, say clearly that the documents do not cover it and suggest asking a local agricultural expert.
- If the photo analysis says the result is not reliable, say so and recommend checking with an expert.
{feedback}
Photo analysis:
{findings}
{photo_answer}
Numbered passages from trusted documents:
{sources}

Earlier conversation:
{history}

Question: {question}
Answer:'''

REPORT_ADVICE = '''You are a wheat disease advisor. Write advice for a farmer in simple English, using ONLY the numbered passages below.

What the photo analysis found: {situation}

Numbered passages from trusted documents:
{sources}

Write exactly these sections:
{sections}
Rules:
- 2 to 4 short bullets per section. Every bullet must say only what a passage says, and end with its passage number, like [2] or [1][4].
- Copy numbers exactly as the passage writes them; do not convert units.
- The documents are mostly from the USA and Australia, plus one Pakistani newspaper article. Leave out advice that is only for one region
  (for example "U.S. Pacific Northwest"), or say which country it is from.
- For a fungicide, say that the product label and local agricultural extension advice must be followed.
- If the passages do not cover a section, write one bullet: "Not covered by the documents; please ask a local agricultural expert."
{feedback}'''

ADVICE_PLAN = {   # decision -> (what the photo shows, sections the language model writes, Remedy written by code or None)
    'rust': ('rust was found on the wheat photo.', ['## Remedy (how and when to control the rust now)', '## Precautions (how to limit its spread)',
                                                    '## Next steps'], None),
    'no rust': ('no rust was found on the wheat photo.', ['## Precautions (how to prevent rust)', '## Next steps (scouting)'],
                'No treatment is needed now, because no rust was found.'),
    'septoria': ('the photo looks like septoria leaf blotch, not rust.', [],
                 'The documents in this assistant are about rust, so they do not give treatment for septoria leaf blotch. '
                 'Please ask a local agricultural expert before spraying.'),
    'not sure': ('the result is not reliable, so it is not known whether rust is present.',
                 ['## Next steps (how to identify rust in the field, and when to ask an expert)'],
                 'No treatment is advised until the disease is confirmed by an expert.'),
}


CODE_ADVICE = {   # decision -> sections written by code (no language model, no documents)
    'septoria': '## Next steps\n- Ask a local agricultural expert to confirm septoria leaf blotch before any spraying.\n'
                '- Take a clear close-up photo of one leaf in daylight and check it here again.\n'
                '- Keep checking the field for rust too, because a crop can have more than one disease.',
}


def photo_facts(r):
    """The measurements as text. For a septoria photo the rust numbers are septoria spots, so they are left out."""
    if r['decision'] != 'septoria':
        return r['facts']
    return '\n'.join(l for l in r['facts'].split('\n') if not l.startswith(('Rust classifier', 'Segmentation', 'Model agreement', 'Most of the rust')))


def photo_summary(r):
    """One or two plain sentences about the photo, written by code, so they are always right."""
    warn = {'ok': '', 'caution': ' The tools partly disagree, so this is less certain.',
            'not sure': ' The tools disagree strongly, so this may not be reliable: please ask an expert to check the crop.'}[r['flag']]
    if r['decision'] == 'septoria':
        return 'It looks like septoria leaf blotch, another leaf disease, not rust. An expert should confirm.'
    if r['decision'] == 'no rust':
        return f'No rust was found.{warn}'
    if r['decision'] == 'not sure':
        return 'The result is not reliable, so no diagnosis is given. Please ask an expert to check the crop.'
    where = f" Most of it is in the {', '.join(r['main_areas'])} part of the photo." if r['main_areas'] else ''
    return (f"Rust was found on about {r['severity_pct_of_leaf']}% of the leaf area (severity: {r['severity_level']}).{where}{warn}")


def clean_description(text):
    """Drop sentences that repeat numbers or talk about the models: the measurements are shown separately, written by code."""
    keep = [s for s in re.split(r'(?<=[.!?])\s+', text.strip())
            if not re.search(r'\d|\bclassifier\b|\bsegment|\bmodel agreement\b|\bdisagreement\b|\bmodels?\b|\boverlay|\bmask|\bhighlight'
                             r'|\b(first|second|both|two) (image|photo|picture)s?\b|\bin red\b', s, re.I)]
    return ' '.join(keep) if keep else text.strip()


def photo_sections(r, description):
    """Diagnosis, Severity and location, and What it looks like are written by code from the measurements, so they are always exact."""
    warn = {'ok': '', 'caution': ' The tools partly disagree, so this result is less certain.',
            'not sure': ' The tools disagree strongly and the photo may be unlike the training photos, so this result may not be reliable. '
                        'Please ask an expert to check the crop.'}[r['flag']]
    d = r['decision']
    if d == 'rust':
        diag = f"Rust was found on this photo.{warn} The photo cannot tell which rust it is (stripe, leaf or stem rust)."
    elif d == 'no rust':
        diag = f"No rust was found on this photo.{warn}"
    elif d == 'septoria':
        diag = (f"This photo looks like septoria leaf blotch, another wheat leaf disease, not rust (disease check: septoria "
                f"{r['disease']['septoria']:.0%}). An expert should confirm.")
    else:
        diag = 'The result is not reliable, so no diagnosis is given. Please ask an expert to check the crop.'
    if d == 'septoria':
        sev = 'Not measured: the areas marked by the rust tools are probably septoria spots, not rust.'
    elif r.get('healthy_override'):
        sev = (f"None. The rust tools marked small areas ({r['severity_pct_of_leaf']}% of the leaf), but the disease check is very sure "
               f"the leaf is healthy (healthy {r['disease']['healthy']:.0%}), so they are probably not rust.")
    else:
        sev = (f"Severity: **{r['severity_level']}**, {r['severity_pct_of_leaf']}% of the leaf area "
               f"({r['rust_pct_of_photo']}% of the whole photo). Levels: none below 1%, low 1-10%, moderate 10-30%, high above 30%.")
        if r['main_areas'] and d == 'rust':
            sev += f" Most of it is in the {', '.join(r['main_areas'])} part of the photo ({r['n_regions']} separate area{'s' if r['n_regions'] != 1 else ''})."
    out = f"## Diagnosis\n{diag}\n\n## Severity and location\n{sev}\n"
    if description:
        out += f"\n## What it looks like\n{description}\n"
    return out


PHOTO_SECTIONS = ('## Diagnosis', '## Severity and location', '## What it looks like')


def clean_report(text):
    """Photo sections must not cite documents, and a 'Not covered by the documents' line has no citations.
    Tags that are not source numbers (for example "[User instruction]") are removed, and a "Not covered" bullet is dropped
    when its section already has other bullets."""
    blocks = [['', []]]
    for line in text.split('\n'):
        if line.startswith('## '): blocks.append([line.strip().lower(), []])
        blocks[-1][1].append(line)
    out = []
    for name, lines in blocks:
        bullets = [l for l in lines if re.match(r'\s*[-*] ', l)]
        has_other = any('not covered by the documents' not in l.lower() for l in bullets)
        for line in lines:
            line = re.sub(r'\s*\[(?!\d)[^\]\n]{1,40}\](?!\()', '', line)
            if name in {s.lower() for s in PHOTO_SECTIONS} or 'not covered by the documents' in line.lower():
                line = re.sub(r'\s*\[\d+(?:\s*,\s*\d+)*\]', '', line)
                if has_other and re.match(r'\s*[-*] ', line) and 'not covered by the documents' in line.lower():
                    continue
            out.append(line)
    return '\n'.join(out)


def renumber_sources(text, hits):
    """Keep only the cited passages, list a document page once, and number them 1, 2, 3 in order of first use."""
    by_rank = {h['rank']: h for h in hits}; new, keep = {}, []
    for n in cite_nums(text):
        h = by_rank.get(n)
        if h is None or n in new: continue
        same = next((k for k in keep if (k['doc'], k['pages']) == (h['doc'], h['pages'])), None)
        if same is None:
            keep.append(dict(h, rank=len(keep) + 1)); same = keep[-1]
        new[n] = same['rank']
    def sub(m):
        nums = sorted({new[int(c)] for c in re.split(r'\s*,\s*', m.group(1)) if int(c) in new})
        return f"[{', '.join(map(str, nums))}]" if nums else ''
    text = CITE.sub(sub, text)
    pair = re.compile(r'\[(\d+(?:, \d+)*)\]\s*\[(\d+(?:, \d+)*)\]')     # [1][2] -> [1, 2]
    while pair.search(text):
        text = pair.sub(lambda m: '[' + ', '.join(map(str, sorted({int(x) for x in (m.group(1) + ', ' + m.group(2)).split(', ')}))) + ']', text)
    return text, keep


def fmt_sources(hits):
    return '\n\n'.join(f"[{h['rank']}] ({h['doc']}, page {h['pages']})\n{h['text']}" for h in hits) if hits else '(none)'


class WheatRustAssistant:
    def __init__(self, vision, rag, llm, vlm_model, llm_model, out_dir, top_k=5, min_support=0.5, vlm_side=1024, sim_in_scope=0.70):
        self.sim_in_scope = sim_in_scope    # a question this similar to a document passage is always in scope
        self.measure_similarity, self._photo_route = True, None
        self.vision, self.rag, self.llm = vision, rag, llm
        self.vlm_model, self.llm_model, self.out = vlm_model, llm_model, Path(out_dir)
        self.top_k, self.min_support, self.vlm_side = top_k, min_support, vlm_side
        self.state, self.history, self.trace = {}, [], []
        self.out.mkdir(parents=True, exist_ok=True)

    def _step(self, name, fn, *a, **k):
        t0 = time.time(); out = fn(*a, **k); self.trace.append(dict(step=name, seconds=round(time.time() - t0, 2))); return out

    def _small(self, photo, path):
        im = ImageOps.exif_transpose(Image.open(photo)).convert('RGB'); s = self.vlm_side / max(im.size)
        im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR).save(path, quality=90); return str(path)

    # ----- topic guard
    def guard_parts(self, question):
        """(language-model decision, similarity to the closest document passage, greeting or not)"""
        hist = '\n'.join(f'Farmer: {q}\nAssistant: {a[:200]}' for q, a in self.history[-3:]) or '(none)'
        raw = self.llm(GUARD.format(history=hist, question=question, photo_line='A wheat photo was analysed.' if self.state else 'No photo was analysed.'),
                       model=self.llm_model, temperature=0)
        m = re.search(r'\{.*?\}', raw, re.S)
        try:
            d = json.loads(m.group(0)); ok, greet = bool(d.get('in_scope')), bool(d.get('greeting')); self._photo_route = bool(d.get('photo'))
        except Exception:
            ok, greet, self._photo_route = 'false' not in raw.lower(), False, None
        sim = float((self.rag.embed([question], 'search_query: ') @ self.rag.V.T).max()) if (self.sim_in_scope <= 1 or self.measure_similarity) else float('nan')
        return ok, sim, greet

    def in_scope(self, question):
        ok, sim, greet = self.guard_parts(question)
        return 'greeting' if greet else (ok or sim >= self.sim_in_scope)

    # ----- checks done with code
    def check_answer(self, text, hits, question=''):
        problems = []
        cites = cite_nums(text)
        if not hits and cites:
            problems.append('No passages were given, so the answer must not contain [n] citations.')
        if hits:
            bad = sorted({c for c in cites if c < 1 or c > len(hits)})
            if bad: problems.append(f'Citation numbers {bad} do not exist; only [1] to [{len(hits)}] may be used.')
            for s in self.weak_sentences(text, hits, question)[:3]:
                if s['photo_fact']:
                    continue
                why = (f"the numbers {s['missing_numbers']} are not in the passage it cites" if s['missing_numbers']
                       else 'it is not supported by the passage it cites')
                problems.append(f'In this sentence {why}; rewrite it with only what the passage says, or remove it: "{s["sentence"][:160]}"')
        if self.state.get('vision'):
            measured = self.state['vision']['rust_pct_of_photo']
            nums = [float(x) for x in re.findall(r'(\d+(?:\.\d+)?)\s*%\s*of the (?:whole )?photo', text)]
            if nums and not any(abs(n - measured) < 0.06 for n in nums):
                problems.append(f'The measured rust cover is {measured}% of the photo; use exactly this number.')
        return problems

    def allowed_numbers(self, question=''):
        facts = self.state.get('vision', {}).get('facts', '') if self.state else ''
        return numbers(facts) | numbers(question)

    def weak_sentences(self, text, hits, question=''):
        out = []
        for s in sentence_support(text, hits, self.allowed_numbers(question)):
            if s['photo_fact'] or self.about_photo(s['sentence']):
                continue
            if s['support'] < self.min_support or s['missing_numbers']:
                out.append(s)
        return out

    def about_photo(self, sentence):
        """True if the sentence mostly repeats the photo analysis (then it needs no document citation)."""
        if not self.state:
            return False
        w = content_words(CITE.sub(' ', sentence)); f = content_words(self.state.get('findings', '') + ' your photo leaf leaves')
        return len(w) >= 3 and len(w & f) / len(w) >= 0.6

    def clean_answer(self, text, hits, question=''):
        """After the retry: remove citation numbers that do not exist, and sentences that are still not supported by the passage they cite."""
        def keep_valid(m):
            ok = [c for c in re.split(r'\s*,\s*', m.group(1)) if 1 <= int(c) <= len(hits)]
            return f"[{', '.join(ok)}]" if ok else ''
        text = CITE.sub(keep_valid, text)
        text = re.sub(r'\s*\[n\]', '', text)        # the model sometimes copies the placeholder "[n]" from the instructions
        # a sentence whose numbers are all photo measurements is a photo fact: it must not cite a document
        for s in sentence_support(text, hits, self.allowed_numbers(question)):
            if s['photo_fact'] or self.about_photo(s['sentence']):
                text = text.replace(s['sentence'], CITE.sub('', s['sentence']).rstrip())
        weak = {w['sentence'] for w in self.weak_sentences(text, hits, question)} if hits else set()
        removed = []
        if weak:
            keep = []
            for line in text.split('\n'):
                parts = re.split(r'(?<=[.!?])\s+(?!\[)', line)
                kept = [p for p in parts if p.strip() not in weak]
                removed += [p for p in parts if p.strip() in weak]
                if kept and ''.join(kept).strip(' -*'): keep.append(' '.join(kept))
            text = '\n'.join(keep).strip()
        if not text.strip() or not re.sub(r'(?m)^##.*$', '', text).strip(' -*\n'):
            text = self.quote_fallback(hits, question)
        return text, removed

    def quote_fallback(self, hits, question):
        """When every sentence failed the checks: quote the document sentences that best match the question, instead of an empty answer."""
        qw = content_words(question); best = []
        for h in hits[:3]:
            for sent in re.split(r'(?<=[.!?])\s+', h['text']):
                n = len(qw & content_words(sent))
                sent = sent.strip()
                complete = sent[:1].isupper() and sent.endswith('.') and not re.search(r'\b(Figure|Table|Fig\.)\s*\d', sent)
                if n >= 1 and complete and 6 <= len(sent.split()) <= 45:
                    best.append((n, h['rank'], sent.strip()))
        best = sorted(best, key=lambda t: -t[0])
        best = [b for b in best if b[0] == best[0][0]][:2] if best else []      # only the best-matching quotes
        if not best:
            return 'The trusted documents do not clearly answer this question. Please ask a local agricultural expert.'
        return ('The documents say:\n' + '\n'.join(f'- "{t}" [{k}]' for _, k, t in best) +
                '\n\nPlease check with a local agricultural expert before acting.')

    # ----- photo
    def load_photo(self, photo, folds, name=None, describe=True, disease_folds=None, send_photo=True):
        """send_photo=False: the photo itself is never sent to the language model (only the measurements, as text)."""
        describe = describe and send_photo
        self.trace, self.history = [], []
        name = name or Path(photo).stem
        r = self._step('vision tools', self.vision.analyze, photo, folds, overlay_path=self.out / f'{name}_overlay.jpg', disease_folds=disease_folds)
        small = self._small(photo, self.out / f'{name}_small.jpg')
        findings = photo_facts(r); desc = None
        if describe:
            o_small = self._small(r['overlay'], self.out / f'{name}_overlay_small.jpg')
            desc = self._step('describe photo (VLM)', self.llm, DESCRIBE.format(facts=photo_facts(r)), model=self.vlm_model, images=[small, o_small])
            desc = clean_description(desc)
            findings += '\nDescription by the vision-language model: ' + desc
        self.state = dict(photo=str(photo), small=small, vision=r, description=desc, findings=findings, name=name, send_photo=send_photo)
        return r

    def report(self):
        r = self.state['vision']; d = r['decision']
        if not ADVICE_PLAN[d][1]:      # written by code: no documents and no language model needed
            remedy = ADVICE_PLAN[d][2]
            text = photo_sections(r, self.state.get('description')) + (f"\n## Remedy\n{remedy}\n" if remedy else '') + '\n' + CODE_ADVICE[d] + '\n'
            return dict(report=clean_report(text), sources=[], problems=[], removed=0, trace=list(self.trace))
        query = {'rust': 'wheat stripe rust fungicide timing, how much rust justifies spraying, and precautions to limit spread',
                 'septoria': 'how to tell wheat rust apart from other leaf diseases such as septoria leaf blotch, and when to ask an expert',
                 'no rust': 'how to prevent wheat rust: resistant varieties, scouting, volunteer wheat, planting date'}.get(
            d, 'how to identify wheat rust in the field and distinguish it from other leaf diseases; when to ask an expert')
        hits = self._step('retrieve passages (RAG)', self.rag.retrieve, query, self.top_k)
        situation, sections, remedy = ADVICE_PLAN[d]
        feedback, problems, removed = '', [], 0
        for attempt in (1, 2):
            advice = self._step(f'write advice (attempt {attempt})', self.llm, REPORT_ADVICE.format(
                situation=situation, sources=fmt_sources(hits), sections='\n'.join(sections), feedback=feedback), model=self.llm_model)
            problems = self.check_answer(advice, hits, query)
            if not problems: break
            feedback = 'Your previous answer had these problems; fix them:\n- ' + '\n- '.join(problems)
        advice, removed = self.clean_answer(advice, hits, query)
        advice = re.sub(r'^(## [^(\n]+?)\s*\(.*?\)\s*$', r'\1', advice, flags=re.M)       # drop the hints in brackets from the headings
        if not re.search(r'(?m)^## ', advice):
            advice = re.sub(r'\s*\(.*\)$', '', sections[-1]) + '\n' + advice     # the model left out the heading
        text = photo_sections(r, self.state.get('description'))
        if remedy:
            text += f"\n## Remedy\n{remedy}\n"
        text += '\n' + advice.strip() + '\n'
        text, hits = renumber_sources(clean_report(text), hits)
        return dict(report=text, sources=[dict(n=h['rank'], doc=h['doc'], pages=h['pages'], score=round(h['score'], 3)) for h in hits],
                    problems=problems, removed=removed, trace=list(self.trace))

    # ----- chat
    def chat(self, question, use_guard=True):
        self.trace, self._photo_route = [], None
        if use_guard:
            scope = self._step('topic check', self.in_scope, question)
            if scope == 'greeting' or not scope:
                reply = GREETING_REPLY if scope == 'greeting' else REFUSAL
                self.history.append((question, reply))
                return dict(question=question, answer=reply, in_scope=scope == 'greeting', greeting=scope == 'greeting', route={}, sources=[],
                            problems=[], trace=list(self.trace))
        has_photo = bool(self.state)
        if use_guard and self._photo_route is not None:      # the topic check already decided this (one call instead of two)
            route = {'photo': self._photo_route, 'documents': True}
        else:
            raw = self._step('route', self.llm, ROUTE.format(question=question, photo_line='A wheat photo was analysed.' if has_photo else 'No photo was analysed.'),
                             model=self.llm_model, temperature=0)
            try:
                route = json.loads(re.search(r'\{.*?\}', raw, re.S).group(0))
            except Exception:
                route = {'photo': has_photo, 'documents': True}
        mentions_photo = bool(re.search(r"\b(my|this|the|our)\s+(photo|picture|image|leaf|leaves|plant|plants|crop|field|wheat)\b|\bin (it|the photo)\b", question, re.I))
        route['photo'] = (bool(route.get('photo')) or mentions_photo) and has_photo
        photo_answer, hits = '', []
        summary = photo_summary(self.state['vision']) if route['photo'] else ''
        if route['photo'] and self.state.get('send_photo'):
            pa = self._step('look at photo (VLM)', self.llm, f"Measurements (correct; do not change them):\n{photo_facts(self.state['vision'])}\n"
                            f"Answer only from what is visible in the photo, in 2-4 sentences, without numbers: {question}",
                            model=self.vlm_model, images=[self.state['small']])
            photo_answer = f'\nWhat the vision-language model sees in the photo for this question: {clean_description(pa)}\n'
        if summary:
            photo_answer += f'\nThe farmer has ALREADY been shown this summary of the photo, so do not repeat it: "{summary}"\n'
        # always retrieve (cheap, and stops made-up advice); a follow-up such as "and how long does it protect?" is searched together
        # with the farmer's previous question, so that the search knows what "it" is
        query = f'{self.history[-1][0]} {question}' if self.history and self.history[-1][1] != REFUSAL else question
        hits = self._step('retrieve passages (RAG)', self.rag.retrieve, query, self.top_k)
        hist = '\n'.join(f'Farmer: {q}\nAssistant: {a}' for q, a in self.history[-3:]) or '(none)'
        feedback, problems = '', []
        for attempt in (1, 2):
            ans = self._step(f'write answer (attempt {attempt})', self.llm, ANSWER.format(
                findings=self.state.get('findings', '(no photo analysed)'), photo_answer=photo_answer, sources=fmt_sources(hits),
                history=hist, question=question, feedback=feedback), model=self.llm_model)
            problems = self.check_answer(ans, hits, question)
            if not problems: break
            feedback = 'Your previous answer had these problems; fix them:\n- ' + '\n- '.join(problems)
        ans, removed = self.clean_answer(ans, hits, query)
        if summary:
            ans = f'**Your photo:** {summary}\n\n{ans}'
        self.history.append((question, ans))
        return dict(question=question, answer=ans, in_scope=True, route=route, problems=problems, removed=removed,
                    sources=[dict(n=h['rank'], doc=h['doc'], pages=h['pages'], score=round(h['score'], 3), text=h['text']) for h in hits],
                    trace=list(self.trace))
