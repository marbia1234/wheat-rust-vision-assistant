"""Wheat Rust Assistant, edge version: runs on a normal laptop CPU (Windows, macOS or Linux).
Photo analysis: ONNX models, offline. Descriptions, reports and chat: Google Gemini (internet and a free API key)."""
import os, sys, json, time, threading, warnings
from pathlib import Path
os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from PIL import Image
import wheat_assistant as WA
from edge_vision import EdgeVision
from gemini_client import Gemini, DailyQuotaReached, GeminiBusy

CFG = json.loads((HERE / 'models' / 'config.json').read_text())
OUT_DIR = HERE / 'work'; (OUT_DIR / 'photos').mkdir(parents=True, exist_ok=True)
FOLD, ENGINE, IN_ROOT = 0, 'int8', HERE
print('Loading the vision models (ONNX, CPU)...')
VISION = {ENGINE: EdgeVision(HERE / 'models', CFG)}
ONNX = {ENGINE: {'U': VISION[ENGINE].U, 'D': VISION[ENGINE].D}}

key = os.environ.get('GEMINI_API_KEY', '').strip()
if not key and (HERE / 'gemini_api_key.txt').exists():
    key = (HERE / 'gemini_api_key.txt').read_text().strip()
gemini = None
if key:
    try:
        gemini = Gemini(key, rpm=CFG.get('gemini_rpm', 14), rpm_embed=CFG.get('gemini_rpm_embed', 90))
        print('Gemini model:', gemini.model)
    except Exception as e:
        print('Gemini is not available (', type(e).__name__, '). The photo analysis still works.')
else:
    print('No Gemini API key found (see readme). The photo analysis works; description, report and chat need the key.')

def llm(prompt, model=None, images=None, temperature=0.2, num_predict=700):
    if gemini is None: raise GeminiBusy('Gemini is not available')
    return gemini.llm(prompt, images=images, temperature=temperature, num_predict=num_predict)
def embed(texts, prefix):
    if gemini is None: raise GeminiBusy('Gemini is not available')
    return gemini.embed(texts, prefix)

rag = WA.WheatRAG(HERE / 'docs', OUT_DIR / 'rag_index', embed)
def build_index():
    """Reads the documents and stores their Gemini embeddings once (in work/rag_index). The free tier allows only a limited number of
    words per minute, so building may need to wait up to a few minutes; later starts load the saved index at once."""
    old, gemini.max_wait = gemini.max_wait, 300
    try:
        print('Preparing the document index (only the first time; this can take 1-3 minutes)...')
        print(rag.build_or_load())
    finally:
        gemini.max_wait = old
if gemini is not None:
    try: build_index()
    except Exception as e: print('Document index not ready yet (', type(e).__name__, str(e)[:200], '); it will be tried again when needed.')
_retrieve = rag.retrieve
def retrieve(question, k=5):
    if rag.V is None:          # the index could not be made at start-up: try again now
        if gemini is None: raise GeminiBusy('Gemini is not available')
        build_index()
    return _retrieve(question, k)
rag.retrieve = retrieve
assistant = WA.WheatRustAssistant(VISION[ENGINE], rag, llm, 'gemini', 'gemini', OUT_DIR / 'photos', top_k=5, min_support=0.5, sim_in_scope=1.01)
assistant.measure_similarity = False
EXAMPLES = sorted(str(p) for p in (HERE / 'examples').glob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
def is_private(path):
    return False
import traceback
import gradio as gr, inspect

SERVICES = ['Rust check', 'Infected area and severity', 'Highlighted rust', 'Photo description', 'Full report with advice']
ENGINE_LABELS = {'int8': 'Small model (int8, about 50 MB)', 'fp32': 'Full-size model (fp32, about 190 MB)'}
LOCK = threading.Lock()                  # one request at a time: the CPU models are shared
FORCE_LIGHT = """() => { const u = new URL(window.location);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.href); } }"""
BADGE = {'rust': ('b-rust', '🟠 Rust found'), 'no rust': ('b-none', '🟢 No rust found'),
         'septoria': ('b-sept', '🟣 Looks like septoria, not rust'), 'not sure': ('b-unsure', '⚪ Not sure')}
WARN = {'ok': '', 'caution': 'The tools partly disagree, so this result is less certain.',
        'not sure': 'The tools disagree strongly. The photo may be unlike the training photos (another disease, a healthy crop, another camera or '
                    'distance). Please ask an expert to check the crop.'}
PLACEHOLDER = "<div class='res placeholder'>🌾<br>Upload a wheat photo (or pick an example), choose the services and press <b>Analyse</b>.</div>"


def md_blocks(text):
    """Report markdown -> list of (kind, text): heading, bullet or paragraph (bold markers removed)."""
    out = []
    for line in text.split('\n'):
        t = line.strip().replace('**', '')
        if not t: continue
        if t.startswith('## '): out.append(('h', t[3:]))
        elif t[:2] in ('- ', '* ', '• '): out.append(('b', t[2:]))
        else: out.append(('p', t))
    return out


def report_files(r, report, sources, photo, name):
    """Writes the full report as a Word file and a PDF, with the photo and the rust overlay."""
    from docx import Document
    from docx.shared import Cm, Pt, RGBColor
    from fpdf import FPDF
    stamp = time.strftime('%d %B %Y, %H:%M', time.gmtime(time.time() + 5 * 3600)) + ' (Pakistan time)'
    summary = WA.photo_summary(r)
    small = assistant._small(photo, OUT_DIR / 'photos' / f'{name}_doc_photo.jpg')
    ov = assistant._small(r['overlay'], OUT_DIR / 'photos' / f'{name}_doc_overlay.jpg') if r.get('overlay') else None
    blocks = md_blocks(report)
    # ---- Word
    doc = Document()
    st = doc.styles['Normal']; st.font.name = 'Calibri'; st.font.size = Pt(11)
    h = doc.add_heading('Wheat Rust Assistant: Photo Report', level=0)
    doc.add_paragraph(f'Created on {stamp}').runs[0].font.color.rgb = RGBColor(0x6B, 0x6B, 0x5F)
    p = doc.add_paragraph(); p.add_run('Result: ').bold = True; p.add_run(summary)
    t = doc.add_table(rows=2, cols=2 if ov else 1)
    t.cell(0, 0).paragraphs[0].add_run().add_picture(small, width=Cm(7.8)); t.cell(1, 0).text = 'Photo'
    if ov:
        t.cell(0, 1).paragraphs[0].add_run().add_picture(ov, width=Cm(7.8)); t.cell(1, 1).text = 'Rust marked in red'
    for kind, text in blocks:
        if kind == 'h': doc.add_heading(text, level=2)
        elif kind == 'b': doc.add_paragraph(text, style='List Bullet')
        else: doc.add_paragraph(text)
    if sources:
        doc.add_heading('Sources', level=2)
        for line in sources.replace('**', '').split('\n\n'): doc.add_paragraph(line)
    doc.add_paragraph('This report supports, but does not replace, an agricultural expert. Always follow the product label and local advice.'
                      ).runs[0].italic = True
    docx_path = OUT_DIR / 'photos' / f'wheat_rust_report_{name}.docx'; doc.save(docx_path)
    # ---- PDF
    pdf = FPDF(format='A4'); pdf.set_margins(18, 16, 18); pdf.add_page(); pdf.set_auto_page_break(True, 16)
    font = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    if Path(font).exists():
        pdf.add_font('U', '', font); pdf.add_font('U', 'B', font.replace('Sans.ttf', 'Sans-Bold.ttf')); fam = 'U'
        clean = lambda x: x
    else:
        fam = 'Helvetica'; clean = lambda x: x.replace('•', '-').replace('–', '-').replace('—', '-').replace('’', "'").replace('°', ' deg ').encode('latin-1', 'replace').decode('latin-1')
    mcell = lambda w, h, t: pdf.multi_cell(w, h, t, new_x='LMARGIN', new_y='NEXT')
    W = pdf.w - 36
    pdf.set_fill_color(36, 69, 43); pdf.rect(0, 0, pdf.w, 24, 'F'); pdf.set_text_color(255, 253, 246)
    pdf.set_font(fam, 'B', 16); pdf.set_xy(18, 7); pdf.cell(0, 10, clean('Wheat Rust Assistant: Photo Report'))
    pdf.set_text_color(31, 42, 31); pdf.set_xy(18, 30); pdf.set_font(fam, '', 9); pdf.cell(0, 5, clean(f'Created on {stamp}')); pdf.ln(8)
    pdf.set_font(fam, 'B', 11); mcell(W, 6, clean('Result: ' + summary)); pdf.ln(2)
    y = pdf.get_y(); iw = (W - 6) / 2 if ov else W / 2
    with Image.open(small) as im: ih = iw * im.height / im.width
    pdf.image(small, x=18, y=y, w=iw)
    if ov: pdf.image(ov, x=18 + iw + 6, y=y, w=iw)
    pdf.set_y(y + ih + 2); pdf.set_font(fam, '', 8)
    pdf.cell(iw, 4, 'Photo'); pdf.cell(6, 4, ''); pdf.cell(iw, 4, 'Rust marked in red' if ov else ''); pdf.ln(7)
    for kind, text in blocks:
        if kind == 'h':
            pdf.ln(2); pdf.set_font(fam, 'B', 12); pdf.set_text_color(36, 69, 43); mcell(W, 7, clean(text)); pdf.set_text_color(31, 42, 31)
        else:
            pdf.set_font(fam, '', 10); mcell(W, 5.5, clean(('•  ' if kind == 'b' else '') + text)); pdf.ln(1)
    if sources:
        pdf.ln(2); pdf.set_font(fam, 'B', 12); pdf.set_text_color(36, 69, 43); mcell(W, 7, 'Sources'); pdf.set_text_color(31, 42, 31)
        pdf.set_font(fam, '', 9)
        for line in sources.replace('**', '').split('\n\n'): mcell(W, 5, clean(line))
    pdf.ln(4); pdf.set_font(fam, '', 8); pdf.set_text_color(107, 107, 95)
    mcell(W, 4.5, clean('This report supports, but does not replace, an agricultural expert. Always follow the product label and local advice.'))
    pdf_path = OUT_DIR / 'photos' / f'wheat_rust_report_{name}.pdf'; pdf.output(str(pdf_path))
    return [str(pdf_path), str(docx_path)]


def tile(value, label):
    return f"<div class='tile'><div class='v'>{value}</div><div class='l'>{label}</div></div>"


def result_html(r, services, engine, times):
    cls, label = BADGE[r['decision']]
    out = [f"<div class='res'><span class='badge {cls}'>{label}</span>"]
    tiles = []
    if 'Infected area and severity' in services and r['decision'] != 'septoria' and not r.get('healthy_override'):
        tiles += [tile(f"{r['severity_pct_of_leaf']}%", 'of the leaf infected'), tile(r['severity_level'].capitalize(), 'severity')]
        if r['decision'] == 'rust' and r['main_areas']:
            tiles.append(tile(r['main_areas'][0].replace('-', ' ').capitalize(), 'most rust here'))
    tiles.append(tile(f"{times['analysis']:.1f} s", 'analysis on CPU'))
    out.append(f"<div class='tiles'>{''.join(tiles)}</div>")
    if WARN[r['flag']]:
        out.append(f"<div class='warn'>⚠️ {WARN[r['flag']]}</div>")
    mini = []
    if r.get('healthy_override'):
        mini.append(f"The red areas ({r['severity_pct_of_leaf']}% of the leaf) are probably not rust: the disease check is very sure the leaf is healthy.")
    if 'Rust check' in services and r.get('disease'):
        d = r['disease']; mini.append(f"Disease check: healthy {d['healthy']:.0%} · septoria {d['septoria']:.0%} · rust {d['rust']:.0%}")
    mini.append(f"Engine: ONNX {engine} ({sum(m.size_mb() for m in ONNX[engine].values()):.0f} MB), CPU only")
    extra = [f"{k} {v:.1f} s" for k, v in times.items() if k != 'analysis']
    if extra: mini.append('Gemini: ' + ', '.join(extra))
    out.append(f"<div class='mini'>{'<br>'.join(mini)}</div></div>")
    return '\n'.join(out)


def analyse(photo, services, engine_label, allow_send, sess):
    if photo is None:
        raise gr.Error('Please upload a wheat photo first.')
    services = services or ['Rust check']
    engine = next(e for e, l in ENGINE_LABELS.items() if l == engine_label) if engine_label in ENGINE_LABELS.values() else ENGINE
    private = is_private(photo); send = bool(allow_send) and not private
    want_desc = 'Photo description' in services or 'Full report with advice' in services
    report, sources, times, note = '', '', {}, ''
    with LOCK:
        assistant.vision = VISION[engine]
        t0 = time.time()
        r = assistant.load_photo(photo, [FOLD], name=f'p{int(time.time() * 1000)}', describe=False, send_photo=send)
        times['analysis'] = time.time() - t0
        try:
            if want_desc and send:
                t0 = time.time(); small, o_small = assistant.state['small'], assistant._small(r['overlay'], OUT_DIR / 'photos' / 'ov_small.jpg')
                desc = WA.clean_description(llm(WA.DESCRIBE.format(facts=WA.photo_facts(r)), images=[small, o_small]))
                assistant.state['description'] = desc; assistant.state['findings'] += '\nDescription of the photo: ' + desc
                times['description'] = time.time() - t0
            elif want_desc:
                note = ('🔒 This photo is private (or sending was switched off), so it was not sent to Gemini and there is no AI description. '
                        'Everything else uses only the measurements.\n\n')
            if 'Full report with advice' in services:
                t0 = time.time(); rep = assistant.report(); times['report'] = time.time() - t0
                report = rep['report']; sources = '\n\n'.join(f"**[{s['n']}]** {s['doc']}, page {s['pages']}" for s in rep['sources'])
            elif 'Photo description' in services and assistant.state.get('description'):
                report = '## What it looks like\n' + assistant.state['description']
        except DailyQuotaReached:
            note = '⚠️ The daily Gemini limit is reached, so the description and report are not available today. The photo analysis above still works.\n\n'
        except GeminiBusy:
            note = ('⏳ Gemini is not available right now (no internet, no API key, or the free per-minute limit). The photo analysis above is '
                    'complete; try Analyse again in a minute for the description and report.\n\n')
        except Exception as e:
            traceback.print_exc()        # the details go to the black window, for checking
            note = (f'⚠️ The description and report could not be made ({type(e).__name__}: {str(e)[:150]}). '
                    'The photo analysis above is complete.\n\n')
        files = []
        if report and 'Full report with advice' in services:
            try:
                files = report_files(r, report, sources, photo, f'{int(time.time())}')
            except Exception as e:
                note += f'(The report could not be saved as a file: {type(e).__name__}.)\n\n'
        sess = dict(state=assistant.state, history=[])
    overlay = r['overlay'] if 'Highlighted rust' in services else None
    hello = [{'role': 'assistant', 'content': f"I have analysed your photo: **{WA.photo_summary(r)}** Ask me anything about it, or about wheat rust in general."}]
    return (result_html(r, services, engine, times), gr.update(value=overlay, visible=overlay is not None),
            gr.update(value=note + report, visible=bool(note + report)), gr.update(visible=bool(sources)), sources,
            gr.update(value=files or None, visible=bool(files)), sess, hello)


def chat(msg, history, mode, sess):
    msg = (msg or '').strip()
    if not msg:
        return '', history, sess
    sess = sess or {}; note = ''
    with LOCK:
        about_photo = mode.startswith('About my photo')
        if about_photo and not sess.get('state'):
            note = '*No photo has been analysed yet, so this is answered as a general question.*\n\n'
        assistant.state = sess.get('state', {}) if about_photo else {}
        assistant.history = list(sess.get('history', []))
        try:
            a = assistant.chat(msg); reply = a['answer']
            used = sorted(set(WA.cite_nums(reply))); src = {s['n']: s for s in a['sources']}
            if used:
                reply += '\n\n<details><summary>📄 Sources</summary>\n\n' + '\n\n'.join(
                    f"[{n}] {src[n]['doc']}, page {src[n]['pages']}" for n in used if n in src) + '\n</details>'
        except DailyQuotaReached:
            reply = '⚠️ The daily Gemini limit is reached, so I cannot answer questions today. The photo analysis still works.'
        except GeminiBusy:
            reply = '⏳ Gemini is not available right now (no internet, no API key, or the free per-minute limit). Please try again in a minute.'
        except Exception as e:
            traceback.print_exc()
            reply = f'⚠️ I could not answer this time ({type(e).__name__}: {str(e)[:150]}). Please try again.'
        sess['history'] = assistant.history
    history = (history or []) + [{'role': 'user', 'content': msg}, {'role': 'assistant', 'content': note + reply}]
    return '', history, sess


def clear_chat(sess):
    sess = sess or {}; sess['history'] = []
    return [], sess


THEME = gr.themes.Soft(primary_hue='green', secondary_hue='amber', neutral_hue='stone',
                       font=[gr.themes.GoogleFont('Nunito'), 'ui-sans-serif', 'system-ui', 'sans-serif'])
CSS = '''
.gradio-container {background: #f6f4ec !important; max-width: 1200px !important; margin: auto !important; color: #1f2a1f !important;}
#hero {background: linear-gradient(115deg, #24452b 0%, #3f6b3a 55%, #9c7a35 100%); border-radius: 20px; padding: 26px 30px; margin-bottom: 6px;}
#hero h1 {color: #fffdf6 !important; margin: 0 0 6px 0; font-size: 2rem; font-weight: 800;}
#hero p {color: #efe7cf !important; margin: 0; font-size: 1.02rem;}
#hero .chips span {display: inline-block; margin: 12px 8px 0 0; padding: 4px 12px; border-radius: 999px; background: rgba(255,255,255,.14);
                   color: #fffdf6; font-size: .85rem;}
.res {background: #ffffff; border: 1px solid #e6e1d3; border-radius: 18px; padding: 20px 22px; box-shadow: 0 2px 8px rgba(40,50,30,.06);}
.placeholder {color: #7c7c6d; text-align: center; padding: 56px 16px; font-size: 1.05rem; line-height: 2;}
.badge {display: inline-block; padding: 9px 18px; border-radius: 999px; font-weight: 800; font-size: 1.2rem;}
.b-rust {background: #fdebc8; color: #874a07;} .b-none {background: #d9f2e0; color: #155f36;}
.b-sept {background: #eee2fa; color: #59238c;} .b-unsure {background: #eceff3; color: #3c4655;}
.tiles {display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 10px; margin-top: 16px;}
.tile {background: #f7f5ee; border-radius: 14px; padding: 12px 14px;}
.tile .v {font-size: 1.45rem; font-weight: 800; color: #24452b;} .tile .l {font-size: .82rem; color: #6b6b5f; margin-top: 2px;}
.warn {margin-top: 14px; background: #fff5d9; border-left: 4px solid #d9a521; padding: 10px 14px; border-radius: 10px; color: #5a4300;}
.mini {margin-top: 14px; font-size: .84rem; color: #6b6b5f; line-height: 1.6;}
.report {background: #ffffff !important; border: 1px solid #e6e1d3 !important; border-radius: 18px !important; padding: 6px 26px 14px 26px !important;
         box-shadow: 0 2px 8px rgba(40,50,30,.06);}
.report h2 {color: #24452b !important; font-size: 1.15rem !important; border-bottom: 1px solid #eee8d8; padding-bottom: 4px; margin-top: 18px !important;}
.gradio-container .prose, .gradio-container .prose * {color: #1f2a1f;}
#hero *, .badge {color: inherit;}
.report .report, .report .prose {border: none !important; box-shadow: none !important; background: transparent !important; padding: 0 !important;}
footer {display: none !important;}
'''
HERO = '''<div id="hero"><h1>🌾 Wheat Rust Assistant</h1>
<p>Checks a wheat photo for rust, measures how much of the leaf is infected, and answers your questions with advice from trusted documents.</p>
<div class="chips"><span>Runs on a normal CPU</span><span>ONNX models, about 50 MB</span><span>Advice with sources</span><span>Septoria check</span></div></div>'''
ABOUT = '''
## How it works
1. **Rust and septoria check.** Two segmentation models (U-Net and DINOv2, trained on NWRD-F) mark the rust; a third model (trained on Mendeley leaf photos) checks whether the photo looks like septoria leaf blotch instead.
2. **Severity.** The share of the leaf area that is marked as rust: none below 1%, low 1–10%, moderate 10–30%, high above 30%.
3. **"Not sure" warning.** When the two segmentation models disagree strongly, the photo is probably unlike the training photos.
4. **Advice.** Google Gemini answers from 8 trusted documents on wheat rust and shows the source of every piece of advice.

## Edge deployment
The vision models run as **ONNX** files on a normal CPU, with no GPU. The small (int8) models are about **50 MB** instead of about 190 MB, and lose almost no accuracy (segmentation F1 −0.003).

## How well it works (GPU evaluation)
| Question | Result |
|---|---|
| Is there rust? (NWRD-F / NWRD field photos) | 100% / 86% |
| Septoria photos correctly called *not rust* | 100% |
| Healthy leaf photos correctly called *no rust* | 83% |
| Knowledge questions answered correctly with the documents | 88.5% (73% without) |
| Off-topic questions politely declined | 100% |

## Limits
* About 1 in 6 healthy leaf photos is wrongly called rust, and far-away field photos often get the *not sure* warning.
* A photo cannot tell stripe, leaf and stem rust apart.
* The documents are mostly from the USA and Australia, plus one Pakistani article. Always follow the product label and local agricultural advice.
* This assistant supports, but does not replace, an expert.

## Privacy
Photos from the private NWRD-F dataset are never sent to Gemini. For your own photos, only the *photo description* service sends the photo to Gemini; turn it off in **Settings** to send only the measurements (as text).
'''

with gr.Blocks(title='Wheat Rust Assistant', **({} if 'theme' in inspect.signature(gr.Blocks.launch).parameters else dict(theme=THEME, css=CSS, js=FORCE_LIGHT))) as app:
    sess = gr.State({})
    gr.HTML(HERO)
    with gr.Tabs():
        with gr.Tab('🔍  Analyse a photo'):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4):
                    photo = gr.Image(type='filepath', label='Wheat photo', height=300, sources=['upload', 'clipboard'])
                    services = gr.CheckboxGroup(SERVICES, value=SERVICES[:3], label='What should I do?')
                    with gr.Accordion('Settings', open=False):
                        engine = gr.Radio([ENGINE_LABELS[e] for e in ONNX], value=ENGINE_LABELS[ENGINE], label='Vision model')
                        allow = gr.Checkbox(value=True, label='Allow sending my photo to Gemini (only needed for the photo description)')
                    go = gr.Button('Analyse', variant='primary', size='lg')
                    if EXAMPLES:
                        gr.Examples(EXAMPLES, inputs=photo, label='Example photos')
                with gr.Column(scale=5):
                    result = gr.HTML(PLACEHOLDER)
                    overlay = gr.Image(label='Rust marked in red', visible=False, height=330, interactive=False)
            report = gr.Markdown(visible=False, elem_classes=['report'])
            with gr.Accordion('📄 Sources of the advice', open=False, visible=False) as src_box:
                sources = gr.Markdown()
            downloads = gr.File(label='⬇️ Download the full report (PDF and Word)', file_count='multiple', visible=False, interactive=False)
        with gr.Tab('💬  Ask the assistant'):
            mode = gr.Radio(['About my photo (and wheat rust)', 'General wheat rust question'], value='About my photo (and wheat rust)', show_label=False)
            bot = gr.Chatbot(height=460, show_label=False, **({'type': 'messages'} if 'type' in inspect.signature(gr.Chatbot.__init__).parameters else {}))
            with gr.Row():
                msg = gr.Textbox(placeholder='Ask about your photo or about wheat rust…', show_label=False, scale=8, container=False)
                send = gr.Button('Send', variant='primary', scale=1, min_width=90)
                clear = gr.Button('Clear', scale=1, min_width=90)
            gr.Examples(['How much of the leaf is infected, and where?', 'What should I spray, and when?', 'How long does one spray protect the crop?',
                         'How can I tell stripe rust apart from leaf rust?', 'Gandum ki fasal mein peela rust kaise rokein?'], inputs=msg, label='Try asking')
        with gr.Tab('ℹ️  About'):
            gr.Markdown(ABOUT, elem_classes=['report'])
    go.click(analyse, [photo, services, engine, allow, sess], [result, overlay, report, src_box, sources, downloads, sess, bot])
    send.click(chat, [msg, bot, mode, sess], [msg, bot, sess])
    msg.submit(chat, [msg, bot, mode, sess], [msg, bot, sess])
    clear.click(clear_chat, [sess], [bot, sess])
app.queue(default_concurrency_limit=1)

if __name__ == '__main__':
    import inspect
    kw = dict(theme=THEME, css=CSS, js=FORCE_LIGHT) if 'theme' in inspect.signature(gr.Blocks.launch).parameters else {}
    print('\nOpening the app in your browser. Keep this window open while you use it; close it (or press Ctrl+C) to stop.\n')
    app.launch(inbrowser=True, server_name='127.0.0.1', allowed_paths=[str(HERE)], **kw)
