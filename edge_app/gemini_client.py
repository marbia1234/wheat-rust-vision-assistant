"""Gemini (Google) for the descriptions, reports and chat, with the free-tier limits respected."""
import re, time, threading
from pathlib import Path
import numpy as np


class DailyQuotaReached(Exception):
    pass


class GeminiBusy(Exception):
    pass


class Gemini:
    def __init__(self, api_key, model='', embed_model='', rpm=14, rpm_embed=90, max_wait=20):
        from google import genai
        from google.genai import types
        self.types, self.client = types, genai.Client(api_key=api_key)
        available = [m.name.split('/')[-1] for m in self.client.models.list()]
        bad = ['image', 'tts', 'live', 'audio', 'preview', 'thinking']
        lite = sorted((m for m in available if 'flash-lite' in m and not any(b in m for b in bad)), reverse=True)
        flash = sorted((m for m in available if 'flash' in m and 'lite' not in m and not any(b in m for b in bad)), reverse=True)
        self.model = model or (lite + flash)[0]
        self.embed_model = embed_model or ('gemini-embedding-001' if 'gemini-embedding-001' in available else sorted(m for m in available if 'embedding' in m)[-1])
        self.rpm, self.rpm_embed, self.max_wait = rpm, rpm_embed, max_wait
        self.lock, self.last = threading.Lock(), {'text': 0.0, 'embed': 0.0}
        self.think = [types.ThinkingConfig(thinking_level='MINIMAL'), types.ThinkingConfig(thinking_budget=0), None]
        self.cache = {}

    def _wait(self, kind):
        with self.lock:
            gap = 60.0 / (self.rpm_embed if kind == 'embed' else self.rpm) - (time.time() - self.last[kind])
            if gap > 0: time.sleep(gap)
            self.last[kind] = time.time()

    def _call(self, fn, kind):
        waited = 0.0
        for attempt in range(6):
            self._wait(kind)
            try:
                return fn()
            except Exception as e:
                msg = str(e)
                if 'PerDay' in msg or 'per day' in msg.lower():
                    raise DailyQuotaReached(msg[:300])
                if any(c in msg for c in ['429', 'RESOURCE_EXHAUSTED', '503', 'UNAVAILABLE']):
                    m = re.search(r'retry in ([\d.]+)s|retryDelay.*?(\d+)s', msg)
                    pause = float(next(g for g in m.groups() if g)) + 1 if m else 5 * (attempt + 1)
                    if waited + pause > self.max_wait: raise GeminiBusy(msg[:200])
                    time.sleep(pause); waited += pause; continue
                raise
        raise GeminiBusy('no answer after 6 tries')

    def llm(self, prompt, model=None, images=None, temperature=0.2, num_predict=700):
        T = self.types
        parts = [T.Part.from_bytes(data=Path(p).read_bytes(), mime_type='image/jpeg') for p in (images or [])] + [prompt]
        while True:
            cfg = T.GenerateContentConfig(temperature=temperature, max_output_tokens=max(num_predict, 1024), thinking_config=self.think[0])
            try:
                r = self._call(lambda: self.client.models.generate_content(model=self.model, contents=parts, config=cfg), 'text')
                return (r.text or '').strip()
            except (DailyQuotaReached, GeminiBusy):
                raise
            except Exception as e:
                if self.think[0] is not None and ('thinking' in str(e).lower() or 'INVALID_ARGUMENT' in str(e)):
                    self.think.pop(0); continue
                raise

    def embed(self, texts, prefix):
        T = self.types; task = 'RETRIEVAL_QUERY' if prefix.startswith('search_query') else 'RETRIEVAL_DOCUMENT'
        todo = [t for t in texts if (task, t) not in self.cache]
        for s in range(0, len(todo), 50):
            batch = todo[s:s + 50]
            r = self._call(lambda: self.client.models.embed_content(model=self.embed_model, contents=batch, config=T.EmbedContentConfig(task_type=task)), 'embed')
            for t, e in zip(batch, r.embeddings): self.cache[(task, t)] = np.asarray(e.values, np.float32)
        V = np.stack([self.cache[(task, t)] for t in texts]); return V / np.linalg.norm(V, axis=1, keepdims=True)
