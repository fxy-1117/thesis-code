"""Frozen BGE and directional NLI score providers, optionally reusing thesis caches."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys

from .bundle import load, save

BGE = ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a")
NLI = ("MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7", "b5113eb38ab63efdd7f280f8c144ea8b13f978ce")
LABELS = ("entailment", "neutral", "contradiction")


def readonly(path):
    if Path(str(path) + "-wal").exists() and Path(str(path) + "-wal").stat().st_size:
        raise RuntimeError("Read-only replay requires a checkpointed database")
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)


@contextmanager
def frozen_scores(neural_db=None, cosine_db=None):
    with ExitStack() as stack:
        if os.name == "nt" and (Path(sys.prefix) / "Library/bin").is_dir():
            stack.enter_context(os.add_dll_directory(str(Path(sys.prefix) / "Library/bin")))
        import numpy as np
        import torch
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer, util
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        if not torch.cuda.is_available():
            raise RuntimeError("The frozen scorer requires FP32 CUDA inference")
        def connect(path):
            if path is not None:
                db = readonly(path)
                stack.callback(db.close)
                return db
        cache, history = connect(neural_db), connect(cosine_db)
        def checkpoint(spec):
            return snapshot_download(spec[0], revision=spec[1], local_files_only=True)
        bge = SentenceTransformer(checkpoint(BGE), device="cuda").eval()
        path = checkpoint(NLI)
        tk = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).to("cuda").eval()
        if model.config.id2label != dict(enumerate(LABELS)):
            raise ValueError("Unexpected NLI label map")
        stats = Counter()

        @lru_cache(None)
        def vector(text):
            row = cache.execute("SELECT vector FROM embeddings WHERE text=?", (text,)).fetchone() if cache else None
            if row:
                return torch.tensor(np.frombuffer(row[0], dtype="<f4").copy(), device="cuda")
            stats["fresh_embeddings"] += 1
            return bge.encode(text, convert_to_tensor=True, show_progress_bar=False)

        @lru_cache(None)
        def cosine(a, b):
            if history:
                rows = [history.execute("SELECT value FROM scores WHERE kind='bge' AND premise=? AND hypothesis=?", pair).fetchone()
                        for pair in ((a, b), (b, a))]
                vals = {float(json.loads(row[0])) for row in rows if row}
                if len(vals) > 1:
                    raise ValueError("Historical cosine scores disagree")
                if vals:
                    return vals.pop()
            return float(util.pytorch_cos_sim(vector(a), vector(b))[0][0])

        @lru_cache(None)
        def nli(a, b):
            key = hashlib.sha256(json.dumps([a, b], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
            row = cache.execute("SELECT a,b,probabilities FROM nli WHERE key=?", (key,)).fetchone() if cache else None
            if row:
                assert row[:2] == (a, b)
                probabilities = json.loads(row[2])
            else:
                row = cache.execute("SELECT a,b,label,confidence FROM verified_nli WHERE key=?", (key,)).fetchone() if cache else None
                if row:
                    assert row[:2] == (a, b)
                    return row[2:]
                stats["fresh_nli_pairs"] += 1
                toks = tk([a], [b], truncation=True, padding=True, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    probabilities = torch.softmax(model(**toks).logits, dim=-1)[0].cpu().tolist()
            i = max(range(len(probabilities)), key=probabilities.__getitem__)
            return LABELS[i], round(float(probabilities[i]), 3)

        try:
            yield cosine, nli, stats
        finally:
            for f in (vector, cosine, nli):
                f.cache_clear()


class ScoreTable:
    """Portable, exact replay of the neural calls, never predictions or gold labels."""
    def __init__(self):
        self.ids, self.sim, self.rel = {}, {}, {}

    def record(self, cosine, nli):
        def ids(a, b):
            return tuple(self.ids.setdefault(text, len(self.ids)) for text in (a, b))
        def sim(a, b):
            key = ids(*sorted((a, b)))
            if key not in self.sim:
                self.sim[key] = cosine(*sorted((a, b)))
            return self.sim[key]
        def rel(a, b):
            key = ids(a, b)
            if key not in self.rel:
                self.rel[key] = nli(a, b)
            return self.rel[key]
        return sim, rel

    def write(self, path):
        save(path, dict(models=[BGE, NLI], texts=list(self.ids),
                        cosine=[[a, b, v] for (a, b), v in self.sim.items()],
                        nli=[[a, b, v[0], v[1]] for (a, b), v in self.rel.items()]))

    @classmethod
    def read(cls, path):
        data = load(path)
        if data["models"] != [list(BGE), list(NLI)]:
            raise ValueError("Score table belongs to another model revision")
        table = cls()
        table.ids = {t: i for i, t in enumerate(data.pop("texts"))}
        table.sim = {(a, b): v for a, b, v in data.pop("cosine")}
        table.rel = {(a, b): (label, v) for a, b, label, v in data.pop("nli")}
        return table

    def cosine(self, a, b):
        a, b = sorted((a, b))
        return self.sim[self.ids[a], self.ids[b]]

    def nli(self, a, b):
        return self.rel[self.ids[a], self.ids[b]]
