"""Prompt -> image cache with exact and semantic (embedding similarity) lookup.

Exact hashing alone almost never hits: an LLM rewords the same scene ("two friends
texting on a couch" vs "two friends on a sofa texting"). So each prompt is also embedded
with a small sentence encoder, and a lookup returns a stored image when a previous prompt
is close enough in meaning.

Only the scene text (action + location) is embedded. Everything that must match exactly
goes in a separate "exact key": art style, character looks, expressions, backend, model,
size and seed. Embedding the full prompt doesn't work: the shared style/character
boilerplate pushes unrelated scenes to cosine 0.87-0.93, overlapping with paraphrases.
On scene text alone, paraphrases measured 0.92-0.98 and different scenes 0.39-0.75
(see tests/test_cache.py), so the threshold sits at 0.88.

Storage. The index lives in PersistKV (github.com/AltamashZahid/persist_KV), the same
C++ B+Tree + write-ahead-log engine as character memory, so it survives restarts and
crashes. Image bytes stay as files under images/; PersistKV holds only the index:

    img:<exact_key[:32]>:<prompt_hash[:32]>  ->  {"prompt", "file", "gen_seconds",
                                                 "created", "embedding" (base64 float32)}

Exact lookup is one B+Tree get. Semantic lookup is one prefix scan over img:<exact_key>:,
which returns only the candidates that already match style, looks, expressions and seed.
Keys are capped at 128 bytes, so each SHA-256 is cut to 32 hex chars (128 bits).
Without persistkv installed, an in-memory store with the same interface is used.
"""
import base64
import hashlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "cache"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_THRESHOLD = 0.88


def normalize(prompt: str) -> str:
    return " ".join(prompt.lower().replace(",", " , ").split())


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class MiniLMEmbedder:
    """Mean-pooled, L2-normalised MiniLM sentence embeddings (384-d)."""

    def __init__(self, model_name: str = EMBED_MODEL):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).eval()

    def __call__(self, texts: list[str]) -> np.ndarray:
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
        with self._torch.no_grad():
            hidden = self.model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        vecs = (hidden * mask).sum(1) / mask.sum(1)
        vecs = self._torch.nn.functional.normalize(vecs, dim=-1)
        return vecs.numpy().astype(np.float32)


@dataclass
class Hit:
    path: Path
    kind: str           # "exact" or "semantic"
    similarity: float
    matched_prompt: str


def _key(exact_key: str, prompt_hash: str = "") -> bytes:
    return f"img:{exact_key[:32]}:{prompt_hash[:32]}".encode()


class ImageCache:
    def __init__(self, root: Path = DEFAULT_DIR, embedder=None, threshold: float = DEFAULT_THRESHOLD):
        from .memory import open_kv
        self.root = Path(root)
        (self.root / "images").mkdir(parents=True, exist_ok=True)
        self.kv = open_kv(self.root / "index")
        # The web server calls in from worker threads; the lock serialises index access.
        self._lock = threading.Lock()
        self._embedder = embedder
        self.threshold = threshold
        self.stats = {"exact": 0, "semantic": 0, "miss": 0, "seconds_saved": 0.0}
        self._import_sqlite()

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = MiniLMEmbedder()
        return self._embedder

    @staticmethod
    def exact_key(**params) -> str:
        return sha(json.dumps(params, sort_keys=True))

    def get(self, prompt: str, exact_key: str) -> Hit | None:
        with self._lock:
            return self._get(prompt, exact_key)

    def _get(self, prompt: str, exact_key: str) -> Hit | None:
        norm = normalize(prompt)
        raw = self.kv.get(_key(exact_key, sha(norm)))
        if raw is not None:
            e = json.loads(raw)
            return self._hit(e["file"], "exact", 1.0, e["prompt"], e["gen_seconds"])

        rows = [json.loads(v) for _, v in self.kv.scan_prefix(_key(exact_key))]
        if rows:
            query = self.embedder([norm])[0]
            matrix = np.stack([np.frombuffer(base64.b64decode(e["embedding"]), dtype=np.float32)
                               for e in rows])
            sims = matrix @ query
            best = int(sims.argmax())
            if sims[best] >= self.threshold:
                e = rows[best]
                return self._hit(e["file"], "semantic", float(sims[best]), e["prompt"], e["gen_seconds"])
        self.stats["miss"] += 1
        return None

    def put(self, prompt: str, exact_key: str, image: bytes, gen_seconds: float = 0.0) -> Path:
        norm = normalize(prompt)
        name = sha(norm + exact_key)[:24] + (".png" if image[:4] == b"\x89PNG" else ".jpg")
        path = self.root / "images" / name
        path.write_bytes(image)  # file first: an index entry never points at a missing image
        emb = self.embedder([norm])[0]
        with self._lock:
            self._index(exact_key, sha(norm), prompt, name, gen_seconds, time.time(), emb.tobytes())
        return path

    def _index(self, exact_key, prompt_hash, prompt, file, gen_seconds, created, emb: bytes) -> None:
        entry = {"prompt": prompt, "file": file, "gen_seconds": gen_seconds, "created": created,
                 "embedding": base64.b64encode(emb).decode()}
        self.kv.write({_key(exact_key, prompt_hash): json.dumps(entry).encode()})

    def _import_sqlite(self) -> None:
        """One-time move of an index written by the earlier SQLite version."""
        old = self.root / "index.sqlite"
        if not old.exists() or not getattr(self.kv, "durable", False):
            return
        import sqlite3
        db = sqlite3.connect(old)
        rows = db.execute("SELECT prompt_hash, exact_key, prompt, embedding, file, gen_seconds, created "
                          "FROM entries").fetchall()
        db.close()
        for ph, ek, prompt, emb, file, secs, created in rows:
            self._index(ek, ph, prompt, file, secs, created, emb)
        old.rename(old.with_suffix(".sqlite.imported"))
        print(f"[pinch] image cache: moved {len(rows)} entries from SQLite to PersistKV")

    def _hit(self, file, kind, sim, matched, secs) -> Hit:
        self.stats[kind] += 1
        self.stats["seconds_saved"] += secs or 0.0
        return Hit(self.root / "images" / file, kind, sim, matched)

    def hit_rate(self) -> float:
        total = self.stats["exact"] + self.stats["semantic"] + self.stats["miss"]
        return (self.stats["exact"] + self.stats["semantic"]) / total if total else 0.0
