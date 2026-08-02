"""
Rolling knowledge base of recent scene descriptions, embedded with
sentence-transformers and indexed with FAISS for similarity search.

track.py calls add(text) whenever Moondream produces a new scene
description. main.py calls query(text) when a voice query comes in,
to find the most relevant recent description to answer from.
"""
import threading

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

_EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
_DIM = 384  # embedding dimension for all-MiniLM-L6-v2

_MAX_ENTRIES = 200  # cap memory growth for long sessions

_model = None
_index = None
_texts = []
_lock = threading.Lock()


def _ensure_loaded():
    global _model, _index
    if _model is None:
        _model = SentenceTransformer(_EMBED_MODEL_NAME)
        _index = faiss.IndexFlatL2(_DIM)


def add(text):
    """Add a new scene description to the knowledge base."""
    if not text:
        return
    _ensure_loaded()
    with _lock:
        emb = _model.encode([text])
        _index.add(np.array(emb, dtype="float32"))
        _texts.append(text)

        # Trim oldest entries if we exceed the cap. FAISS IndexFlatL2
        # doesn't support removing arbitrary rows cheaply, so we
        # rebuild the index from the trimmed text list when this
        # happens (infrequent, since it only triggers past the cap).
        if len(_texts) > _MAX_ENTRIES:
            _texts.pop(0)
            _rebuild_index_locked()


def _rebuild_index_locked():
    global _index
    _index = faiss.IndexFlatL2(_DIM)
    if _texts:
        embs = _model.encode(_texts)
        _index.add(np.array(embs, dtype="float32"))


def query(text, k=3):
    """Return up to k most relevant recent scene descriptions for a query,
    ordered most-relevant first. Empty list if nothing stored yet."""
    _ensure_loaded()
    with _lock:
        if not _texts:
            return []
        emb = _model.encode([text])
        k = min(k, len(_texts))
        _distances, indices = _index.search(np.array(emb, dtype="float32"), k)
        return [_texts[i] for i in indices[0] if 0 <= i < len(_texts)]