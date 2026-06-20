"""
embedding_service.py — local sentence-embedding model for the memory layer.

Wraps sentence-transformers/all-MiniLM-L6-v2 (384-dim, CPU, no API cost, no network
after the one-time model download). Loaded lazily as a process-wide singleton,
mirroring app.py::get_extractor() for the LayoutLMv3 model.

GRACEFUL DEGRADATION: if sentence-transformers isn't installed or the model fails
to load, embed_text() returns None and embed_batch() returns [] — they NEVER raise.
The memory layer must never take down the core chat pipeline.

NOTE: the 384 dimension must match VECTOR(384) in chat_memories (setup_pgvector.py).
If a different model is substituted, change the table dimension to match exactly.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_MODEL_NAME = "all-MiniLM-L6-v2"

# Lazy singletons. _load_failed latches True after a failed load so we don't retry
# the (slow) import/download on every call once it's known to be unavailable.
_model = None
_load_failed = False


def get_embedding_model():
    """Lazily load and cache the embedding model (once per process, on CPU).

    Returns the model, or None if it could not be loaded (logged once).
    """
    global _model, _load_failed
    if _model is not None:
        return _model
    if _load_failed:
        return None
    try:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model '%s' (one-time)...", _MODEL_NAME)
        _model = SentenceTransformer(_MODEL_NAME)
        logger.info("Embedding model loaded.")
        return _model
    except Exception as exc:  # noqa: BLE001
        _load_failed = True
        logger.error(
            "Failed to load embedding model '%s' — memory layer will be disabled, "
            "chat continues without it. Error: %s", _MODEL_NAME, exc
        )
        return None


def embed_text(text: str) -> list[float] | None:
    """Encode a single string into a 384-dim embedding as a plain Python list.

    Returns None for empty/whitespace-only input or if the model is unavailable.
    Callers MUST check for None before using the result.
    """
    if not text or not text.strip():
        return None
    model = get_embedding_model()
    if model is None:
        return None
    try:
        vec = model.encode(text, normalize_embeddings=False)
        return [float(x) for x in vec]
    except Exception as exc:  # noqa: BLE001
        logger.warning("embed_text failed (returning None): %s", exc)
        return None


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Batch-encode multiple strings using the model's native batch encoding.

    Returns [] if the model is unavailable or on any failure. Empty/whitespace
    strings are dropped before encoding (mirrors embed_text's contract).
    """
    cleaned = [t for t in (texts or []) if t and t.strip()]
    if not cleaned:
        return []
    model = get_embedding_model()
    if model is None:
        return []
    try:
        vecs = model.encode(cleaned, batch_size=32, normalize_embeddings=False)
        return [[float(x) for x in v] for v in vecs]
    except Exception as exc:  # noqa: BLE001
        logger.warning("embed_batch failed (returning []): %s", exc)
        return []
