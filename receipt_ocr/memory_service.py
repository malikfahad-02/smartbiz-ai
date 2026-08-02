"""
memory_service.py — read/write layer for the chat_memories long-term memory table.

Owns all access to chat_memories (created by setup_pgvector.py). Uses a dedicated
psycopg2 connection with pgvector's adapter rather than the SQLModel engine, because
chat_memories holds a VECTOR(384) column that SQLModel doesn't model natively — this
also keeps the memory layer fully isolated so a failure here can never affect the
core SQLModel-based chat/DB flow.

GRACEFUL DEGRADATION: every public function catches all exceptions and returns a safe
empty value (None / []). If psycopg2, pgvector, the embedding model, or the table is
unavailable, the chat pipeline continues using only schema/grounding context.
"""

from __future__ import annotations

import logging
import re

from database_agent import DATABASE_URL
from embedding_service import embed_text

logger = logging.getLogger(__name__)

# psycopg2 can't parse the SQLAlchemy "+psycopg2" dialect suffix.
_PSYCOPG2_URL = DATABASE_URL.replace("postgresql+psycopg2://", "postgresql://")

_VALID_SOURCE_TYPES = ("business_fact", "user_preference", "past_correction", "recurring_pattern")

# Cosine distance ranges 0 (identical) → 2 (opposite). Anything past this is not
# actually relevant and must not be injected into the prompt just for being the
# "least irrelevant" result. Tunable.
_MAX_RELEVANT_DISTANCE = 0.8

# Keep the combined memory text fed into the prompt bounded. Prefer fewer COMPLETE
# memories over more truncated ones.
_MAX_TOTAL_MEMORY_CHARS = 800


def _connect():
    """Open a short-lived psycopg2 connection with the pgvector adapter registered.

    Raises if psycopg2 / pgvector aren't installed — callers handle that.
    """
    import psycopg2
    from pgvector.psycopg2 import register_vector

    conn = psycopg2.connect(_PSYCOPG2_URL)
    register_vector(conn)
    return conn


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------
def store_memory(
    content: str,
    source_type: str = "business_fact",
    related_table: str | None = None,
    session_id: str | None = None,
    db_session=None,  # accepted for signature symmetry; memory uses its own connection
) -> dict | None:
    """Embed `content` and insert it as a memory row. Returns the created row as a
    dict, or None on any failure (never raises into the chat flow).

    Raises ValueError ONLY for an invalid source_type (a programming error, caught
    by the caller's try/except per Phase 3.2).
    """
    if source_type not in _VALID_SOURCE_TYPES:
        raise ValueError(f"Invalid source_type '{source_type}'. Must be one of {_VALID_SOURCE_TYPES}.")

    if not content or not content.strip():
        logger.warning("store_memory called with empty content — skipping.")
        return None

    embedding = embed_text(content)
    if embedding is None:
        logger.warning("store_memory: embedding unavailable — not storing memory: %.60s", content)
        return None

    try:
        conn = _connect()
        try:
            conn.autocommit = True
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO chat_memories (content, embedding, source_type, related_table, session_id)
                VALUES (%s, %s::vector, %s, %s, %s)
                RETURNING id, content, source_type, related_table, session_id, created_at;
                """,
                (content.strip(), embedding, source_type, related_table, session_id),
            )
            row = cur.fetchone()
            cur.close()
        finally:
            conn.close()

        result = {
            "id": row[0],
            "content": row[1],
            "source_type": row[2],
            "related_table": row[3],
            "session_id": row[4],
            "created_at": row[5].isoformat() if row[5] else None,
        }
        logger.info("Stored memory #%s [%s]: %.60s", result["id"], source_type, content)
        return result
    except Exception as exc:  # noqa: BLE001
        logger.warning("store_memory failed (ignored): %s", exc)
        return None


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------
def retrieve_relevant_memories(
    query_text: str,
    limit: int = 5,
    source_type: str | None = None,
    db_session=None,  # accepted for signature symmetry; memory uses its own connection
) -> list[dict]:
    """Return up to `limit` memories most semantically similar to `query_text`,
    ordered closest-first, filtered to distance <= _MAX_RELEVANT_DISTANCE and capped
    to _MAX_TOTAL_MEMORY_CHARS combined content length.

    Returns [] on any failure (graceful degradation — chat works without memory).
    """
    if not query_text or not query_text.strip():
        return []

    embedding = embed_text(query_text)
    if embedding is None:
        return []

    try:
        conn = _connect()
        try:
            cur = conn.cursor()
            if source_type:
                cur.execute(
                    """
                    SELECT content, source_type, related_table, created_at,
                           embedding <=> %s::vector AS distance
                    FROM chat_memories
                    WHERE source_type = %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s;
                    """,
                    (embedding, source_type, embedding, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT content, source_type, related_table, created_at,
                           embedding <=> %s::vector AS distance
                    FROM chat_memories
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s;
                    """,
                    (embedding, embedding, limit),
                )
            rows = cur.fetchall()
            cur.close()
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001
        logger.warning("retrieve_relevant_memories failed (returning []): %s", exc)
        return []

    results: list[dict] = []
    total_chars = 0
    for content, src, related_table, created_at, distance in rows:
        if distance is None or distance > _MAX_RELEVANT_DISTANCE:
            continue  # not actually relevant — drop it
        # Bound combined size: prefer fewer complete memories over many truncated.
        if total_chars + len(content) > _MAX_TOTAL_MEMORY_CHARS and results:
            break
        results.append({
            "content": content,
            "source_type": src,
            "related_table": related_table,
            "distance": float(distance),
        })
        total_chars += len(content)

    if results:
        logger.info("Retrieved %d relevant memory(ies) for query: %.60s", len(results), query_text)
    return results


# ---------------------------------------------------------------------------
# Heuristic: is this turn worth remembering? (pure regex, no LLM call)
# ---------------------------------------------------------------------------
# user_preference — explicit standing preferences the user states.
_PREFERENCE_RE = re.compile(
    r"\b(i prefer|i'd prefer|always show me|from now on|remember that|remember to|"
    r"i like|i don't like|don'?t show me|please always|please remember)\b",
    re.IGNORECASE,
)

# past_correction — the user is correcting/redirecting a previous action.
_CORRECTION_RE = re.compile(
    r"\b(no,? i meant|that'?s wrong|that is wrong|that'?s not right|actually,? |"
    r"change that to|i said|not that|correction:)\b",
    re.IGNORECASE,
)

# recurring_pattern — a standing business rhythm mentioned in passing. Requires both
# a recurrence cue AND a business noun so routine questions don't trigger it.
_RECURRENCE_RE = re.compile(
    r"\b(usually|every week|weekly|every month|monthly|every day|daily|"
    r"always happens|typically|each \w+day|every \w+day)\b",
    re.IGNORECASE,
)
_BUSINESS_NOUN_RE = re.compile(
    r"\b(product|item|stock|inventory|employee|staff|worker|vendor|supplier|"
    r"customer|client|delivery|shipment|order|sale|payment|salary|invoice)\b",
    re.IGNORECASE,
)


def should_store_as_memory(user_input: str, chat_response: dict) -> tuple[bool, str | None, str]:
    """Decide whether this chat turn is worth remembering long-term.

    Returns (should_store, content_to_store, source_type). Pure heuristic — no LLM
    call — consistent with the _heuristic_* functions in chat_engine.py.

    Priority: explicit preference > correction > recurring pattern.
    """
    if not user_input or not user_input.strip():
        return (False, None, "")

    text = user_input.strip()

    # 1) Explicit preference statements.
    if _PREFERENCE_RE.search(text):
        return (True, text, "user_preference")

    # 2) Corrections — only meaningful if the previous AI action was a write/creation.
    #    chat_response carries the CURRENT turn's intent; we treat correction language
    #    as a correction regardless, but prefer it when the turn itself wasn't a fresh
    #    write (avoids double-counting a brand-new modify request as a "correction").
    prev_intent = (chat_response or {}).get("intent", "")
    if _CORRECTION_RE.search(text) and prev_intent in ("chat", "read_db", "modify_db", "create_production_order"):
        return (True, text, "past_correction")

    # 3) Recurring business patterns: recurrence cue + a business noun.
    if _RECURRENCE_RE.search(text) and _BUSINESS_NOUN_RE.search(text):
        return (True, text, "recurring_pattern")

    return (False, None, "")
