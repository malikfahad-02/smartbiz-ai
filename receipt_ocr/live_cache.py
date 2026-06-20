"""
live_cache.py — thread-safe in-memory cache of the live entity-grounding samples.

Single-server deployment, so a simple in-process dict guarded by a threading.Lock is
correct — no Redis / external cache. This replaces the per-request grounding DB query
with a near-instant in-memory read, while staying accurate because writes to the three
name-grounding tables refresh the relevant entry immediately (see database_execution.py
Phase 4.2 triggers) and refresh_all() seeds it at startup.

Only the three tables used for entity-name grounding are cached:
inventory_items, hr_employees, customers.
"""

from __future__ import annotations

import logging
import threading

from tz_utils import local_now
from db_utils import get_table_grounding_sample, _GROUNDING_SAMPLE_KEY

logger = logging.getLogger(__name__)

_cache_lock = threading.Lock()
_cache: dict = {
    "inventory_items": {"sample_item_names": [], "last_updated": None},
    "hr_employees": {"sample_employee_names": [], "last_updated": None},
    "customers": {"sample_customer_names": [], "last_updated": None},
}


def get_cached_grounding() -> dict:
    """Return a shallow per-table copy of the current cache (taken under the lock)."""
    with _cache_lock:
        return {table: dict(entry) for table, entry in _cache.items()}


def refresh_cache_table(table_name: str, db_session=None) -> None:
    """Re-sample ONE table and update its cache entry under the lock.

    Cheap enough to call after every write. On failure it logs a WARNING and leaves
    the existing (stale but valid) entry in place rather than wiping it to empty.
    """
    if table_name not in _cache:
        return
    sample_key = _GROUNDING_SAMPLE_KEY.get(table_name)
    if not sample_key:
        return
    try:
        sample = get_table_grounding_sample(table_name)  # own session, never raises
        with _cache_lock:
            _cache[table_name][sample_key] = sample
            _cache[table_name]["last_updated"] = local_now()
        logger.info("live_cache refreshed %s (%d names)", table_name, len(sample))
    except Exception as exc:  # noqa: BLE001
        logger.warning("live_cache refresh for %s failed, keeping stale entry: %s", table_name, exc)


def refresh_all() -> None:
    """Refresh every cached table. Used at startup and as a periodic safety net."""
    for table_name in list(_cache.keys()):
        refresh_cache_table(table_name)
