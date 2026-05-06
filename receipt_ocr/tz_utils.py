"""
tz_utils.py — Centralized timezone helper for SmartBiz AI.

All date/time generation across the project MUST use `local_now()` from this
module instead of `datetime.utcnow()`.  This ensures every timestamp —
sale_date, created_at, entry_date, report filenames — uses the business's
local time.

The timezone offset is read from the `TZ_OFFSET_HOURS` environment variable
(default: +5 for Pakistan Standard Time).
"""

from __future__ import annotations

import os
from datetime import datetime, timezone, timedelta

# Read offset from env; default to +5 (PKT — Pakistan Standard Time)
_OFFSET_HOURS = int(os.getenv("TZ_OFFSET_HOURS", "5"))
LOCAL_TZ = timezone(timedelta(hours=_OFFSET_HOURS))


def local_now() -> datetime:
    """Return the current date/time in the business's local timezone.

    This replaces all `datetime.utcnow()` calls across the project.
    The returned datetime is timezone-aware.
    """
    return datetime.now(LOCAL_TZ)
