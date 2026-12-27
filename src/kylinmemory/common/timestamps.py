"""UTC timestamps for persisted memory records."""
from __future__ import annotations

from datetime import datetime, timezone


def utc_iso(value: datetime | None = None) -> str:
    return (value or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def normalize_validity_time(value: str | None) -> str | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("validity timestamps require a timezone")
    return utc_iso(parsed)
