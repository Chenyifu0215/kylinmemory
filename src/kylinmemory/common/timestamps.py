"""UTC timestamps for persisted memory records."""
from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def calendar_zone(name):
    """Resolve once per memory instance. An unset calendar keeps UTC behavior."""
    if not name or name == "UTC":
        return timezone.utc
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown timezone {name!r}. Check the IANA name and installed timezone data.") from exc


def event_calendar_date(value, zone):
    """Only instants change day across zones. Partial calendar dates are literal."""
    if not value or len(value) <= 10 or zone is timezone.utc:
        return value
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(zone).date().isoformat()


def utc_iso(value: datetime | None = None) -> str:
    return (value or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def message_utc(value) -> datetime | None:
    """L0 carries Unix milliseconds. Text timestamps without a zone denote UTC."""
    try:
        if isinstance(value, (int, float)):
            if value <= 0 or isinstance(value, bool):
                return None
            return datetime.fromtimestamp(value / 1000, tz=timezone.utc)
        if not isinstance(value, datetime):
            value = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    except (ValueError, OSError, OverflowError):
        return None


def normalize_validity_time(value: str | None) -> str | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("validity timestamps require a timezone")
    return utc_iso(parsed)


def normalize_event_time(value: str | None) -> str | None:
    """Keep calendar precision. Only an actual clock time is converted to UTC."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("event time must be a string")
    for length, suffix in ((4, "-01-01"), (7, "-01"), (10, "")):
        if len(value) == length:
            day = value + suffix
            if datetime.fromisoformat(day).date().isoformat() != day:
                raise ValueError("invalid calendar date")
            return value
    if value[10:11] != "T":
        raise ValueError("invalid event timestamp")
    return normalize_validity_time(value)


def normalize_event_span(start: str | None, end: str | None) -> tuple[str | None, str | None]:
    start, end = normalize_event_time(start), normalize_event_time(end)
    if end and not start:
        raise ValueError("event_end requires event_start")
    if start and end:
        if len(start) > 10 and len(end) > 10:
            reversed_span = datetime.fromisoformat(start) > datetime.fromisoformat(end)
        else:
            precision = min(len(start), len(end))
            reversed_span = start[:precision] > end[:precision]
        if reversed_span:
            raise ValueError("event_end precedes event_start")
    return start, None if start == end else end
