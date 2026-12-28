"""Separate explicit event dates from the validity of a fact at read time."""
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone


@dataclass(frozen=True)
class TemporalCue:
    explicit_dates: tuple[str, ...]
    relative: str = ''

    @property
    def active(self):
        return bool(self.explicit_dates or self.relative)


def parse_temporal_cue(query):
    dates = []
    for y, m, d in re.findall(r'(?<!\d)((?:19|20)\d\d)[年/-](\d{1,2})(?:[月/-](\d{1,2}))?(?!\d)', query):
        try:
            stamp = date(int(y), int(m), int(d or 1)).isoformat()
            dates.append(stamp if d else stamp[:7])
        except ValueError:
            continue
    for m, d, y in re.findall(r"\b([A-Za-z]{3,9})\s+(?:(\d{1,2}),?\s+)?((?:19|20)\d{2})\b", query):
        for fmt in ("%B", "%b"):
            try:
                month = datetime.strptime(m, fmt).month
                stamp = date(int(y), month, int(d or 1)).isoformat()
                dates.append(stamp if d else stamp[:7])
                break
            except ValueError:
                continue
    relative = re.search(r'昨天|今天|上周|上个月|最近|近期|yesterday|today|last week|last month|recent\w*', query.lower())
    return TemporalCue(tuple(dict.fromkeys(dates))[:4], relative[0] if relative else '')


def temporal_match_bonus(atom, cue, now=None):
    if not cue.active:
        return 0.0
    dates = atom.timestamps or [atom.updatedAt]
    if any(t.startswith(cue.explicit_dates) for t in dates):
        return 0.5
    if not cue.relative:
        return 0.0
    today = (now or datetime.now(timezone.utc)).date()
    day = timedelta(days=1)
    start, end = today - 30*day, today
    if cue.relative in ('昨天', 'yesterday'):
        start = end = today-day
    elif cue.relative in ('今天', 'today'):
        start = today
    elif cue.relative in ('上周', 'last week'):
        end = today - (today.weekday()+1)*day
        start = end-6*day
    elif cue.relative in ('上个月', 'last month'):
        end = today.replace(day=1)-day
        start = end.replace(day=1)
    return 0.2 if any(start.isoformat() <= t[:10] <= end.isoformat() for t in dates) else 0.0
