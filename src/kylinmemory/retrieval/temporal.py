"""Separate explicit event dates from the validity of a fact at read time."""
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone


_EN = "january february march april may june july august september october november december".split()
_MONTH = {key: n for n, name in enumerate(_EN, 1) for key in (name, name[:3])}
_ZH = {word: n for n, word in enumerate("一 二 三 四 五 六 七 八 九 十 十一 十二".split(), 1)}
_YEAR = r"(?:19|20)\d\d"
_DATE = re.compile(
    rf"(?<!\d)(?P<year>{_YEAR})[年/-](?P<num>\d{{1,2}})(?:[月/-](?P<day>\d{{1,2}}))?(?!\d)"
    rf"|(?<!\d)(?P<year_only>{_YEAR})年(?![一二三四五六七八九十\d])"
    r"|(?<![\d一二三四五六七八九十])(?P<zh>1[012]|0?[1-9]|十[一二]?|[一二三四五六七八九])月"
    rf"|\b(?:(?P<before>\d{{1,2}})\s+)?(?P<name>{'|'.join(_MONTH)})\b"
    rf"(?:\s+(?P<after>\d{{1,2}})\b)?(?:,?\s+(?P<yyyy>{_YEAR})\b)?",
    re.I | re.ASCII,
)
_PREP = re.compile(r"\b(?:in|on|of|during|by|since|until|from|last|next|this)\s+$", re.I)
_RELATIVE = re.compile(r'昨天|今天|上周|上个月|最近|近期|yesterday|today|last week|last month|recent\w*', re.I)


@dataclass(frozen=True)
class TemporalCue:
    explicit_dates: tuple[str, ...]
    relative: str = ''
    months: tuple[str, ...] = ()

    @property
    def active(self):
        return bool(self.explicit_dates or self.relative or self.months)


def _calendar_terms(text):
    for match in _DATE.finditer(text):
        if match['year_only']:
            yield match['year_only']
            continue
        year = match['year'] or match['yyyy']
        day = match['day'] or match['before'] or match['after']
        name = match['name']
        if name:
            if name.lower() in ('may', 'march', 'mar') and not (year or day):
                if not _PREP.search(text[max(0, match.start()-16):match.start()]):
                    continue
            month = _MONTH[name.lower()]
        elif match['zh'] in _ZH:
            month = _ZH[match['zh']]
        else:
            month = int(match['num'] or match['zh'])
        try:
            stamp = date(int(year or 2000), month, int(day or 1)).isoformat()
        except ValueError:
            continue
        if year:
            yield stamp if day else stamp[:7]
        else:
            yield stamp[4:7]


def parse_temporal_cue(query):
    dates, months = {}, {}
    for term in _calendar_terms(query):
        bucket = months if term.startswith('-') else dates
        if len(bucket) < 4:
            bucket[term] = None
    relative = _RELATIVE.search(query)
    return TemporalCue(tuple(dates), relative[0].lower() if relative else '', tuple(months))


def temporal_match_bonus(atom, cue, now=None):
    if not cue.active:
        return 0.0
    first, last = atom.event_start, atom.event_end

    def overlaps(low, high):
        if not first or first[:len(high)] > high:
            return False
        # A standalone month does not establish a specific day.
        return (last or first) >= low or bool(last and low.startswith(last))

    def includes_month(term):
        if not first or len(first) < 7:
            return False
        stop = last or first
        month = int(first[5:7])
        distance = 12 * (int(stop[:4]) - int(first[:4])) + int(stop[5:7] or 12) - month
        return (int(term[1:]) - month) % 12 <= distance

    if cue.explicit_dates or cue.months:
        if any(overlaps(term, term) for term in cue.explicit_dates):
            return 0.5
        month_match = any(includes_month(term) for term in cue.months)
        if not month_match or cue.explicit_dates:
            for term in _calendar_terms(atom.content):
                if term.startswith(cue.explicit_dates):
                    return 0.5
                month_match |= (term if term.startswith('-') else term[4:7]) in cue.months
        if month_match:
            return 0.35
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
        month = end.isoformat()[:7]
        return 0.2 if overlaps(month, month) else 0.0
    return 0.2 if overlaps(start.isoformat(), end.isoformat()) else 0.0
