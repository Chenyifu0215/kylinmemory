"""Separate explicit event dates from the validity of a fact at read time."""
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from kylinmemory.common.timestamps import event_calendar_date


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
_AGO = re.compile(
    r"(?<![\d.])([1-9]\d{0,2})\s+(day|week|month)s?\s+ago\b"
    r"|(?<![\d.一二三四五六七八九十])([1-9]\d{0,2}|十[一二]?|[一二两三四五六七八九])(天|周|个?星期|个月)前",
    re.I,
)
_RELATIVE = re.compile(
    r"昨天|今天|上周[一二三四五六日天]?|上个月|过去一个月|最?近一个月|最近|近期|"
    r"\b(?:yesterday|today|last week|last month|past month|recent(?:ly)?)\b", re.I,
)
_OPEN_EVENT = re.compile(
    r"(?:what happened|what did i do|what events|events)(?: in the)?|"
    r"(?:发生了什么事?|有什么事|有哪些事|做了什么|的记录)?", re.I,
)


def open_time_query(query, cue):
    """Only an unqualified event question may retrieve by relative date alone."""
    if not cue.relative or cue.explicit_dates or cue.months:
        return False
    if cue.relative.startswith('recent') or cue.relative in ('最近', '近期'):
        return False
    rest = query.lower().replace(cue.relative, ' ', 1).strip(' \t\n?？。!.')
    return bool(_OPEN_EVENT.fullmatch(rest))


def relative_window(relative, today):
    """Inclusive ISO bounds. Weeks start Monday, months retain calendar precision."""
    day = timedelta(days=1)
    weeks = months = 0
    if ago := _AGO.fullmatch(relative):
        count, unit, zh_count, zh_unit = ago.groups()
        n = count or zh_count
        amount = int(n) if n.isdigit() else _ZH[n.replace('两', '二')]
        if unit == 'day' or zh_unit == '天':
            stamp = (today - amount * day).isoformat()
            return stamp, stamp
        if unit == 'month' or zh_unit == '个月':
            months = amount
        else:
            weeks = amount
    elif relative in ('昨天', 'yesterday'):
        today -= day
    elif relative.startswith('上周') and len(relative) == 3:
        weekday = '一二三四五六日'.index(relative[-1].replace('天', '日'))
        stamp = (today - (7 + today.weekday() - weekday) * day).isoformat()
        return stamp, stamp
    elif relative in ('上周', 'last week'):
        weeks = 1
    elif relative in ('上个月', 'last month'):
        months = 1
    elif relative not in ('今天', 'today'):
        return (today - 30 * day).isoformat(), today.isoformat()
    if weeks:
        start = today - (today.weekday() + 7 * weeks) * day
        return start.isoformat(), (start + 6 * day).isoformat()
    if months:
        year, month = divmod(today.year * 12 + today.month - 1 - months, 12)
        stamp = f"{year:04}-{month + 1:02}"
        return stamp, stamp
    return today.isoformat(), today.isoformat()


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
    relative = _AGO.search(query) or _RELATIVE.search(query)
    return TemporalCue(tuple(dates), relative[0].lower() if relative else '', tuple(months))


def temporal_match_bonus(atom, cue, now=None):
    if not cue.active:
        return 0.0
    zone = now.tzinfo if now and now.tzinfo else timezone.utc
    first = event_calendar_date(atom.event_start, zone)
    last = event_calendar_date(atom.event_end, zone)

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
    return 0.2 if overlaps(*relative_window(cue.relative, today)) else 0.0
