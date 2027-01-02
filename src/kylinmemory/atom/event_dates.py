"""Fill missing L1 event dates from unambiguous user statements only."""
from collections import Counter
from datetime import date, datetime, timedelta
import re

from kylinmemory.common.timestamps import message_utc
from kylinmemory.retrieval.temporal import relative_window


_WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
_WHEN = re.compile(
    r"今天|昨天|前天|昨晚|上周(?:[一二三四五六日天末])?|上个月|去年|"
    r"(?<![\d.一二三四五六七八九十])(?:[1-9]\d{0,2}|十[一二]?|[一二两三四五六七八九])(?:天|周|个?星期|个月)前|"
    rf"\b(?:today|yesterday|last (?:month|year|weekend|week|night|{'|'.join(_WEEKDAYS)})"
    r"|(?<![\d.])[1-9]\d{0,2} (?:day|week|month)s? ago)\b", re.I)
_EVENT = re.compile(
    r"通过了|完成了|签署了|签了|搬到|搬家了|买了|买下|换了|拍了|参加了|领养了|搬入|入职|毕业了|获得了|结婚了|去了|开通了|发布了|交付了|收养了|报名了|参观了|跑了|见到了|提交了"
    r"|\b(?:bought|moved|signed|joined|finished|completed|adopted|passed|visited|attended|graduated|"
    r"went|took|painted|ran|won|started|met|received|traveled|travelled|hiked|performed|got|gave|"
    r"volunteered|celebrated|participated|hosted|organized|published|opened|played|watched|saw|built)\b", re.I)
_AMBIGUOUS = re.compile(
    r"说|听|提到|得知|知道|发现|记得|忘记|想|打算|计划|准备|将要|即将|等待|希望|考虑|能否|能不能|预计|如果|似乎|据悉|通知|预[定订约]|可能|要去|每|没|不|假如|曾经|之前|上次|一直|"
    r"明天|后天|[下本]周|[今明]年|下个?月|[一二三四五六七八九十\d]+[年月日周]|"
    r"\b(?:tomorrow|next|before|every|not|never|if|in \d{4}|heard|told|said|read that|"
    r"learned|remember|forgot|seemed|thought|supposed|planning|planned|wanted|hope|might|would|could|since)\b"
    r"|n['’]t\b", re.I)
_SPEAKER = re.compile(r"^[\w.-]{1,40}[:：]\s*")
_REPORTED = re.compile(r"转述|听说|他[说道]|她[说道]|[说问][:：]|\b(?:reported|said|heard|told|apparently)\b", re.I)
_SENTENCE = re.compile(r"[^。.!?！？;；\n]+[。.!?！？;；\n]?")
_CLAUSE = re.compile(r"[,，]|\b(?:and|but)\b|但是|不过|然后", re.I)
_DATE_ONLY = re.compile(r"(?:我|在|on|just)?\s*(?:上午|下午|晚上|早上|morning|afternoon|evening)?", re.I)


def _event_phrase(text: str, fact: str) -> str | None:
    """Require one time anchor and an event in its own clause."""
    text = _SPEAKER.sub("", text.strip())
    matches = list(_WHEN.finditer(text))
    if len(matches) != 1:
        return None
    match, = matches
    sentence = next((s for s in _SENTENCE.findall(text) if _WHEN.search(s)), "")
    if not sentence or re.search(r'[?？“”"《》]', sentence) or _REPORTED.search(sentence):
        return None
    # Keep "Yesterday, I..." together. A bare time cannot date the next sentence.
    clauses = _CLAUSE.split(sentence.rstrip(".。!！;；\n"))
    pos = next(i for i, part in enumerate(clauses) if _WHEN.search(part))
    body = _WHEN.sub(" ", clauses[pos]).strip()
    if _DATE_ONLY.fullmatch(body) and pos + 1 < len(clauses):
        pos += 1
        body = clauses[pos]
    if not _EVENT.search(body) or _AMBIGUOUS.search(body):
        return None
    # A second event elsewhere must not inherit this date. Only select a
    # matching fact when there is distinctive lexical evidence in this clause.
    other = " ".join(c for i, c in enumerate(clauses) if i != pos) + " " + text.replace(sentence, "", 1)
    if _EVENT.search(other):
        if not fact:
            return None
        from kylinmemory.retrieval.tokenizer import search_terms, span_terms
        def terms(value):
            return span_terms(search_terms(value))
        a, b, f = terms(body), terms(other), terms(fact)
        if not (a - b) & f or (b - a) & f:
            return None
    return match[0].lower()


def _infer(text: str, day: date, *, fact: str = "") -> tuple[str, str | None] | None:
    expr = _event_phrase(text, fact)
    if not expr:
        return None
    if expr in ("去年", "last year"):
        return f"{day.year - 1:04}", None
    if expr == "前天":
        return (day - timedelta(days=2)).isoformat(), None
    if expr in ("昨晚", "last night"):
        expr = "yesterday"
    if expr in ("上周末", "last weekend"):
        sunday = day - timedelta(days=day.weekday() + 1)
        return (sunday - timedelta(days=1)).isoformat(), sunday.isoformat()
    if expr.startswith("last ") and expr[5:] in _WEEKDAYS:
        offset = (day.weekday() - _WEEKDAYS.index(expr[5:])) % 7 or 7
        return (day - timedelta(days=offset)).isoformat(), None
    start, end = relative_window(expr, day)
    return start, end if end != start else None


def _date_from_source(message, fact):
    """Use the same calendar reference as the extraction header."""
    if len(message["content"]) > 4096:
        return None
    stamp = (datetime.fromisoformat(message["calendar_time"]) if message.get("calendar_time")
             else message_utc(message.get("time")))
    if stamp and stamp.year > 1:
        return _infer(message["content"], stamp.date(), fact=fact)
    return None


def fill_event_dates(items, batch):
    users = {m["message_id"]: m for m in batch if m["role"] == "user"}
    refs = [users.keys() & item.source_message_ids for item in items]
    counts = Counter(mid for ids in refs for mid in ids)
    for item, ids in zip(items, refs):
        if item.type != "fact" or item.event_start or item.event_end or len(ids) != 1:
            continue
        mid, = ids
        if counts[mid] == 1 and (window := _date_from_source(users[mid], item.content)):
            item.event_start, item.event_end = window
