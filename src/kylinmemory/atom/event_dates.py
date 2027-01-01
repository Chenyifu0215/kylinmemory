"""Fill missing L1 event dates from unambiguous user statements only."""
from collections import Counter
from datetime import date, timedelta
import re

from kylinmemory.common.timestamps import message_utc
from kylinmemory.retrieval.temporal import relative_window

# Anchor to the statement, so dates inside quoted or reported speech do not qualify.
_WHEN = re.compile(
    r"^(?:我)?(今天|昨天|前天|上周[一二三四五六日天]|上个月|去年)(?:上午|下午|晚上|早上)?"
    r"|^(today|yesterday|last month|last year)\b,?\s+", re.I)
_EVENT = re.compile(
    r"通过了|完成了|签署了|签了|搬到|搬家了|买了|买下|换了|拍了|参加了|领养了|搬入|入职|毕业了|获得了|结婚了|去了|开通了|发布了|交付了"
    r"|^I (?:bought|moved|signed|joined|finished|completed|adopted|passed|visited|attended|graduated)\b", re.I)
_AMBIGUOUS = re.compile(
    r"[，,；;。！？!?\n“”《》]|说|听|提到|得知|知道|发现|记得|忘记|想|打算|计划|准备|将要|即将|等待|希望|考虑|能否|能不能|预计|如果|似乎|据悉|通知|预[定订约]|可能|要去|每|没|不|假如|曾经|之前|上次|一直|"
    r"[今明昨前后]天|[上下本]周|[去今明]年|[上下]个?月|[一二三四五六七八九十\d]+[年月日周]|[天周月年]前|"
    r"\b(?:today|tomorrow|yesterday|last|next|ago|before|every|and|but|that|not|if|in \d{4})\b", re.I)


def _infer(text: str, day: date) -> str | None:
    text = text.strip().rstrip('。.!！')
    match = _WHEN.match(text)
    if not match:
        return None
    body = text[match.end():]
    if not _EVENT.search(body) or _AMBIGUOUS.search(body):
        return None
    expr = (match[1] or match[2]).lower()
    if expr in ('去年', 'last year'):
        return f'{day.year - 1:04}'
    if expr == '前天':
        return (day - timedelta(days=2)).isoformat()
    if expr.startswith('上周'):
        weekday = '一二三四五六日'.index(expr[-1].replace('天', '日'))
        return (day - timedelta(days=7 + day.weekday() - weekday)).isoformat()
    return relative_window(expr, day)[0]


def _date_from_source(message):
    """Use the same UTC reference as the extraction header."""
    if len(message['content']) > 512:
        return None
    stamp = message_utc(message.get('time'))
    if stamp and stamp.year > 1:
        return _infer(message['content'], stamp.date())
    return None


def fill_event_dates(items, batch):
    users = {m['message_id']: m for m in batch if m['role'] == 'user'}
    refs = [users.keys() & item.source_message_ids for item in items]
    counts = Counter(mid for ids in refs for mid in ids)
    for item, ids in zip(items, refs):
        if item.type != 'fact' or item.event_start or item.event_end or len(ids) != 1:
            continue
        mid, = ids
        if counts[mid] != 1:
            continue
        item.event_start = _date_from_source(users[mid])
