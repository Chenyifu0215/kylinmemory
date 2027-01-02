"""Resolve L1 event dates from the local calendar of supporting user turns."""
from collections import Counter
from datetime import date, datetime, timedelta
import re

from kylinmemory.common.timestamps import message_utc
from kylinmemory.retrieval.temporal import parse_temporal_cue, relative_window
from kylinmemory.retrieval.tokenizer import search_terms, span_terms
from .conflict_policy import _subject, speaker_is_subject
from .preprocessing import split_speaker


_WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
_WHEN = re.compile(
    r"今天|昨天|前天|昨晚|上周(?:[一二三四五六日天末])?|上个月|本月|这个月|去年|"
    r"(?<![\d.一二三四五六七八九十])(?:[1-9]\d{0,2}|十[一二]?|[一二两三四五六七八九])(?:天|周|个?星期|个月)前|"
    rf"\b(?:today|yesterday|this month|last (?:month|year|weekend|week|night|{'|'.join(_WEEKDAYS)})"
    r"|(?<![\d.])[1-9]\d{0,2} (?:day|week|month)s? ago)\b", re.I)
_EVENT = re.compile(
    r"通过了|完成了|签署了|签了|搬到|搬家了|买了|买下|换了|拍了|参加了|领养了|搬入|入职|毕业了|获得了|结婚了|去了|开通了|发布了|交付了|收养了|报名了|参观了|跑了|见到了|提交了"
    r"|\b(?:bought|moved|signed|joined|finished|completed|adopted|passed|visited|attended|graduated|"
    r"went|took|painted|ran|won|started|met|received|traveled|travelled|hiked|performed|got|gave|"
    r"volunteered|celebrated|participated|hosted|organized|published|opened|played|watched|saw|built|"
    r"held(?= (?:a|an|the) ))\b", re.I)
_ATTEND = re.compile(r"\b(?:went to|attended)\b|参加了|去了", re.I)
_AMBIGUOUS = re.compile(
    r"说|听|提到|得知|知道|发现|记得|忘记|想|打算|计划|准备|将要|即将|等待|希望|考虑|能否|能不能|预计|如果|似乎|据悉|通知|预[定订约]|可能|要去|每|没|不|假如|曾经|之前|上次|一直|"
    r"明天|后天|[下本]周|[今明]年|下个?月|[一二三四五六七八九十\d]+[年月日周]|"
    r"\b(?:tomorrow|next|before|every|not|never|if|in \d{4}|heard|told|said|read that|"
    r"learned|remember|forgot|seemed|thought|supposed|planning|planned|wanted|hope|might|would|could|since)\b"
    r"|n['’]t\b", re.I)
_REPORTED = re.compile(r"转述|听说|他[说道]|她[说道]|[说问][:：]|\b(?:reported|said|heard|told|apparently)\b", re.I)
_SENTENCE = re.compile(r"[^。.!?！？;；\n]+[。.!?！？;；\n]?")
_QUESTION_OR_QUOTE = re.compile(r'[?？“”"《》「」]')
_CLAUSE = re.compile(r"[,，]|\b(?:and|but)\b|但是|不过|然后", re.I)
_DATE_ONLY = re.compile(r"(?:我|在|on|just)?\s*(?:上午|下午|晚上|早上|morning|afternoon|evening)?", re.I)
_REACTION = re.compile(
    r"was (?:(?:really|so) )?(?:amazing|great|wonderful|fun|fantastic|special|exciting)|"
    r"(?:真|太|好|很)(?:棒|开心|精彩|激动|高兴|难忘)了?", re.I)
_FIRST_PERSON = re.compile(r"(?:I|we)\b\s*|我们?(?!的)", re.I)
_ABSOLUTE = re.compile(r"(?<!\d)(?:19|20)\d\d(?!\d)|(?<!\d)\d{1,2}[/-]\d{1,2}(?!\d)|\d{1,2}[日号]")
_FILLER = frozenset("i just also user last night week month year up".split())
_STANDALONE = frozenset(("搬家了", "入职", "毕业了", "结婚了", "moved", "graduated"))
_HABIT = re.compile(
    r"习惯|通常|经常|平时|喜欢|偏好|总是|每[天周月年季]|"
    r"\b(?:enjoys?|likes?|loves?|prefers?|regularly|usually|often|always|every|daily|weekly|monthly)\b", re.I)


def _absolute(text):
    cue = parse_temporal_cue(text)
    return bool(cue.explicit_dates or cue.months or _ABSOLUTE.search(text))


def event_terms(value):
    """Use objects and topics, not a shared event verb or time, as evidence."""
    return span_terms(search_terms(_EVENT.sub(" ", _WHEN.sub(" ", value)))) - _FILLER


def is_self_report(text):
    """Allow a relative date before a first-person statement, e.g. 昨天我…"""
    if when := _WHEN.match(text):
        text = text[when.end():].lstrip(" ,，")
    return bool(_FIRST_PERSON.match(text))


def _matches_event(body, fact, other):
    """Sharing a speaker, verb or scene alone does not identify an event."""
    verb = _EVENT.search(body)
    if not verb or _EVENT.search(body, verb.end()):
        return False
    match = next((m for m in _EVENT.finditer(fact) if m[0].casefold() == verb[0].casefold()), None)
    paraphrased = match is None
    if paraphrased:
        # "went to" and "attended" are interchangeable only with the same object.
        verb = _ATTEND.match(body, verb.start())
        match = _ATTEND.search(fact)
    if not verb or not match or _AMBIGUOUS.search(_WHEN.sub(" ", fact[:match.start()])):
        return False
    subject, owner = _subject(body), _subject(fact)
    if subject and owner and subject != owner and subject != "user":
        return False
    # The subject (e.g. Caroline in both facts) cannot discriminate objects.
    here, target = event_terms(body[verb.end():]), event_terms(fact[match.end():])
    if paraphrased and (not here or not here <= target):
        return False
    if len(here & target) == 1 and here - target and target - here:
        return False  # e.g. a music festival and a food festival
    if not here and not target and verb[0].casefold() in _STANDALONE:
        return bool(subject and subject == owner and verb[0].casefold() not in other.casefold())
    if not _EVENT.search(other):
        return bool(here & target)
    elsewhere = event_terms(other)
    return bool((here - elsewhere) & target) and not (elsewhere - here) & target


def _introduced_event(reaction, following, text, fact):
    """A short reaction can introduce one immediate, first-person event."""
    if not _REACTION.fullmatch(_WHEN.sub("", reaction).strip(" .。!！")):
        return False
    following = following.strip()
    person = _FIRST_PERSON.match(following)
    return bool(person and _EVENT.match(following, person.end())
                and not _QUESTION_OR_QUOTE.search(following) and not _AMBIGUOUS.search(following)
                and len(_EVENT.findall(text)) == len(_EVENT.findall(fact)) == 1
                and _matches_event(following, fact, ""))


def _event_phrase(text: str, fact: str, *, shared=False, allow_lead=True) -> str | None:
    """On shared evidence require a unique clause attributable to this atom."""
    speaker, text = split_speaker(text.strip())
    times = _WHEN.findall(text)
    if not times or (not shared and len(times) > 1):
        return None
    same_actor = speaker_is_subject(fact, speaker)
    if speaker and not same_actor:
        if shared or _subject(fact) not in ('', 'user') or fact.casefold().startswith(speaker.casefold()):
            return None
    # One dated outing does not date a separate fact about a recurring habit.
    action = _EVENT.search(fact)
    frame = _WHEN.sub(" ", fact[:action.start()] if action else fact)
    if _HABIT.search(frame) or _AMBIGUOUS.search(frame) or (not action and len(_SENTENCE.findall(fact)) > 1):
        return None
    found = set()
    sentences = _SENTENCE.findall(text)
    for index, sentence in enumerate(sentences):
        if not _WHEN.search(sentence) or _QUESTION_OR_QUOTE.search(sentence) or _REPORTED.search(sentence):
            continue
        # "Last night was amazing! We celebrated ...". Never use this
        # weaker evidence to correct an already populated date.
        if (allow_lead and same_actor and len(times) == 1 and index + 1 < len(sentences)
                and _introduced_event(sentence, sentences[index + 1], text, fact)):
            return times[0].lower()
        clauses = _CLAUSE.split(sentence.rstrip(".。!！;；\n"))
        for pos, clause in enumerate(clauses):
            expressions = _WHEN.findall(clause)
            if len(expressions) != 1:
                continue
            body = _WHEN.sub(" ", clause).strip()
            # Keep "Yesterday, I..." together, never cross a sentence boundary.
            if _DATE_ONLY.fullmatch(body) and pos + 1 < len(clauses):
                pos += 1
                body = clauses[pos]
                if _WHEN.search(body):
                    continue
            verb = _EVENT.search(body)
            if not verb or _AMBIGUOUS.search(body):
                continue
            if verb[0].lower() == 'held':
                if not re.search(r'\bheld\b', fact, re.I) or not event_terms(body[verb.end():]) & event_terms(fact):
                    continue
            other = " ".join(clauses[:pos] + clauses[pos + 1:]) + " " + text.replace(sentence, "", 1)
            # One citation can still conflate two outings. Compare like
            # descriptions, but do not require word overlap across languages.
            outing = (action and _ATTEND.match(body, verb.start()) and _ATTEND.match(fact, action.start())
                      and verb[0].isascii() == action[0].isascii())
            if (shared or outing or _EVENT.search(other)) and not _matches_event(body, fact, other):
                continue
            found.add(expressions[0].lower())
    return next(iter(found)) if len(found) == 1 else None


def _infer(text: str, day: date, *, fact: str = "", shared=False, allow_lead=True) -> tuple[str, str | None] | None:
    expr = _event_phrase(text, fact, shared=shared, allow_lead=allow_lead)
    if not expr:
        return None
    if expr in ("去年", "last year"):
        return f"{day.year - 1:04}", None
    if expr in ("本月", "这个月", "this month"):
        return day.isoformat()[:7], None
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


def _source_day(message):
    stamp = (datetime.fromisoformat(message["calendar_time"]) if message.get("calendar_time")
             else message_utc(message.get("time")))
    if stamp and stamp.year > 1:
        return stamp.date()
    return None


def fill_event_dates(items, batch):
    users = {m["message_id"]: m for m in batch if m["role"] == "user"}
    refs = [users.keys() & item.source_message_ids for item in items]
    counts = Counter(mid for ids in refs for mid in ids)
    blocked = {mid for mid in counts if len(users[mid]["content"]) > 4096
               or _absolute(users[mid]["content"])}
    for item, ids in zip(items, refs):
        if item.type != "fact" or item.event_end or not ids or ids & blocked:
            continue
        windows = {}
        for mid in ids:
            day = _source_day(users[mid])
            if not day:
                continue
            shared = len(ids) > 1 or counts[mid] > 1 or bool(item.event_start)
            window = _infer(users[mid]["content"], day, fact=item.content, shared=shared,
                            allow_lead=not item.event_start)
            if window:
                windows.setdefault(window, set()).add(day.isoformat())
        if len(windows) != 1:
            continue
        (start, end), days = next(iter(windows.items()))
        # Avoid creating a second, contradictory date next to an explicit
        # date preserved in the summary itself.
        stated = parse_temporal_cue(item.content)
        if (any(not start.startswith(d) for d in stated.explicit_dates)
                or any(start[4:7] != month for month in stated.months)):
            continue
        if item.event_start:
            # Correct only a copied speaking date, never a different date,
            # an explicit range, an instant or an unrelated precision.
            old = item.event_start
            if len(old) not in (10, len(start)) or not all(old == d[:len(old)] for d in days):
                continue
            if old.startswith(start) or end:
                continue
        item.event_start, item.event_end = start, end
