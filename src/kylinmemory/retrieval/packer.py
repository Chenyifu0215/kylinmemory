"""Bound prompt size and avoid repeating evidence already covered by facts."""
import re
from datetime import timezone
from functools import cached_property

from kylinmemory.common.timestamps import message_utc
from kylinmemory.security.redact import redact_sensitive_text
from .qa_evidence import period_hint, time_question
from .tokenizer import bigrams, jaccard_similarity


# Bare years and software names are weak evidence of a raw-message lookup.
RAW_CUE = re.compile(
    r"[/\\_#]|(?<![a-z])[a-z]+-[a-z0-9]+|(?<!\d)\d+[a-z]+|原话|报错|错误码|取件码|验证码|密码|日志"
    r"|\b(?:logs?|verbatim|error code|tracking number)\b", re.I | re.ASCII)

REPLY_CUE = re.compile(
    r"(?:上次|之前|刚才|前面|先前).{0,15}(?:你|助手|回答|回复|建议|推荐)|"
    r"(?:你|助手).{0,12}(?:回答过|回复过|说过|推荐过|建议过|上次|之前|刚才|当时)|"
    r"\b(?:previous (?:chat|conversation|answer|reply)|your (?:previous|last|earlier) (?:reply|answer|message)|"
    r"you (?:previously |once |had )?(?:recommended|told|provided|suggested|said|mentioned|gave|wrote)|"
    r"did you (?:recommend|suggest|say|mention|call|write)|we (?:discussed|talked about)|last time we)\b", re.I)
LAST_REPLY = re.compile(
    r"(?:(?:你(?:上次|刚才|之前)|(?:上次|刚才|之前)你)(?:是怎么回答的|说了?什么|回复了?什么)|"
    r"what did you (?:just )?say(?: last time)?|what was your (?:last|previous) (?:answer|reply|message))"
    r"[？?。.!！]*", re.I)

_EVIDENCE_QUERY = re.compile(
    r"原文|原句|逐字|引用|证据|出处|来源|怎么(?:说|描述|写)|哪(?:条|次)消息|"
    r"(?:什么时候|何时|哪天).{0,12}(?:说|提|发)|订单号|版本号|文件路径|编号|序列号|"
    r"\d|\b(?:quote|source|evidence|exact|original|path|version|when did I|what did I say)\b",
    re.I | re.ASCII,
)
_NAME_QUERY = re.compile(r"^(?:请问)?(?:我的?)?([\u3400-\u9fffA-Za-z]{1,12})(?:叫什么(?:名字)?|的名字是什么)[？?。]?$")
_NAME_VALUE = re.compile(r"(?:名叫|名字是|叫做|叫)[「“]?([\w-]+)[」”]?(?=[，,。！!；;\s]|$)")


def _covered_by_fact(raw, fact, query):
    """Require a concrete match. A source ID alone cannot prove coverage."""
    def statement(text):
        text = text.strip().rstrip("。！!")
        return re.sub(r"^(?:用户|我)(?=的|喜欢|养|偏好|使用|常用|住在|希望|习惯)", "", text)

    if statement(raw) == statement(fact):
        return True
    # A single name question can be answered even if the source also mentions age, etc.
    subject = _NAME_QUERY.fullmatch(query)
    if subject and subject[1] in raw and subject[1] in fact:
        names = _NAME_VALUE.findall(raw)
        values = _NAME_VALUE.findall(fact)
        if len(names) != 1 or len(values) != 1:
            return False
        # “名叫年糕的橘猫” includes the subject after the name.
        if values == names or (values[0].startswith(names[0] + "的") and values[0].endswith(subject[1])):
            return not re.search(r"不|没|并非|改名|曾经|以前|现在|[？?]", raw + fact)
    return False


_DEDUP_KEY_RE = re.compile(r'\d+|不|无|未|禁止|否|\b(?:no|not|never)\b')


class _DedupText:
    """Keep only the text until a comparison needs its features."""

    def __init__(self, text):
        self.text = text

    @cached_property
    def key(self):
        # Small changes to numbers and negations can reverse the meaning.
        return _DEDUP_KEY_RE.findall(self.text.casefold())

    @cached_property
    def grams(self):
        return bigrams(self.text)


def distinct(text, seen, threshold):
    candidate = _DedupText(text)
    if any(candidate.key == prior.key and jaccard_similarity(candidate.grams, prior.grams) >= threshold
           for prior in seen):
        return False
    seen.append(candidate)
    return True


def deduplicate_atoms(ranked, threshold=0.9):
    seen = {}
    for atom, scores in ranked:
        scope = (atom.teamId, atom.userId, atom.agentId, atom.taskId, atom.type, atom.event_start, atom.event_end)
        if distinct(atom.content, seen.setdefault(scope, []), threshold):
            yield atom, scores


def pack_context(hits, *, l0_hits=(), scenes=(), max_context_chars=3500, max_context_tokens=None,
                 dedup_threshold=0.9, query="", calendar_zone=timezone.utc):
    budget = max(0, int(max_context_chars))
    if max_context_tokens is not None:
        budget = min(budget, max(0, int(max_context_tokens))*2)
    seen, sections = [], []
    facts, sources = [], {}
    # Only rely on facts guaranteed to fit even with all three sections present.
    fact_space = max(0, budget - 4) * 55 // 100 - len("[atom-memory] recalled L1 atoms (informational):")
    for atom, _ in hits:
        span = " to ".join(atom.event_fields().values())
        text = f"[{span}] {atom.content}" if span else atom.content
        if distinct(text, seen, dedup_threshold):
            facts.append(f"[{atom.type}|{atom.scene_name or 'general'}] {text}")
            fact_space -= len(facts[-1]) + 1
            if fact_space >= 0:
                for mid in atom.source_message_ids:
                    sources.setdefault(mid, []).append(atom.content)
    query = query.strip()
    when = time_question(query)
    explicit = RAW_CUE.search(query) or _EVIDENCE_QUERY.search(query) or REPLY_CUE.search(query)
    evidence, included = [], set()
    for h in l0_hits:
        if h.role not in ("user", "assistant"):
            continue
        if not query:
            if not distinct(h.content, seen, dedup_threshold):
                continue
        elif not explicit and h.role == "user" and any(
            _covered_by_fact(h.content, fact, query) for fact in sources.get(h.message_id, ())
        ):
            continue
        if not explicit:
            key = (h.role, h.content)
            if key in included:
                continue
            included.add(key)
        text = redact_sensitive_text(h.content, force=True)
        stamp = message_utc(getattr(h, "timestamp", None))
        sent = ""
        if stamp:
            day = stamp.astimezone(calendar_zone).date()
            sent = f"[sent {day}] "
            if when:
                sent += period_hint(text, day)
        evidence.append(f"{sent}[{h.role} #{h.message_id}] {text}")
    weights = []
    for name, lines in [('L1 atoms', facts), ('L0 evidence', evidence), ('L2 scenes', scenes)]:
        if lines:
            weights.append({'L1 atoms': 55, 'L0 evidence': 25, 'L2 scenes': 20}[name])
            sections.append(f'[atom-memory] recalled {name} (informational):\n' + '\n'.join(lines))
    room = max(0, budget - 2*(len(sections)-1))
    sizes = [0]*len(sections)
    total = sum(weights)
    # Satisfy short sections first, then split the remaining space by weight.
    for i in sorted(range(len(sections)), key=lambda i: len(sections[i]) / weights[i]):
        sizes[i] = min(len(sections[i]), room * weights[i] // total)
        room -= sizes[i]
        total -= weights[i]

    def clip(section, size):
        if len(section) <= size:
            return section
        prefix = section[:size]
        # Prefer whole entries when there is room for at least one.
        return prefix.rsplit('\n', 1)[0] if prefix.count('\n') >= 2 else prefix

    return '\n\n'.join(clip(s, n) for s, n in zip(sections, sizes))[:budget]
