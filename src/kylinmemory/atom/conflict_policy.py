"""Local checks for destructive L1 decisions. A search hit alone proves no identity."""
from __future__ import annotations

import re
from datetime import datetime

from kylinmemory.retrieval.tokenizer import search_terms, span_terms
from .models import Atom, keyword_key


_FIX = re.compile(
    r"更正|纠正|说错|改口|(?:日期|时间)改[成为]|不是.{1,30}而是|"
    r"\b(?:correction|corrected|actually\b.{1,40}\bnot|meant to say|was wrong)\b", re.I)
_CORRECTION = re.compile(_FIX.pattern + r"|改为|改成|改名|\b(?:instead of|renamed)\b", re.I)
_RELATION = re.compile(r"因为|因此|导致|属于|引起|\b(?:because|resulted in|caused|part of|due to)\b", re.I)
_REPEATED = re.compile(r"又一次|再次|另外一次|另一次|\b(?:another|again|second time)\b", re.I)
_DATE_DETAIL = re.compile(r"补充(?:日期|时间)|那次.{0,24}(?:日期|时间|是在)|"
                          r"\b(?:the date (?:was|of)|that (?:trip|visit|event) was)\b", re.I)
_SPEAKER = re.compile(r"^([\w. -]{1,40})[:：](?!\d)\s*")
_NAME = re.compile(r"^([A-Z][a-z]+)(?=(?:['’]s)?\s+[a-z])")
_ZH_NAME = re.compile(r"^([\u3400-\u9fff]{2,4}?)(?=(?:昨天|今天|上周|去年|目前|现在)?(?:住在|喜欢|去了|参加|买了|计划|打算))")
_FAMILY = r"(?:母亲|父亲|妈妈|爸爸|丈夫|妻子|女儿|儿子|姐姐|妹妹|哥哥|弟弟|爷爷|奶奶|外公|外婆)"
_OWNER = r"(?:(?:用户|我)的?|[\u3400-\u9fff]{2,4}的)"
_POSSESSIVE = re.compile(
    rf"^(?:{_OWNER}?{_FAMILY}|{_OWNER}(?:朋友|同事|猫(?!粮|砂)|狗(?!粮)|宠物(?!食品|用品)))"
    r"|^(?:(?:the )?\w+['’]s|my) (?:(?:older|younger|elder|little|big) )?"
    r"(?:mother|father|mom|dad|wife|husband|daughter|son|brother|sister|grandmother|grandfather|"
    r"friend|colleague|cat|dog|pet)\b",
    re.I)
_SHORT_HOME = re.compile(
    rf"^(?:{_OWNER}?{_FAMILY}|用户|我)(?:现在|目前|一直|仍然|已经|现)?住"
    r"(?!院|址|宿费|过|了|进|着|得|不|的|满|下)(?=[\u3400-\u9fffA-Za-z])")
_PROJECT = re.compile(
    r"^(?:(?:项目|工单)\s*#?\s*([a-z0-9_-]+|[\u3400-\u9fff]{2,10}?(?=的|需要|已|要|将|计划|准备|[，, ]))"
    r"|(?:project|ticket)\s+#?([\w-]+))", re.I)
_GENERIC = frozenset("the this that project current new today yesterday last my i we 昨天 今天 上周 去年 目前 现在".split())
_FRAME = re.compile(r"用户|现在|目前|喜欢|偏好|已经|希望|计划|正在|经常|曾经|仍然|依然")
_FILLER = frozenset("user now currently like love prefer want plan recently also really just still".split())
_ACTIVITY = frozenset("visit attend join buy bought go went take took".split())
_ATTENDED = re.compile(
    r"(?:参加|参与|出席|报名)(?:了|过)?\s*(?:一场|一次|这次|那次)?([^，,。.!！？?、;；\n]+)"
    r"|\b(?:attended|joined|participated in|ran)\s+(?:(?:the|an?)\s+)?([^,.!?;\n]+)", re.I)
_NUMBER = re.compile(r"\d+(?:[.:/-]\d+)*")
_STATE = re.compile(
    r"(?P<residence>住在|居住地|现居|搬到|\b(?:residence|lives? in|based in|moved to)\b)"
    r"|(?P<address>称呼|姓名|昵称|叫[我他她]|\b(?:preferred name|nickname|call me|prefers? to be called)\b)"
    r"|(?P<employer>就职于|任职于|工作单位|雇主|\b(?:employer|employed by|works? (?:at|for))\b)"
    r"|(?P<package_manager>(?:默认|首选)的?包管理(?:器|工具)|\b(?:default|preferred) package manager\b)"
    r"|(?P<email>邮箱|\bemail\b)", re.I)
_CHANGE = re.compile(
    r"现在|目前|现居|变为|改用|改成|改为|换成|换为|换到|搬到|迁至|改名|切换至|"
    r"\b(?:now|currently|moved to|switched|changed|renamed)\b", re.I)
_UNCERTAIN = re.compile(
    r"以前|曾经|计划|打算|考虑|准备|可能|临时|暂时|想要|将要|"
    r"\b(?:formerly|previously|used to|plans?|planning|considering|might|would|will|temporarily)\b", re.I)
_PET_NAME = re.compile(
    r"(猫|狗|宠物)(?:名?叫|改名)|\b(pet|dog|cat) named\b|\brenamed (?:his|her|their|my) (pet|dog|cat)\b",
    re.I)
_NEGATION = re.compile(r"不再|不喜欢|没有|禁止|拒绝|不[吃喝用爱]|未完成|\b(?:not|never|no longer)\b|n['’]t\b", re.I)


def _owner(text: str) -> str:
    if match := _POSSESSIVE.match(text):
        # “姐姐”, “我姐姐” and “用户的姐姐” have the same implicit owner.
        # Keep other people's names and speaker labels distinct.
        return keyword_key(re.sub(rf"^(?:用户|我)的?(?={_FAMILY})", "", match[0]))
    return ""


def _subject(text: str) -> str:
    """Only use a leading name as a veto. A shared name is never enough to merge."""
    text = text.strip()
    speaker = _SPEAKER.match(text)
    if speaker:
        owner = _owner(text[speaker.end():])
        return keyword_key(speaker[1]) + ("/" + owner if owner else "")
    if owner := _owner(text):
        return owner
    if project := _PROJECT.match(text):
        return keyword_key(project[0])
    if re.match(r"^(?:用户|我(?!们)|(?:(?:the )?user|I|my)\b)", text, re.I):
        return "user"
    name = _NAME.match(text) or _ZH_NAME.match(text)
    if name and name[1].casefold() not in _GENERIC:
        return name[1].casefold()
    return ""


def speaker_is_subject(fact: str, name: str) -> bool:
    """A speaker's relative or a longer name is not the speaker."""
    if not name:
        return _subject(fact) == 'user' and bool(re.match(r"(?:(?:the )?user\b(?!['’])|用户(?!的))", fact, re.I))
    if fact[:len(name)].casefold() != name.casefold():
        return False
    suffix = fact[len(name):]
    if name.isascii():
        return not re.match(r"[\w'’-]", suffix)
    return not suffix.startswith('的') and _subject(fact) in ('', name.casefold())


def _terms(text: str) -> set[str]:
    return span_terms(search_terms(_FRAME.sub(" ", text))) - _FILLER


def _slot(text: str) -> str | None:
    if name := _PET_NAME.search(text):
        return next(part for part in name.groups() if part).casefold()
    states = {m.lastgroup for m in _STATE.finditer(text)}
    if _SHORT_HOME.match(_SPEAKER.sub("", text.strip())):
        states.add("residence")
    return states.pop() if len(states) == 1 else None


def _same_object(new: Atom, old: Atom) -> bool:
    a, b = _subject(new.content), _subject(old.content)
    if a and b and a != b:
        return False
    if new.type == old.type == "artifact":
        left, right = (x.metadata.get("artifact_ref") for x in (new, old))
        if left and right:
            return left == right
    if keyword_key(new.content) == keyword_key(old.content):
        return True
    new_slot, old_slot = _slot(new.content), _slot(old.content)
    if new_slot and old_slot:
        return a == b and new_slot == old_slot
    before, after = _terms(old.content) - {a, b}, _terms(new.content) - {a, b}
    independent = new.type == old.type == "fact" and not _CORRECTION.search(new.content)
    if independent:
        # A long shared topic can dominate bigram overlap even when the two
        # activities differ. A more detailed description can retain the title.
        previous, current = _ATTENDED.search(old.content), _ATTENDED.search(new.content)
        if previous and current:
            x, y = (keyword_key(m[1] or m[2]) for m in (previous, current))
            if x not in y and y not in x:
                return False
        before -= _ACTIVITY
        after -= _ACTIVITY
    shared = before & after
    if not shared:
        return False
    # The shorter description may be a concise restatement. Incidental shared
    # words, derived keywords and the scene label cannot establish identity.
    shorter = min(len(before), len(after))
    if independent:
        return len(shared) >= 2 and 3 * len(shared) >= 2 * shorter
    if len(shared) >= 2 and (2 * len(shared) >= shorter or
                            (len(shared) >= 4 and new.scene_name and new.scene_name == old.scene_name)):
        return True
    return shorter == 1 and (new.type == old.type == "persona" or
                             bool(_CORRECTION.search(new.content)))


def _state_change(new: Atom, old: Atom) -> bool:
    """Permit a dated change to one person's current attribute, never a repeat event."""
    if (not new.event_start or new.event_end or old.event_end or new.is_ephemeral or old.is_ephemeral
            or new.type not in {"persona", "fact"} or old.type not in {"persona", "fact"}
            or not _CHANGE.search(new.content) or _UNCERTAIN.search(new.content)
            or _NEGATION.search(new.content) or _REPEATED.search(new.content)):
        return False
    subject, slot = _subject(new.content), _slot(new.content)
    if not subject or subject != _subject(old.content) or not slot or slot != _slot(old.content):
        return False
    if not old.event_start:
        return True
    # If either date is partial, overlapping periods have no reliable order.
    precision = min(len(new.event_start), len(old.event_start))
    if precision <= 10:
        return new.event_start[:precision] > old.event_start[:precision]
    return datetime.fromisoformat(new.event_start) > datetime.fromisoformat(old.event_start)


def _event_compatible(new: Atom, old: Atom, action: str | None = None) -> bool:
    correction = _CORRECTION.search(new.content)
    if new.event_fields() != old.event_fields():
        # Changes to ongoing state are updates only. A merge or confirmation
        # would incorrectly make evidence for the old value support the new one.
        return bool(new.event_start and (
            (action in (None, "update") and (_FIX.search(new.content) or _state_change(new, old)))
            or (action != "skip" and not old.event_start and _DATE_DETAIL.search(new.content))))
    if new.type == old.type == "fact" and _REPEATED.search(new.content) and not correction:
        return bool(new.source_message_ids and set(new.source_message_ids) <= set(old.source_message_ids))
    return True


def comparable(new: Atom, old: Atom, *, same_scene: bool) -> bool:
    """Keep explicit relationship opportunities separate from replacement rights."""
    if _event_compatible(new, old) and _same_object(new, old):
        return True
    if _RELATION.search(new.content):
        return same_scene or bool(set(new.entities) & set(old.entities))
    return False


def allows(action: str, new: Atom, old: Atom, replacement: str = "") -> bool:
    if (new.teamId, new.userId, new.agentId, new.taskId) != (old.teamId, old.userId, old.agentId, old.taskId):
        return False
    if not _event_compatible(new, old, action) or not _same_object(new, old):
        return False
    correction = bool(_CORRECTION.search(new.content))
    left, right = _terms(old.content), _terms(new.content)
    merged = _terms(replacement)
    if action != "skip":
        subject, result = _subject(new.content), _subject(replacement)
        if subject and result and subject != result:
            return False
    if action == "update":
        # An update may change the value, but the result must still reflect
        # the new assertion. In particular do not replace it with another ID's text.
        # A paraphrase can introduce new wording ("containerized"). Reject
        # a result made exclusively of the old assertion's terms.
        if right - left and merged <= left:
            return False
        return _same_object_text(new, replacement)
    if (new.valid_from, new.valid_until, new.is_ephemeral) != (old.valid_from, old.valid_until, old.is_ephemeral):
        return False
    if bool(_NEGATION.search(new.content)) != bool(_NEGATION.search(old.content)):
        return False
    if action == "skip":
        return (new.type == old.type and new.metadata == old.metadata
                and (right or keyword_key(new.content) == keyword_key(old.content))
                and right <= left
                and set(_NUMBER.findall(new.content)) <= set(_NUMBER.findall(old.content))
                and (not correction or keyword_key(new.content) == keyword_key(old.content)))
    if not replacement or correction:
        return False
    if _slot(new.content) and left - right and right - left:
        return False
    if old.type == new.type and any(new.metadata.get(k, v) != v for k, v in old.metadata.items()):
        return False
    if any(diff and not diff & merged for diff in (left - right, right - left)):
        return False
    # A model may accidentally return just the latest clause, or even the
    # content of an unrelated neighbor. A merge must still describe both inputs.
    return all(_same_object_text(atom, replacement) for atom in (new, old))


def _same_object_text(atom: Atom, replacement: str) -> bool:
    source = _terms(atom.content)
    if not source:
        return keyword_key(atom.content) in keyword_key(replacement)
    return (2 * len(source & _terms(replacement)) >= len(source)
            and set(_NUMBER.findall(atom.content)) <= set(_NUMBER.findall(replacement)))
