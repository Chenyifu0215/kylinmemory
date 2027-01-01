"""Recover distinctive wording from the user's cited, preprocessed evidence."""
from collections import Counter, defaultdict
import re

from kylinmemory.atom.models import distinct_keywords, keyword_key
from kylinmemory.retrieval.tokenizer import index_text, search_terms, span_terms


# Credential context can be separated from the value by punctuation.
_SENSITIVE = re.compile(
    r"[@*…]|://|\d{6}|\b(?:password|secret|token|pin|redacted)\b|"
    r"(?:api|private|secret)[_ -]?key\b|密码|密钥|验证码", re.I,
)
_FORGET = re.compile(
    r"\b(?:forget|delete|remove)\b|\b(?:do not|don['’]t) (?:remember|store|save)\b|"
    r"忘记|忘掉|删除|别记|不要(?:再)?(?:记住|记录|保存)", re.I,
)
_SKIP_SENTENCE = re.compile(
    r"\b(?:instead|wrong|correction|call me|my name)\b|更正|不再|改成|改为|我叫|叫我|我的名字", re.I,
)
_NEGATIVE = re.compile(r"\b(?:not|never)\b|n['’]t\b|不要|不是", re.I)
_CLAUSE = re.compile(r"[,，]|\b(?:but|though|although|however)\b|但是|不过", re.I)
_SENTENCE = re.compile(r"[。！？!?;；\n]+|\.(?=\s|$)")
_TERM = re.compile(r"[《「『“【]([\u3400-\u9fff]{2,12})[》」』”】]|[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*")
_FILLER = frozenset(
    "please really usually always already actually recently currently because something anything "
    "sometimes another favorite favourite prefer remember information general memory "
    "yesterday tomorrow frequently bought finally without although through together "
    "playing using doing going having getting making taking trying thinking looking "
    "include includes including started still often every there these those where which their would could should".split()
)


def _priority(word):
    if word.isdigit():
        return 2 if 2 <= len(word) <= 4 else 0
    if not word.isascii() or any(ch.isdigit() for ch in word):
        return 4
    if word.isupper() or any(ch.isupper() for ch in word[1:]):
        return 3
    if word.istitle() and len(word) >= 4:
        return 2
    return int(len(word) >= 5)


def _eligible_sentences(text):
    for sentence in _SENTENCE.split(text):
        if not sentence or len(sentence) > 512 or _SKIP_SENTENCE.search(sentence) or _FORGET.search(sentence):
            continue
        if not _NEGATIVE.search(sentence):
            yield sentence
            continue
        for clause in _CLAUSE.split(sentence):
            if clause and not _NEGATIVE.search(clause):
                yield clause


def _forgotten_terms(batch):
    # Scan before collecting aliases: a later request may retract an earlier mention.
    blocked = set()
    withdrawals = []
    for message in batch:
        if message['role'] != 'user':
            continue
        for sentence in _SENTENCE.split(message['content']):
            if _FORGET.search(sentence):
                withdrawals.append(keyword_key(sentence))
                blocked.update(keyword_key(m[1] or m[0]) for m in _TERM.finditer(sentence))
    return blocked, withdrawals


def preserve_source_terms(items, batch):
    """Apply after checkpointing so replay sees the same six model keywords."""
    owners = defaultdict(list)
    anchors = {}
    for i, item in enumerate(items):
        anchors[i] = span_terms(search_terms(' '.join([item.content, *item.entities])))
        for mid in set(item.source_message_ids):
            owners[mid].append(i)

    blocked, withdrawals = _forgotten_terms(batch)
    additions = defaultdict(dict)
    frequency = Counter()
    for message in batch:
        refs = owners.get(message['message_id'])
        text = message['content']
        if not refs or message['role'] != 'user' or _SENSITIVE.search(text):
            continue
        for sentence in _eligible_sentences(text):
            words = set(search_terms(sentence))
            roots = span_terms(words)
            matches = [i for i in refs if anchors[i] & roots]
            if len(matches) != 1:
                continue
            i = matches[0]
            if items[i].profile_group in ('basic', 'boundaries') or items[i].type == 'instruction':
                continue
            for match in _TERM.finditer(sentence):
                word = match[1] or match[0]
                if not 2 <= len(word) <= 32 or word.casefold() in _FILLER:
                    continue
                if word.isalpha() and word.isascii() and word.casefold() not in words:
                    continue
                if rank := _priority(word):
                    key = keyword_key(word)
                    # Chinese names can be quoted in one sentence but bare in another.
                    if key in blocked or (match[1] and any(key in text for text in withdrawals)):
                        continue
                    frequency[key] += 1
                    additions[i].setdefault(key, (rank, word))

    for i, candidates in additions.items():
        item = items[i]
        known = ' '.join([item.content, *item.entities, *item.keywords])
        indexed = set(index_text(known).split())
        normalized = keyword_key(known)
        ordered = sorted(candidates, key=lambda k: (-candidates[k][0], frequency[k], -len(k)))
        extra = [candidates[k][1] for k in ordered if k not in normalized
                 and not set(index_text(k).split()) <= indexed]
        item.keywords.extend(distinct_keywords(extra, [*item.entities, *item.keywords], limit=8))
