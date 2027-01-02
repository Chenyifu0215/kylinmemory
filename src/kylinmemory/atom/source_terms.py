"""Recover distinctive wording from the user's cited, preprocessed evidence."""
from collections import Counter, defaultdict
import re

from kylinmemory.atom.models import distinct_keywords, keyword_key
from kylinmemory.retrieval.tokenizer import index_text, search_terms, segment_query, span_terms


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
    r"\b(?:instead|wrong|correction|call me|my name)\b|更正|改成|改为|我叫|叫我|我的名字", re.I,
)
_NEGATIVE = re.compile(r"\b(?:not|never)\b|n['’]t\b|不|没|拒绝|讨厌|排斥|别用", re.I)
# A previous state can be superseded without invalidating the rest of the sentence.
_ZH_OLD_STATE = re.compile(r"以前我?(?:住|使用|用|在|是)|曾经我?(?:住|使用|用|是)")
_CLAUSE = re.compile(r"[,，]|\b(?:but|though|although|however)\b|但是|不过|但(?!是)|而是|却", re.I)
_SENTENCE = re.compile(r"[。！？!?;；\n]+|\.(?=\s|$)")
_TERM = re.compile(r"[《「『“【]([\u3400-\u9fff]{2,12})[》」』”】]|[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*")
_HAN = re.compile(r"[\u3400-\u9fff]+")


def _short_assertion(sentence):
    if _HAN.search(sentence) and len(sentence) > 48:
        return False
    if re.search(r"\b(?:but|whereas|while|however|and (?:I|my|we))\b", sentence, re.I):
        return False
    return not _CLAUSE.search(sentence)


def _chinese_fragments(sentence):
    """Preserve whole spans up to the quoted-name limit, not guesses about word boundaries."""
    for run in _HAN.findall(segment_query(sentence)):
        if 2 <= len(run) <= 12:
            yield run


_FILLER = frozenset(
    "please really daily usually always already actually recently currently because something anything "
    "sometimes another favorite favourite prefer remember information general memory "
    "yesterday tomorrow frequently bought finally without although through together "
    "playing using doing going having getting making taking trying thinking looking "
    "include includes including started still often every there these those where which their would could should".split()
)


# Keep title case in names such as Great Britain.
_CASUAL = frozenset(
    "great awesome amazing things stuff other others around during after before while being myself yourself "
    "ourselves definitely probably certainly makes seems totally quite pretty literally think guess thought "
    "gotta kinda sorta gonna wanna".split()
)


# Between ordinary English words and names/numbers. Also marks the capped group.
_FRAGMENT_RANK = 2


def _priority(word):
    if word in _CASUAL:
        return 0
    if word.isdigit():
        return 3 if 2 <= len(word) <= 4 else 0
    if not word.isascii() or any(ch.isdigit() for ch in word):
        return 5
    if word.isupper() or any(ch.isupper() for ch in word[1:]):
        return 4
    if word.istitle() and len(word) >= 4:
        return 3
    return int(len(word) >= 5)


def _eligible_sentences(text):
    for sentence in _SENTENCE.split(text):
        if not sentence or len(sentence) > 512 or _SKIP_SENTENCE.search(sentence) or _FORGET.search(sentence):
            continue
        # Keep independently stated clauses separate, including when only
        # one atom cites a message containing several facts.
        if not (_HAN.search(sentence) or _NEGATIVE.search(sentence)):
            yield sentence
            continue
        for clause in _CLAUSE.split(sentence):
            if clause and not _NEGATIVE.search(clause) and not _ZH_OLD_STATE.search(clause):
                yield clause


def _forgotten_terms(batch):
    # Scan before collecting aliases: a later request may retract an earlier mention.
    blocked = set()
    withdrawals = []
    withdrawn_pairs = set()
    for message in batch:
        if message['role'] != 'user':
            continue
        for sentence in _SENTENCE.split(message['content']):
            if _FORGET.search(sentence):
                withdrawals.append(keyword_key(sentence))
                # A withdrawn name may be embedded in a longer unquoted phrase.
                for run in _HAN.findall(withdrawals[-1]):
                    withdrawn_pairs.update(run[j:j+2] for j in range(len(run)-1))
                blocked.update(keyword_key(m[1] or m[0]) for m in _TERM.finditer(sentence))
    return blocked, withdrawals, withdrawn_pairs


def preserve_source_terms(items, batch):
    """Apply after checkpointing so replay sees the same six model keywords."""
    owners = defaultdict(list)
    anchors = {}
    for i, item in enumerate(items):
        anchors[i] = span_terms(search_terms(' '.join([item.content, *item.entities])))
        for mid in set(item.source_message_ids):
            owners[mid].append(i)

    user_ids = {m['message_id'] for m in batch if m['role'] == 'user'}
    blocked, withdrawals, withdrawn_pairs = _forgotten_terms(batch)
    additions = defaultdict(dict)
    for message in batch:
        refs = owners.get(message['message_id'])
        text = message['content']
        if not refs or message['role'] != 'user' or _SENSITIVE.search(text):
            continue
        if text.endswith(('?', '？')) and not _SENTENCE.search(text[:-1]):
            continue
        sentences = [s.strip() for s in _eligible_sentences(text) if s.strip()]
        for sentence in sentences:
            words = set(search_terms(sentence))
            roots = span_terms(words)
            matches = [i for i in refs if anchors[i] & roots]
            # Trust a unique citation for a single paraphrased statement in
            # either language. Competing sources still need a lexical anchor.
            if not matches and len(refs) == len(sentences) == 1 and (
                _short_assertion(sentence)
                and not _NEGATIVE.search(items[refs[0]].content)
                and len(user_ids.intersection(items[refs[0]].source_message_ids)) == 1
            ):
                i = refs[0]
            elif len(matches) == 1:
                i = matches[0]
            else:
                continue
            if items[i].profile_group in ('basic', 'boundaries') or items[i].type == 'instruction':
                continue
            # Prefer explicitly delimited names over residual text around a quote.
            terms = list(_TERM.finditer(sentence))
            if not sentence.isascii() and not any(m[1] for m in terms):
                for word in _chinese_fragments(sentence):
                    key = keyword_key(word)
                    if any(key[j:j+2] in withdrawn_pairs for j in range(len(key)-1)):
                        continue
                    additions[i].setdefault(key, (_FRAGMENT_RANK, word))
            for match in terms:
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
                    if key not in additions[i] or rank > additions[i][key][0]:
                        additions[i][key] = (rank, word)

    # Count owners, so repeated mentions within one atom do not dilute a name.
    frequency = Counter(key for candidates in additions.values() for key in candidates)
    for i, candidates in additions.items():
        item = items[i]
        known = ' '.join([item.content, *item.entities, *item.keywords])
        indexed = set(index_text(known).split())
        normalized = keyword_key(known)
        labels = [keyword_key(kw) for kw in item.keywords if len(kw) >= 2]
        ordered = sorted(candidates, key=lambda k: (-candidates[k][0], frequency[k], -len(k)))
        extra = []
        fragments = fragment_chars = 0
        for k in ordered:
            rank, word = candidates[k]
            if k in normalized:
                continue
            if rank == _FRAGMENT_RANK:
                # Do not dilute an explicit label with a longer phrase containing it.
                if fragments >= 6 or fragment_chars + len(word) > 48 or any(label in k for label in labels):
                    continue
            tokens = set(index_text(k).split())
            if tokens <= indexed:
                continue
            extra.append(word)
            if rank == _FRAGMENT_RANK:
                fragments += 1
                fragment_chars += len(word)
            if not word.isascii():
                indexed.update(tokens)
            if len(extra) == 8:
                break
        item.keywords.extend(distinct_keywords(extra, [*item.entities, *item.keywords], limit=8))
