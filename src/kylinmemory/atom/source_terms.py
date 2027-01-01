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
    r"\b(?:instead|wrong|correction|call me|my name)\b|更正|改成|改为|我叫|叫我|我的名字", re.I,
)
_NEGATIVE = re.compile(
    r"\b(?:not|never)\b|n['’]t\b|不(?:要|是|再|喝|吃|爱|用|碰|想|喜欢|太|能|去|看|买|选|接受|适合|推荐|考虑|了)|"
    r"受不了|太吵|讨厌|排斥|拒绝|没(?:有|用|吃|喝|去|买)|别用", re.I,
)
_CLAUSE = re.compile(r"[,，]|\b(?:but|though|although|however)\b|但是|不过|但(?!是)|而是|却", re.I)
_SENTENCE = re.compile(r"[。！？!?;；\n]+|\.(?=\s|$)")
_TERM = re.compile(r"[《「『“【]([\u3400-\u9fff]{2,12})[》」』”】]|[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*")
_HAN = re.compile(r"[\u3400-\u9fff]+")
_ZH_PREDICATE = r"最喜欢|喜欢|最爱|偏爱|必点|[只爱][吃喝看用买]|[买喝吃去看]了"
_ZH_ASSERTION = re.compile(_ZH_PREDICATE + r"|经常去|自己[做煎煮]")
# Split on conversational scaffolding, never into arbitrary fixed-width chunks.
_ZH_BREAK = re.compile(
    _ZH_PREDICATE + r"|(?<=..)(?:用|选)(?=..)|(?<!目)的(?![确士])|了(?![解不])|这种|那种|以及|还有|然后|搭配|"
    r"平时|通常|经常|最近|上次|每天|周末|早上|晚上|通勤|基本|自己|特别|一直|"
    r"习惯|常用|使用|(?:我们|我|用户)(?:在|是)?"
)
_ZH_PREFIX = re.compile(r"^(?:正在|一般|偶尔|有时|家里|那家|收藏|选择|[去在用吃喝看读煎买点选])(?=.{2})")
_ZH_FILLER = frozenset("今天 昨天 明天 现在 之前 以后 时间 时候 一下 觉得 可以 需要 比较 非常 真的 主要 还是 已经".split())


def _chinese_fragments(sentence):
    # Quoted names already have a higher priority and a separate length limit.
    for run in _HAN.findall(_TERM.sub(" ", sentence)):
        for part in _ZH_BREAK.split(run):
            word = _ZH_PREFIX.sub("", part.removesuffix("是"))
            if 2 <= len(word) <= 6 and word not in _ZH_FILLER:
                yield word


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
    frequency = Counter()
    for message in batch:
        refs = owners.get(message['message_id'])
        text = message['content']
        if not refs or message['role'] != 'user' or _SENSITIVE.search(text):
            continue
        sentences = [s.strip() for s in _eligible_sentences(text) if s.strip()]
        if len(refs) > 1:
            sentences = [part for s in sentences for part in (_CLAUSE.split(s) if _HAN.search(s) else [s])]
        for sentence in sentences:
            words = set(search_terms(sentence))
            roots = span_terms(words)
            matches = [i for i in refs if anchors[i] & roots]
            # A short single assertion may be completely paraphrased. Never
            # transfer this fallback to English terms or competing facts.
            if not matches and len(refs) == len(sentences) == 1 and len(sentence) <= 32 and (
                _HAN.fullmatch(sentence) and _ZH_ASSERTION.search(sentence)
                and _HAN.search(items[refs[0]].content) and not _NEGATIVE.search(items[refs[0]].content)
                and len(user_ids.intersection(items[refs[0]].source_message_ids)) == 1
            ):
                i = refs[0]
            elif len(matches) == 1:
                i = matches[0]
            else:
                continue
            if items[i].profile_group in ('basic', 'boundaries') or items[i].type == 'instruction':
                continue
            if not sentence.isascii():
                for word in _chinese_fragments(sentence):
                    key = keyword_key(word)
                    if any(key[j:j+2] in withdrawn_pairs for j in range(len(key)-1)):
                        continue
                    frequency[key] += 1
                    additions[i].setdefault(key, (0, word))
            if not matches:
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
                    additions[i][key] = (rank, word)

    for i, candidates in additions.items():
        item = items[i]
        known = ' '.join([item.content, *item.entities, *item.keywords])
        indexed = set(index_text(known).split())
        normalized = keyword_key(known)
        ordered = sorted(candidates, key=lambda k: (-candidates[k][0], frequency[k], -len(k)))
        extra = []
        fragments = 0
        for k in ordered:
            rank, word = candidates[k]
            if k in normalized or (not rank and fragments >= 4):
                continue
            tokens = set(index_text(k).split())
            if tokens <= indexed:
                continue
            extra.append(word)
            if not rank:
                fragments += 1
            if not word.isascii():
                indexed.update(tokens)
            if len(extra) == 8:
                break
        item.keywords.extend(distinct_keywords(extra, [*item.entities, *item.keywords], limit=8))
