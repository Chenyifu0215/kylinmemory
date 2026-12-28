"""A common, bounded query language for the three SQLite indexes."""
import re
import unicodedata
from collections import Counter

_WORD = re.compile(r'[\u3400-\u9fff]+|[a-zA-Z0-9]+(?:[._/#-][a-zA-Z0-9]+)*|[^\W_]+')
_BOUNDARY = re.compile(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|[._/#-]')
_STOP = set("the what are was were how does and for this that did can you my is from with please about "
            "什么 如何 哪些 怎么 请问 我们 我的 之前 最近 用户 这个 那个 时候 一下 有什 么是 哪个 么样 是什".split())


def _tokens(text):
    for match in _WORD.finditer(unicodedata.normalize("NFKC", text)):
        word = match.group()
        if '\u3400' <= word[0] <= '\u9fff':
            for i in range(len(word)-1):
                yield word[i:i+2]
        else:
            parts = _BOUNDARY.split(word)
            if len(parts) > 1:
                yield ''.join(parts).casefold()
            for part in parts:
                if len(part) > 1 or part.isdigit():
                    yield part.casefold()


def query_terms(text, limit=24):
    distinct = dict.fromkeys(t for t in _tokens(text[:4096]) if t not in _STOP and len(t) <= 128)
    return list(distinct)[:limit]


def index_text(text):
    return ' '.join(_tokens(text))


def build_fts_match(terms, *, require_all=False):
    op = ' AND ' if require_all else ' OR '
    return op.join('"' + t.replace('"', '""') + '"' for t in terms if t)


def extract_local_keywords(text, limit=8):
    counts = Counter(t for t in _tokens(text) if t not in _STOP and len(t) <= 64)
    return [t for t, n in counts.most_common() if n > 1 or len(t) > 3][:limit]


def bigrams(text):
    normalized = re.sub(r'[\W_]+', '', text.casefold())
    return set(zip(normalized, normalized[1:]))


def jaccard_similarity(a, b):
    common = len(a & b)
    return common / (len(a) + len(b) - common) if common else 0.0
