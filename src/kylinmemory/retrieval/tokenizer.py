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


# Put spaces at query boundaries before building bigrams. Keep the index
# contiguous and avoid splitting words such as 目的地, 的确 and 了解.
_ZH_QUERY_SPLIT = re.compile(
    r"请问|帮我|告诉我|关于|平时|通常|之前|最近|一下|我的|我们|这个|那个|时候|"
    r"有没有|能不能|是不是|怎么样|为什么|是什么|有什么|有哪些|在哪里|在哪儿|"
    r"什么|哪些|哪个|怎么|如何|哪里|哪儿|(?<!目)的(?![确士])|了(?![解不])|[吗呢呀啊哦嘛呗啦咯]"
)


def query_terms(text, limit=24):
    def collect(value):
        return dict.fromkeys(t for t in _tokens(value) if t not in _STOP and len(t) <= 128)

    raw = text[:4096]
    segmented = _ZH_QUERY_SPLIT.sub(" ", raw)
    distinct = collect(segmented)
    if not distinct and segmented != raw:
        distinct = collect(raw)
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
