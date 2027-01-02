"""A common, bounded query language for the three SQLite indexes."""
from collections import Counter
from functools import lru_cache
from math import log
import re
import unicodedata

_WORD = re.compile(r'[\u3400-\u9fff]+|[a-zA-Z0-9]+(?:[._/#-][a-zA-Z0-9]+)*|[^\W_]+')
_BOUNDARY = re.compile(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|[._/#-]')
_STOP = set("the what are was were how does and for this that did can you my is from with please about "
            "to of in on an or it be do am me by at as so have has had been would could should some any but ve re ll "
            "什么 如何 哪些 怎么 请问 我们 我的 之前 最近 用户 这个 那个 时候 一下 有什 么是 哪个 么样 是什".split())


def needs_reindex(db, layer, *, revision=2):
    """Record the tokenizer revision in the caller's migration transaction."""
    db.execute("CREATE TABLE IF NOT EXISTS retrieval_versions(layer TEXT PRIMARY KEY, tokenizer INTEGER)")
    row = db.execute("SELECT tokenizer FROM retrieval_versions WHERE layer=?", (layer,)).fetchone()
    if row and row[0] >= revision:
        return False
    db.execute("INSERT OR REPLACE INTO retrieval_versions VALUES (?, ?)", (layer, revision))
    return True


def _stem_en(word):
    # Do not retain arbitrary input or long identifiers in the process cache.
    if 4 <= len(word) <= 64 and word.isascii() and word.isalpha():
        return _cached_stem(word)
    return _stem_uncached(word)


def _stem_uncached(word):
    if len(word) < 4 or not word.isascii() or not word.isalpha():
        return word
    if len(word) > 4 and word.endswith(("ied", "ies")):
        return word[:-3] + "y"
    if word.endswith(("sses", "shes", "ches", "xes", "zes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is", "news")):
        return word[:-1]
    for suffix in ("ing", "ed"):
        root = word.removesuffix(suffix)
        if root != word and len(root) >= 3:
            if root[-1] == root[-2] and root[-1] in "bdgmnprt":
                root = root[:-1]
            return root
    return word


_cached_stem = lru_cache(maxsize=8192)(_stem_uncached)


def _tokens(text, *, stem=True):
    if not text.isascii():
        text = unicodedata.normalize("NFKC", text)
    for match in _WORD.finditer(text):
        word = match.group()
        if '\u3400' <= word[0] <= '\u9fff':
            for i in range(len(word)-1):
                yield word[i:i+2]
        else:
            simple = word.isascii() and word.isalnum() and (word.islower() or word.isdigit())
            parts = (word,) if simple else _BOUNDARY.split(word)
            if len(parts) > 1:
                yield ''.join(parts).casefold()
            for part in parts:
                if len(part) > 1 or part.isdigit():
                    token = part.casefold()
                    yield token
                    if stem and (base := _stem_en(token)) != token:
                        yield base


# Put spaces at query boundaries before building bigrams. Keep the index
# contiguous and avoid splitting words such as 目的地, 的确 and 了解.
_ZH_QUERY_SPLIT = re.compile(
    r"请问|帮我|告诉我|关于|平时|通常|之前|最近|一下|我的|我们|这个|那个|时候|"
    r"有没有|能不能|是不是|怎么样|为什么|是什么|有什么|有哪些|在哪里|在哪儿|"
    r"什么|哪些|哪个|怎么|如何|哪里|哪儿|(?<!目)的(?![确士])|了(?![解不])|[吗呢呀啊哦嘛呗啦咯]"
)


def segment_query(text):
    """Shared Chinese grammatical boundaries, before generating bigrams."""
    return text if text.isascii() else _ZH_QUERY_SPLIT.sub(" ", text)


def query_terms(text, limit=24, *, stem=True):
    def collect(value):
        return dict.fromkeys(t for t in _tokens(value, stem=stem) if t not in _STOP and len(t) <= 128)

    raw = text[:4096]
    segmented = segment_query(raw)
    distinct = collect(segmented)
    if not distinct and segmented != raw:
        distinct = collect(raw)
    return list(distinct)[:limit]


_QUESTION_WORDS = frozenset(
    "when where who whom whose why which her his she he they him them their we our many much "
    "go get tell mention remember".split()
)
_JOINED = str.maketrans("", "", "._/#-")
_SENTENCE = re.compile(r"[\n.!?。！？]+")


def search_terms(text):
    """Remove conversational filler only for L1. Preserve names such as Go and HTTP GET."""
    words = query_terms(text, stem=False, limit=4096)
    protected = {w.casefold() for w in re.findall(r"\b(?:[A-Z]{2,}|Go)\b", text[:4096])}
    focused = [w for w in words if w not in _QUESTION_WORDS or w in protected]
    return (focused or words)[:24]


def independent_terms(query, terms, common):
    """Omit subwords contributed only by a common entity (e.g. Make in CMake)."""
    rest = [t for t in terms if t not in common]
    if not any(t in name for name in common for t in rest):
        return rest
    # Re-tokenize only on a possible collision. Keep a subword if it also
    # occurs on its own or as part of another term in the question.
    text = unicodedata.normalize("NFKC", query[:4096])
    text = _WORD.sub(lambda m: ' ' if m[0].casefold().translate(_JOINED) in common else m[0], text)
    remaining = set(_tokens(text, stem=False))
    return [t for t in rest if t in remaining]


def span_terms(terms):
    return {_stem_en(term) for term in terms}


def span_probes(roots):
    # English stems are prefixes except for -ied/-ies -> y.
    return [(w, w[:-1] if w.endswith("y") else w) for w in roots]


def possible_span_terms(text, probes):
    """A cheap upper bound. Compound tokens can match their joined form."""
    if not text.isascii():
        text = unicodedata.normalize("NFKC", text)
    text = text.casefold()
    if any(c in text for c in "._/#-"):
        text += " " + text.translate(_JOINED)
    return {w for w, prefix in probes if prefix in text}


def _span_matches(atom, roots):
    """Keep distinct sentence matches for both document frequency and scoring."""
    metadata = ' '.join([*atom.entities, *atom.keywords])
    shared = roots.intersection(_tokens(metadata))
    remaining = roots - shared
    if not remaining:
        return [roots]
    matches = set()
    probes = span_probes(remaining)
    long_text = len(atom.content) > 512
    for sentence in _SENTENCE.split(atom.content):
        if long_text:
            upper = possible_span_terms(sentence, probes)
            # Only a single already verified span can dominate this sentence.
            # Its subsets cannot change either document frequency or max score.
            if not upper or any(upper <= match for match in matches):
                continue
        found = remaining.intersection(_tokens(sentence))
        if found == remaining:
            return [roots]
        if found:
            matches.add(frozenset(shared | found))
    return matches or [shared]


def span_coverage(atom, roots):
    """Unweighted single-record coverage."""
    return max(map(len, _span_matches(atom, roots))) / len(roots) if roots else 0.0


def span_scores(candidates, roots):
    """Use only visible, loaded candidates in the first 24 positions."""
    if len(roots) < 2:
        return {}
    spans = {}
    df = Counter()
    for pos, (uid, atom) in enumerate(candidates.items()):
        if pos == 24:
            break
        if atom is not None:
            spans[uid] = _span_matches(atom, roots)
            df.update(set().union(*spans[uid]))
    weights = {w: 1 + .5 * log((len(spans) + 1) / (df[w] + 1)) for w in sorted(roots)}
    total = sum(weights.values())
    return {uid: max(sum(weights[w] for w in sorted(match)) for match in matches) / total
            for uid, matches in spans.items()}


def index_text(text, *, stem=True):
    return ' '.join(_tokens(text, stem=stem))


def build_fts_match(terms, *, require_all=False):
    op = ' AND ' if require_all else ' OR '
    return op.join('"' + t.replace('"', '""') + '"' for t in terms if t)


def bigrams(text):
    normalized = re.sub(r'[\W_]+', '', text.casefold())
    return set(zip(normalized, normalized[1:]))


def jaccard_similarity(a, b):
    common = len(a & b)
    return common / (len(a) + len(b) - common) if common else 0.0
