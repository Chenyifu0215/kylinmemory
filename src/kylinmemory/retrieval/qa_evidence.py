"""Select and present QA evidence after ranking, without changing L1 scores."""
import re

from kylinmemory.common.timestamps import message_utc
from kylinmemory.security.context_fence import build_memory_context_block
from .temporal import parse_temporal_cue, relative_window
from .tokenizer import index_text, possible_span_terms, search_terms, span_probes, span_terms


_TIME_QUESTION = re.compile(
    r"(?:^\s*|\b(?:remember|know|recall|tell me|since|until|and) )when\b"
    r"|\b(?:how long ago|(?:what|which) (?:day|date|week|month|year|time))\b"
    r"|何时|什么时候|哪一?(?:[天年日周]|个?月)|几[点月号]|多久前", re.I)
_PERIOD = re.compile(
    r"\b(?:(?:last|this|next) (?:year|month)|last week)\b|[去今明]年|本月|[上这下]个月|上周(?![一二三四五六日天末])",
    re.I)
_COUNT_QUESTION = re.compile(r"\bhow (?:many|much|often|frequently|long)\b|多少|多[久远]|几[次个天年]|频率", re.I)
_TIME = re.compile(
    r"\b(?:yesterday|today|tomorrow|ago|last (?:night|week\w*|month|year|\w+day)|this (?:week|month|year))\b"
    r"|[前昨今明][天晚]|[上本这下](?:个?月|周|星期)|[去今明]年|[天周月年]前|\d{4}[-年/]", re.I)
_COUNT = re.compile(
    r"\d|[一二两三四五六七八九十百]+[次个天年月]|每[日天周月季年]|"
    r"\b(?:once|twice|every|daily|weekly|monthly|quarterly|annually)\b|"
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve) "
    r"(?:times?|days?|weeks?|months?|years?)\b", re.I)
_STAMP = re.compile(r"(?<!\d)(?:19|20)\d\d(?:[-/年]\d{1,2}(?:[-/月]\d{1,2}日?)?)?(?!\d)")
_SPEAKER = re.compile(r"^([\w.-]{1,40})[:：]\s*")
_SENTENCE = re.compile(r"[^。.!！？?\n]+[。.！!?？]?")
_FIRST_PERSON = re.compile(r"\b(?:I|we|our|my|me)\b|我", re.I)
_QUOTED = re.compile(r'["“《「]([^"“”《》「」\n]{2,64})["”》」]')


def time_question(query):
    return bool(_TIME_QUESTION.search(query or ''))


def count_question(query):
    return bool(_COUNT_QUESTION.search(query))


def has_quantity(text):
    # An ISO date alone does not answer "how many" or "how often".
    return bool(_COUNT.search(_STAMP.sub(' ', text)))


def has_time(text):
    return bool(_TIME.search(text) or parse_temporal_cue(text).active)


def source_body(text):
    return _SPEAKER.sub("", text[:2048])


def attributed_text(text, name):
    """A speaker label does not make a question about the listener a self-report."""
    speaker = _SPEAKER.match(text)
    if not speaker:
        return text
    if speaker[1].casefold() != name:
        return ''
    statements = [s for s in _SENTENCE.findall(text, speaker.end())
                  if not s.endswith(('?', '？')) and _FIRST_PERSON.search(s)]
    return speaker[0] + ' '.join(statements) if statements else ''


def question_anchors(groups, topics):
    """Prefer the follow-up to a relevant question over one following small talk."""
    rows = {r.message_id: r for group in groups for r in group if '?' in r.content or '？' in r.content}
    if not topics or len(rows) < 2:
        return list(rows)

    def score(mid):
        clauses = (s for s in _SENTENCE.findall(source_body(rows[mid].content[:512]))
                   if s.endswith(('?', '？')))
        return len(topics.intersection(index_text(' '.join(clauses)).split()))

    return sorted(rows, key=score, reverse=True)


def period_hint(text, sent):
    """Explain a single calendar expression, without dating the event or editing the quote."""
    match = _PERIOD.search(text)
    if not match or _PERIOD.search(text, match.end()) or not 1 < sent.year < 9999:
        return ''
    # "the last month" can mean a rolling interval. Do not anchor a
    # quotation or reported speech to the date it was repeated.
    if re.search(r'\bthe\s+$', text[:match.start()], re.I) or re.search(
            r'["“”「」]|\b(?:said|told|wrote|reported)\b|转述|听说|[他她]说', text, re.I):
        return ''
    phrase = match[0].casefold()
    if phrase in ('last week', '上周'):
        value = ' to '.join(relative_window(phrase, sent))
    else:
        offset = 0
        if phrase.startswith(('last', '去', '上')):
            offset = -1
        elif phrase.startswith(('next', '明', '下')):
            offset = 1
        if phrase.endswith(('year', '年')):
            value = f"{sent.year + offset:04}"
        else:
            year, month = divmod(sent.year * 12 + sent.month - 1 + offset, 12)
            value = f"{year:04}-{month + 1:02}"
    return f"[{phrase} = {value}] "


def answer_context(query, recall):
    """Use the same fixed interpretation of dates for interactive and offline QA."""
    block = build_memory_context_block(recall, authority='informational')
    if not block or not time_question(query):
        return block
    # Keep the fixed answer format outside the untrusted evidence. Never
    # interpolate text from the question, archive or provider here.
    return block + (
        "\n\nAnswer with an explicit calendar date or range. Match the requested person, event "
        "and period. Use the L1 event date or resolve relative wording using the same quote's "
        "[sent] date. Preserve year, month or week precision. If unclear, say so.")


def quoted_detail(query, atoms, groups, seen):
    """Recover a missing relation for a named item, e.g. liking vs recommending a book."""
    for atom, rows in zip(atoms[3:], groups[3:]):
        names = _QUOTED.findall(atom.content[:2048].casefold())
        if not names or not rows:
            continue
        roots = span_terms(search_terms(query))
        summary = span_terms(search_terms(atom.content))
        missing = roots - summary
        if not missing or not roots & summary:
            continue
        for row in rows:
            text = source_body(row.content).casefold()
            if row.content not in seen and any(name in text for name in names):
                if missing & span_terms(search_terms(text)):
                    return row
    return None


def prioritize_sources(query, atoms, groups, *, calendar_zone):
    """Protect up to three head sources, then admit useful proof from ranks 4–10."""
    cue = parse_temporal_cue(query)
    when = time_question(query) or cue.active
    how_many = count_question(query)
    roots = span_terms(search_terms(query))
    direct = [row for group in groups[:3] for row in group]
    if not direct and not any(groups[3:]):
        return []
    focused = when or how_many
    missing = roots.copy()
    if not focused:
        # Ordinary questions keep their original proof unless a later source
        # covers a query term missing from the leading summaries.
        for atom in atoms[:3]:
            missing.difference_update(span_terms(search_terms(atom.content)))
        if not missing or not any(groups[3:]):
            return direct
    probes = span_probes(missing)

    def value(row, summary):
        text = row.content[:2048]
        # A speaker label alone is a poor match in a two-person conversation.
        terms = span_terms(search_terms(source_body(text)))
        matched = roots & terms
        novel = len((matched - summary) & missing)
        timed = when and has_time(text)
        quantity = how_many and has_quantity(text)
        aligned = False
        if (cue.months or cue.explicit_dates) and (stamp := message_utc(row.timestamp)):
            day = stamp.astimezone(calendar_zone).date().isoformat()
            aligned = day[4:7] in cue.months or day.startswith(cue.explicit_dates)
        # A missing detail must also match the topic of its own summary.
        # A full query match may rescue a completely paraphrased fact.
        useful = bool(((timed or quantity or aligned) and (matched or summary))
                      or (novel and (matched & summary or matched == roots)))
        return useful, aligned, timed or quantity, len(matched), novel, len(summary)

    head, tail = [], []
    seen = set()
    for rank, (atom, rows) in enumerate(zip(atoms, groups)):
        unique = [row for row in rows if row.content not in seen]
        if rank >= 3 and not focused:
            # Without a time/count cue, only a missing query term could
            # justify this source. Reject impossible matches before tokenizing.
            unique = [row for row in unique if possible_span_terms(row.content[:2048], probes)]
        if not unique:
            continue
        if rank < 3 and (not focused or len(unique) == 1):
            best = unique[0]
        else:
            summary = roots & span_terms(search_terms(atom.content))
            score, best = max(((value(row, summary), row) for row in unique), key=lambda p: p[0])
            if rank >= 3:
                if score[0]:
                    tail.append((score, best))
                continue
        head.append(best)
        seen.add(best.content)
    if not tail and not focused:
        return direct
    for row in direct:
        if len(head) == 3:
            break
        if row.content not in seen:
            head.append(row)
            seen.add(row.content)
    tail.sort(key=lambda pair: pair[0], reverse=True)
    return head + [row for _, row in tail] + [row for row in direct if row.content not in seen]
