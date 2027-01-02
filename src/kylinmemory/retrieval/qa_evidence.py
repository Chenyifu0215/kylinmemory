"""Choose direct user evidence after ranking, without changing L1 scores."""
import re

from kylinmemory.common.timestamps import message_utc
from .temporal import parse_temporal_cue
from .tokenizer import possible_span_terms, search_terms, span_probes, span_terms


_TIME_QUESTION = re.compile(
    r"\b(?:when|what (?:day|date|month|year|time))\b|何时|什么时候|哪[天年日月]|几[点月号]", re.I)
_COUNT_QUESTION = re.compile(r"\bhow (?:many|much|often|frequently|long)\b|多少|多[久远]|几[次个天年]|频率", re.I)
_TIME = re.compile(
    r"\b(?:yesterday|today|tomorrow|ago|last (?:night|week\w*|month|year|\w+day)|this (?:week|month|year))\b"
    r"|[前昨今明][天晚]|[上本这下](?:个?月|周|星期)|[去今明]年|[天周月年]前|\d{4}[-年/]", re.I)
_COUNT = re.compile(
    r"\d|[一二两三四五六七八九十百]+[次个天年月]|每[日天周月年]|"
    r"\b(?:once|twice|every|daily|weekly|monthly|annually)\b", re.I)


def prioritize_sources(query, atoms, groups, *, calendar_zone):
    """Protect up to three head sources, then admit useful proof from ranks 4–10."""
    cue = parse_temporal_cue(query)
    when = bool(_TIME_QUESTION.search(query) or cue.active)
    how_many = bool(_COUNT_QUESTION.search(query))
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
        terms = span_terms(search_terms(re.sub(r"^[\w.-]{1,40}[:：]\s*", "", text)))
        matched = roots & terms
        novel = len((matched - summary) & missing)
        timed = when and bool(_TIME.search(text) or parse_temporal_cue(text).active)
        quantity = how_many and bool(_COUNT.search(text))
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
