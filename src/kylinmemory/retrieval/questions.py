"""Shared question features for ranking, query rewriting and direct L0 evidence."""
from dataclasses import dataclass
import re

from .qa_evidence import attributed_text, count_question, has_quantity, has_time, source_body, time_question
from .single_hop import INTERSECTION_WEIGHT
from .tokenizer import index_text, possible_span_terms, search_terms, span_probes, span_terms


_QUESTION = re.compile(
    r"[?？]|\b(?:what|which|why|how|whose|where|who|when)\b|"
    r"多少|哪些|什么|多久|怎么|何时|哪[天个里次年]|几[个岁年月次天]", re.I)
_SUBJECT = re.compile(
    r"\b(?i:did|do|does|is|are|has|have|had|would|was|were|can)\s+([A-Z][\w-]*)\b"
    r"|\b([A-Z][a-z]+)['’]s\b"
    r"|^(?:请问)?([\u3400-\u9fff]{2,6}?)(?=什么时候|何时|哪天|在哪|多久|有几|的)")
_FRAME = frozenset("while during another kind type say".split())
_ACTION = re.compile(r"\b(?:did|does|do|would|can)\s+([\w-]+)\s+(?:likely |usually )?(\w+)", re.I)
_WHY = re.compile(r"\bwhy\b|为什么|原因|为何", re.I)
_CAUSE = re.compile(r"\b(?:because|due to|reason|led to)\b|因为|由于|导致|原因", re.I)


@dataclass
class Question:
    terms: list[str]
    name: str
    topics: set[str]
    action: set[str]
    when: bool
    count: bool
    why: bool

    @classmethod
    def parse(cls, query):
        query = query[:4096]
        if not _QUESTION.search(query):
            return None
        terms = search_terms(query)
        name = ''
        if match := _SUBJECT.search(query):
            candidate = match[match.lastindex].casefold()
            parts = set(search_terms(candidate)) if not candidate.isascii() else set()
            if candidate in terms or (parts and parts.issubset(terms)):
                name = candidate
                # Joint subjects have no privileged speaker. Keep the intersection order.
                if re.match(r"\s+and\s+[A-Z]", query[match.end():]):
                    return None
        topics = span_terms(terms) - span_terms(search_terms(name)) - _FRAME
        if not topics:
            return None
        action = _ACTION.search(query)
        verb = span_terms([action[2].casefold()]) & topics if action and action[1].casefold() == name else set()
        return cls(terms, name, topics, verb, time_question(query), count_question(query), bool(_WHY.search(query)))

    def independent_source(self, hits, load):
        """Do not even probe L0 if the leading facts supply the requested details."""
        missing = self.topics.copy()
        when, count = self.when, self.count
        for atom, _ in hits[:2]:
            text = atom.content[:512]
            matched = self.topics.intersection(index_text(text).split())
            if matched:
                missing -= matched
                when = when and not (atom.event_start or has_time(text))
                count = count and not has_quantity(text)
        if not (missing or when or count):
            return None
        covered = {mid for atom, _ in hits for mid in atom.source_message_ids}
        best, result = (), None
        for row in load():
            if row.role != 'user' or row.message_id in covered:
                continue
            text = source_body(row.content)
            matched = self.topics.intersection(index_text(text).split())
            if not matched:
                continue
            detail = (when and has_time(text)) or (count and has_quantity(text))
            novel = len(matched & missing)
            if not detail and (not novel or (len(matched) < 2 and matched != self.topics)):
                continue
            score = len(matched), novel, detail
            if score > best:
                best, result = score, row
        return result

    def rerank(self, ranked, cue):
        """Reward topical body matches, never a speaker, date or keyword alone."""
        if len(ranked) < 2 or len(self.terms) < 2:
            return
        winner = ranked[0][1]
        confidence = winner.get('pre_span_score', winner['final_score'])
        # The local stemmer strips -ing/-ed, e.g. "realizing" -> "realiz".
        shortened = {t[:-1]: t for t in self.topics if len(t) > 4 and t.endswith('e')}
        probes = span_probes(self.topics)
        probes.extend((shortened[t], prefix) for t, prefix in span_probes(shortened))
        for atom, info in ranked[:24]:
            if not info['lexical_rank']:
                continue
            text = atom.content[:512]
            if self.name:
                text = attributed_text(text, self.name)
                if not text:
                    continue
            dated = self.when and atom.event_start and (not cue.active or info['temporal_bonus'] > 0)
            detail = (dated or (self.count and has_quantity(text))
                      or (self.why and _CAUSE.search(text)))
            # Without independent support, a few matching bigrams should not
            # override a precise entity or alias in the original FTS ranking.
            require_all = not (self.name or detail)
            possible = possible_span_terms(text, probes)
            if require_all and possible != self.topics:
                continue
            words = index_text(text).split() if possible else []
            present = set(words)
            matched = present & self.topics
            matched.update(shortened[t] for t in shortened if t in present)
            if require_all and matched != self.topics:
                continue
            coverage = len(matched) / len(self.topics)
            ranks = info['channel_ranks']
            # Two intersecting entities can be just a speaker and a generic
            # object. Scale that vote by independent evidence in the body.
            if 'topic' in ranks and 'intersection' in ranks:
                info['final_score'] -= INTERSECTION_WEIGHT * (1 - coverage) / (60 + ranks['intersection'])
            if not matched:
                continue
            body = text.casefold()
            primary = self.name and body.startswith(self.name) and (not self.name.isascii() or words[0] == self.name)
            alignment = 1. if primary or not self.name else (.5 if self.name in body else .25)
            weight = .6 * coverage + .6 * (coverage == 1) + .4 * bool(detail)
            # "Did Ana sign ..." and "Ana signed ..." share an action near the subject.
            if (primary and self.action.intersection(words[1:4])
                    and not body.startswith((self.name + "'s", self.name + "’s"))):
                weight += .25
            info['question_bonus'] = alignment * weight / 61
            info['final_score'] += info['question_bonus']
        ranked.sort(key=lambda item: (-item[1]['final_score'], item[0].id))
        if ranked[0][1] is not winner or 'pre_span_score' not in winner:
            # Changing rank must not recalibrate the threshold for a paid rewrite.
            ranked[0][1]['base_confidence'] = confidence
