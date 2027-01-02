"""Rerank questions by topic coverage in the body, independent of word order."""
from dataclasses import dataclass
import re

from .single_hop import INTERSECTION_WEIGHT
from .tokenizer import index_text, search_terms, span_terms


_QUESTION = re.compile(
    r"[?？]|\b(?:what|which|why|how|whose|where|who|when)\b|"
    r"多少|哪些|什么|多久|怎么|何时|哪[天个里次年]|几[个岁年月次天]", re.I)


@dataclass
class Question:
    terms: list[str]
    topics: set[str]

    @classmethod
    def parse(cls, query):
        if _QUESTION.search(query[:4096]) and (terms := search_terms(query)):
            return cls(terms, span_terms(terms))

    def rerank(self, ranked):
        if len(ranked) < 2 or len(self.terms) < 2 or not self.topics:
            return
        winner = ranked[0][1]
        confidence = winner.get('pre_span_score', winner['final_score'])
        # Without a known hub, partial matches may just be the name or a few bigrams.
        require_all = self.topics == span_terms(self.terms)
        for atom, info in ranked[:24]:
            ranks = info['channel_ranks']
            if not info['lexical_rank'] and 'intersection' not in ranks:
                continue
            matched = self.topics.intersection(index_text(atom.content[:512]).split())
            coverage = len(matched) / len(self.topics)
            if 'intersection' in ranks:
                info['final_score'] -= INTERSECTION_WEIGHT * (1 - coverage) / (60 + ranks['intersection'])
            if info['lexical_rank'] and matched and (not require_all or coverage == 1):
                info['question_bonus'] = coverage / 61
                info['final_score'] += info['question_bonus']
        ranked.sort(key=lambda item: (-item[1]['final_score'], item[0].id))
        if ranked[0][1] is not winner or 'pre_span_score' not in winner:
            ranked[0][1]['base_confidence'] = confidence
