"""Conservative local continuity decisions. Never combine two existing events."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import timezone

from kylinmemory.atom.models import keyword_key
from kylinmemory.retrieval.tokenizer import search_terms, span_terms
from .timing import compatible_periods, event_period, instant


@dataclass(frozen=True)
class Policy:
    days: int = 7
    threshold: float = .65
    margin: float = .15
    weights: tuple = (.35, .25, .30, .10)


def _terms(text):
    return frozenset(span_terms(search_terms(text)))


@dataclass(frozen=True)
class Evidence:
    time: float
    title: str
    numbers: tuple
    fields: tuple
    sources: frozenset
    period: tuple[str, str] | None = None

    @classmethod
    def of(cls, atom, timestamp=None, zone=timezone.utc):
        if timestamp is None:
            timestamp = (instant(atom.event_start, zone) if len(atom.event_start or '') >= 10
                         else instant(atom.createdAt))
        title = keyword_key(atom.scene_name)
        if title in {'general', 'default', '其他', '日常', '通用', '未分类'}:
            title = ''
        entities = frozenset(map(keyword_key, atom.entities))
        # The same pet or project mentioned in the content is not a second signal.
        body = _terms(atom.content) - _terms(' '.join(entities))
        return cls(timestamp, title, tuple(re.findall(r"\d+", title)), (_terms(title), entities,
                   frozenset(map(keyword_key, atom.keywords)), body), frozenset(atom.source_message_ids),
                   event_period(atom.event_start, atom.event_end, zone))


def similarity(a, b, policy):
    # Shared project names and boilerplate can otherwise fuse distinct tickets.
    if a.numbers != b.numbers or not compatible_periods(a.period, b.period):
        return 0.
    exact = a.title and a.title == b.title
    if a.fields[1] and b.fields[1] and a.fields[1].isdisjoint(b.fields[1]):
        return 0.0
    if exact and a.sources & b.sources:
        return 1.0
    # A single shared word such as "update" is weak even if two unrelated
    # projects use the same team and release template.
    if not exact and len(a.fields[0] & b.fields[0]) < 2:
        return 0.
    scores = [2 * len(x & y) / (len(x) + len(y)) if x and y else 0.
              for x, y in zip(a.fields, b.fields)]
    if exact:
        scores[0] = 1.
    # Require agreement on the activity, not just the subject.
    if not exact and (scores[0] < .3 or not scores[2] and scores[3] < .25):
        return 0.
    if not any(scores[1:]):
        return 0.
    return sum(w * score for w, score in zip(policy.weights, scores))


def choose_event(new, candidates, policy):
    """Compare individual witnesses, taking at most one vote per archive."""
    best = second = 0.
    winner = None
    for event_id, witnesses in candidates.items():
        score = max((similarity(new, old, policy) for old in witnesses
                     if abs(new.time - old.time) <= policy.days * 86400), default=0.)
        if score > best:
            best, second, winner = score, best, event_id
        else:
            second = max(second, score)
    return winner if round(best, 12) >= policy.threshold and round(best - second, 12) >= policy.margin else None


class CandidateIndex:
    """Sparse local lookup for a single consolidation pass."""

    def __init__(self, policy):
        self.policy = policy
        self.postings = {}
        self.all = {}
        # Without a shared entity, keyword or source, only title and text
        # can score. Do not prune if such a score could even affect the margin.
        self.prune = policy.weights[0] + policy.weights[3] < policy.threshold - policy.margin

    @staticmethod
    def _keys(atom):
        entities, keywords = atom.fields[1:3]
        for mid in atom.sources:
            yield 'source', atom.title, mid
        for entity in entities:
            yield 'entity', entity
        for keyword in keywords:
            yield 'keyword', keyword, bool(entities)

    def add(self, eid, atom):
        if not self.prune:
            self.all.setdefault(eid, []).append(atom)
            return
        bucket = atom.time // (86400 * self.policy.days)
        keys = set(self._keys(atom))
        keys.update(('title', word) for word in atom.fields[0])
        for key in keys:
            self.postings.setdefault((bucket, atom.numbers, key), []).append((eid, atom))

    def choose(self, atom):
        if not self.prune:
            return choose_event(atom, self.all, self.policy)
        if not atom.title:
            return None
        keys = set(self._keys(atom))
        # Disjoint nonempty entity sets cannot match. For a missing entity
        # set also allow keyword-only evidence from the other side.
        for word in atom.fields[2]:
            keys.add(('keyword', word, False))
            if atom.fields[1]:
                keys.discard(('keyword', word, True))
            else:
                keys.add(('keyword', word, True))
        candidates = {}
        bucket = atom.time // (86400 * self.policy.days)
        for nearby in (bucket - 1, bucket, bucket + 1):
            def posting(key):
                return self.postings.get((nearby, atom.numbers, key), ())
            lists = [posting(key) for key in keys]
            if atom.fields[0]:
                titles = [posting(('title', word)) for word in atom.fields[0]]
                # Two shared terms guarantee a hit even if the most common
                # term is omitted. Identical single-term titles need that term.
                if len(titles) > 1:
                    titles.pop(max(range(len(titles)), key=lambda i: len(titles[i])))
                if sum(map(len, titles)) < sum(map(len, lists)):
                    lists = titles
            for rows in lists:
                for eid, old in rows:
                    candidates.setdefault(eid, set()).add(old)
        return choose_event(atom, candidates, self.policy)
