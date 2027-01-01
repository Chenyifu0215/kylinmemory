"""Measure real query rewrites without substituting fixture answers."""
from collections import Counter
from time import perf_counter

from kylinmemory.llm.client import call_llm
from kylinmemory.retrieval.assist import expand_query_with_llm


class LiveAssist:
    def __init__(self, threshold=.0175):
        self.config = dict(enabled=True, learn_keywords=False, preference_fallback=True,
                           confidence_threshold=threshold, timeout_seconds=15)
        self.calls = self.responses = self.expansions = self.tokens = self.metered = 0
        self.seconds = 0.
        self.errors = Counter()
        self.models = set()

    def _request(self, **kwargs):
        start = perf_counter()
        self.calls += 1
        try:
            result = call_llm(**kwargs)
        except Exception as exc:
            self.errors[type(exc).__name__] += 1
            raise
        finally:
            self.seconds += perf_counter() - start
        self.responses += 1
        model = result.get('model') if isinstance(result, dict) else getattr(result, 'model', None)
        if model:
            self.models.add(model)
        usage = result.get('usage') if isinstance(result, dict) else getattr(result, 'usage', None)
        total = usage.get('total_tokens') if isinstance(usage, dict) else getattr(usage, 'total_tokens', None)
        if total is not None:
            self.tokens += total
            self.metered += 1
        return result

    def __call__(self, query, **hints):
        # The client removes the callback before forwarding to _request.
        terms = expand_query_with_llm(query, **hints, config=self.config,
                                      main_runtime={'call_llm': self._request})
        self.expansions += bool(terms)
        return terms

    def report(self, n):
        return dict(calls=self.calls, call_rate=self.calls / n if n else 0,
                    responses=self.responses, usable_rewrites=self.expansions,
                    errors=dict(self.errors), models=sorted(self.models),
                    tokens=self.tokens if self.metered == self.calls else None,
                    seconds=round(self.seconds, 3), config=self.config)
