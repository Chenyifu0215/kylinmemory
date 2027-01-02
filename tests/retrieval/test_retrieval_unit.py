import pytest

from kylinmemory.retrieval.router import QueryRouter


@pytest.mark.parametrize(('query', 'expected'), [
    ('谢谢！', True), ('复盘上次发版', False), ('星桥发版日期', False),
])
def test_query_routing(query, expected):
    assert QueryRouter.should_skip(query) == expected


def test_mixed_identifiers():
    from kylinmemory.retrieval.tokenizer import query_terms
    assert {"火锅", "kylin", "memory", "kylinmemory", "err42"} <= set(query_terms("火锅 KylinMemory ERR_42"))


def test_dedup_defers_features_until_comparable_and_reuses_them(monkeypatch):
    from unittest.mock import Mock
    from kylinmemory.atom.models import Atom
    from kylinmemory.retrieval import packer

    grams = Mock(wraps=packer.bigrams)
    monkeypatch.setattr(packer, "bigrams", grams)
    items = [
        Atom("a", "use port 42", "fact", 75),
        Atom("b", "use port 42", "fact", 75, taskId="other"),
        Atom("c", "use port 43", "fact", 75),
        Atom("d", "do NOT use port 42", "fact", 75),
        Atom("e", "use port 42", "fact", 75),
        Atom("f", "USE PORT 42!", "fact", 75),
    ]
    hits = packer.deduplicate_atoms((a, i) for i, a in enumerate(items))
    assert [next(hits)[1] for _ in range(4)] == [0, 1, 2, 3]
    grams.assert_not_called()
    assert list(hits) == []
    assert grams.call_count == 3
