import pytest

from kylinmemory.retrieval.router import QueryRouter


@pytest.mark.parametrize(('query', 'expected'), [
    ('谢谢！', 'skip'), ('复盘上次发版', 'scene'), ('星桥发版日期', 'fact'),
])
def test_query_routing(query, expected):
    assert QueryRouter.route(query) == expected


def test_mixed_identifiers():
    from kylinmemory.retrieval.tokenizer import query_terms
    assert {"火锅", "kylin", "memory", "kylinmemory", "err42"} <= set(query_terms("火锅 KylinMemory ERR_42"))
