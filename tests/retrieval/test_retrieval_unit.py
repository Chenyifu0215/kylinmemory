import pytest

from kylinmemory.retrieval.router import QueryRouter
from kylinmemory.retrieval.vector import EmbeddingError, _normalize_embedding


@pytest.mark.parametrize(('query', 'expected'), [
    ('谢谢！', 'skip'), ('复盘上次发版', 'scene'), ('星桥发版日期', 'fact'),
])
def test_query_routing(query, expected):
    assert QueryRouter.route(query) == expected


@pytest.mark.parametrize('vector', [[0, 0], [1], [1, float('inf')], [float('nan'), 0]])
def test_invalid_vectors_are_rejected(vector):
    with pytest.raises(EmbeddingError):
        _normalize_embedding(vector, dimensions=2)
