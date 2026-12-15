"""Reusable, derived L2 text and optional cosine indexes."""
from __future__ import annotations

from collections import OrderedDict
from operator import mul
import logging
import sqlite3
import threading

from kylinmemory.pipeline.l1_embeddings import _normalize_embedding

logger = logging.getLogger(__name__)


class SceneSearchIndex:
    def __init__(self, embedding=None, *, max_vector_cache=512):
        self.embedding = embedding
        self._lock = threading.RLock()
        self._texts = None
        self._closed = False
        self._max_vector_cache = max(1, int(max_vector_cache))
        self._vectors = OrderedDict()
        self._model_id = None
        self._db = sqlite3.connect(':memory:', check_same_thread=False)
        self._db.execute("CREATE VIRTUAL TABLE scenes USING fts5(name UNINDEXED, text, tokenize='trigram')")

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._vectors.clear()
                self._db.close()

    def lexical(self, texts, allowed, match):
        with self._lock:
            if self._closed:
                return []
            if self._texts != texts:
                with self._db:
                    self._db.execute('DELETE FROM scenes')
                    self._db.executemany('INSERT INTO scenes VALUES (?,?)', texts.items())
                self._texts = dict(texts)
            if not match:
                return []
            return [name for name, in self._db.execute(
                'SELECT name FROM scenes WHERE scenes MATCH ? ORDER BY rank, name', (match,)
            ) if name in allowed]

    def vector(self, query, texts, limit):
        """Cache document vectors by text; never rank or embed denied texts."""
        embedding = self.embedding
        if self._closed or embedding is None or not texts or limit <= 0:
            return []
        try:
            q = _normalize_embedding(embedding.embed_query(query))
            model_id = embedding.model_id
            cached = {}
            missing = []
            with self._lock:
                if self._closed:
                    return []
                if self._model_id != model_id:
                    self._vectors.clear()
                    self._model_id = model_id
                for text in dict.fromkeys(texts.values()):
                    if text in self._vectors:
                        cached[text] = self._vectors[text]
                        self._vectors.move_to_end(text)
                    else:
                        missing.append(text)

            # Remote calls must not block lexical searches. Keep a query-local
            # snapshot even when the eligible set exceeds the LRU capacity.
            if missing:
                values = embedding.embed_documents(missing)
                if len(values) != len(missing):
                    raise ValueError('incomplete scene embeddings')
                fresh = {text: _normalize_embedding(value, len(q))
                         for text, value in zip(missing, values)}
                cached.update(fresh)
                with self._lock:
                    if self._closed or model_id != self._model_id or embedding.model_id != model_id:
                        return []
                    for text, vector in fresh.items():
                        self._vectors[text] = vector
                        self._vectors.move_to_end(text)
                        if len(self._vectors) > self._max_vector_cache:
                            self._vectors.popitem(last=False)

            ranked = []
            for name, text in texts.items():
                vector = cached[text]
                if len(vector) == len(q):
                    distance = 1.0 - sum(map(mul, q, vector))
                    if distance <= 0.5:
                        ranked.append((distance, name))
            ranked.sort()
            return [name for _, name in ranked[:limit]]
        except Exception as exc:
            logger.debug('L2 vector search unavailable (%s)', type(exc).__name__)
            return []
