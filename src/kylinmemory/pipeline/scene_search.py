"""Reusable, derived L2 text and optional cosine indexes."""
from __future__ import annotations

from contextlib import closing
import logging
import sqlite3
import threading

from kylinmemory.pipeline.l1_embeddings import load_sqlite_vec_extension

logger = logging.getLogger(__name__)


class SceneSearchIndex:
    def __init__(self, embedding=None):
        self.embedding = embedding
        self._lock = threading.RLock()
        self._texts = None
        self._vectors = {}
        self._model_id = None
        self._db = sqlite3.connect(':memory:', check_same_thread=False)
        self._db.execute("CREATE VIRTUAL TABLE scenes USING fts5(name UNINDEXED, text, tokenize='trigram')")

    def close(self):
        with self._lock:
            self._db.close()

    def lexical(self, texts, allowed, match):
        with self._lock:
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
        if self.embedding is None or not texts:
            return []
        from kylinmemory.pipeline.l1_embeddings import _normalize_embedding
        try:
            with closing(sqlite3.connect(':memory:')) as db:
                vec = load_sqlite_vec_extension(db)
                embedding = self.embedding
                q = _normalize_embedding(embedding.embed_query(query))
                model_id = embedding.model_id
                with self._lock:
                    cached = dict(self._vectors) if model_id == self._model_id else {}
                missing = list(dict.fromkeys(t for t in texts.values() if t not in cached))
                if missing:
                    values = embedding.embed_documents(missing)
                    if len(values) != len(missing):
                        raise ValueError('incomplete scene embeddings')
                    cached.update((text, _normalize_embedding(value, len(q)))
                                  for text, value in zip(missing, values))
                with self._lock:
                    self._model_id = model_id
                    self._vectors = {text: cached[text] for text in set(texts.values())}
                names = sorted(texts)
                db.execute(f'CREATE VIRTUAL TABLE scene_vec USING vec0(embedding float[{len(q)}] distance_metric=cosine)')
                db.executemany('INSERT INTO scene_vec(rowid,embedding) VALUES (?,?)',
                               ((i, vec.serialize(cached[texts[name]])) for i, name in enumerate(names)))
                return [names[rowid] for rowid, distance in db.execute(
                    'SELECT rowid,distance FROM scene_vec WHERE embedding MATCH ? AND k = ? ORDER BY distance',
                    (vec.serialize(q), limit),
                ) if distance <= 0.5]
        except Exception as exc:
            logger.debug('L2 vector search unavailable (%s)', type(exc).__name__)
            return []
