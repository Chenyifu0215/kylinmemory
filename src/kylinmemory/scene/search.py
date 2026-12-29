"""In-memory L2 index using the same segmentation as L0 and L1."""
import sqlite3
import threading

from kylinmemory.retrieval.tokenizer import index_text


class SceneSearchIndex:
    def __init__(self):
        self._lock = threading.RLock()
        self._texts = {}
        self._rows = {}
        self._closed = False
        self._db = sqlite3.connect(':memory:', check_same_thread=False)
        self._db.execute("CREATE VIRTUAL TABLE scenes USING fts5(name UNINDEXED, text)")

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._db.close()

    def lexical(self, texts, allowed, match):
        with self._lock:
            if self._closed:
                return []
            if texts != self._texts:
                rows = self._rows.copy()
                with self._db:
                    for name, old in self._texts.items():
                        if texts.get(name) != old:
                            self._db.execute('DELETE FROM scenes WHERE rowid=?', (rows.pop(name),))
                    for name, text in texts.items():
                        if name not in rows:
                            rows[name] = self._db.execute(
                                'INSERT INTO scenes VALUES (?,?)', (name, index_text(text))
                            ).lastrowid
                self._texts, self._rows = dict(texts), rows
            if not match:
                return []
            return [name for name, in self._db.execute(
                'SELECT name FROM scenes WHERE scenes MATCH ? ORDER BY rank, name', (match,)
            ) if allowed is None or name in allowed]
