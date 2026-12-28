"""In-memory L2 index using the same segmentation as L0 and L1."""
import sqlite3
import threading

from kylinmemory.retrieval.tokenizer import index_text


class SceneSearchIndex:
    def __init__(self):
        self._lock = threading.RLock()
        self._texts = None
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
            if self._texts != texts:
                with self._db:
                    self._db.execute('DELETE FROM scenes')
                    self._db.executemany('INSERT INTO scenes VALUES (?,?)', ((name, index_text(text)) for name, text in texts.items()))
                self._texts = dict(texts)
            if not match:
                return []
            return [name for name, in self._db.execute(
                'SELECT name FROM scenes WHERE scenes MATCH ? ORDER BY rank, name', (match,)
            ) if name in allowed]
