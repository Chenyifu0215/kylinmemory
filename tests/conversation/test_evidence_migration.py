from pathlib import Path

from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore


def test_new_records_do_not_scan_audit(tmp_path, monkeypatch):
    store = AtomStore(tmp_path)
    glob = Path.glob

    def guard(path, pattern):
        assert pattern != "*.jsonl"
        return glob(path, pattern)

    monkeypatch.setattr(Path, "glob", guard)
    try:
        atoms = [Atom.from_mapping({"type": "episodic", "priority": 80,
                                    "content": f"Migration example {i}", "source_message_ids": [i]})
                 for i in range(1000)]
        store.upsert_many(atoms)
        for atom in atoms[:100]:
            store.upsert(atom)
            assert store.get(atom.id).source_message_ids == atom.source_message_ids
            assert store.search(atom.content)
    finally:
        store.close()
