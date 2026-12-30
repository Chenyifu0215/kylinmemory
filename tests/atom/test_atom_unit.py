import pytest

from kylinmemory.atom.models import Atom


def test_validity_interval_includes_start_and_excludes_end():
    atom = Atom('a', 'release', 'fact', 70, valid_from='2026-05-01T00:00:00Z',
                valid_until='2026-05-02T00:00:00Z')
    assert not atom.active_at('2026-04-30T23:59:59Z')
    assert atom.active_at('2026-05-01T08:00:00+08:00')
    assert not atom.active_at('2026-05-02T00:00:00Z')


def test_method_keeps_evidence_and_unknown_types_are_rejected():
    record = dict(type='method', content='Run checks before release.', priority=80,
                  source_message_ids=[3, 7])
    with pytest.raises(ValueError, match='unsupported atom type'):
        Atom.from_mapping({**record, 'type': 'unknown'})
    assert Atom.from_mapping(record).as_dict()['source_message_ids'] == [3, 7]


@pytest.mark.parametrize("kind,field", [
    ("artifact", "artifact_type"),
    ("fact", "work_object"), ("fact", "status"), ("method", "scope"), ("method", "method_type"),
])
def test_rejects_redundant_metadata(kind, field):
    with pytest.raises(ValueError, match="unknown atom metadata"):
        Atom.from_mapping(dict(type=kind, content="上线前执行检查", priority=80, metadata={field: "x"}))


def test_optional_metadata_roundtrip(tmp_path):
    from contextlib import closing
    import json

    from kylinmemory.atom.storage import AtomStore

    details = {
        "task": {"status": "doing", "deadline": "2027-01-01T00:00:00Z"},
        "artifact": {"artifact_ref": "docs/usage.md"},
    }
    atoms = [Atom.from_mapping(dict(id=kind, type=kind, priority=80, content="项目记录",
                                    metadata=details.get(kind, {})))
             for kind in ("fact", "persona", "instruction", "task", "method", "artifact")]
    with closing(AtomStore(tmp_path)) as store:
        store.upsert_many(atoms)

    with closing(AtomStore(tmp_path)) as store:
        raw = dict(store._conn.execute("SELECT id,metadata_json FROM l1_records"))
        for atom in atoms:
            assert store.get(atom.id).metadata == atom.metadata
            if atom.metadata:
                assert json.loads(raw[atom.id]) == atom.metadata
            else:
                assert raw[atom.id] is None
                assert "metadata" not in store.get(atom.id).as_dict()
        store.atomic_update("task", {"metadata": {}})
        assert "metadata" not in store.get("task").as_dict()
        assert store._conn.execute("SELECT metadata_json FROM l1_records WHERE id='task'").fetchone()[0] is None


def test_task_update_preserves_assignee_and_deadline_without_owner(tmp_path):
    from contextlib import closing
    from kylinmemory.atom.storage import AtomStore

    task = dict(type="task", content="后端组负责接口验收", entities=["后端组"], priority=80)
    with pytest.raises(ValueError, match="unknown atom metadata"):
        Atom.from_mapping({**task, "metadata": {"owner": "后端组"}})
    with closing(AtomStore(tmp_path)) as store:
        deadline = "2027-01-02T08:00:00Z"
        item = store.upsert(Atom.from_mapping({
            **task, "metadata": {"deadline": deadline, "status": "todo"},
        }))
        store.atomic_update(item.id, {"metadata": {**item.metadata, "status": "doing"}})
        current = store.get(item.id)
        assert current.content == task["content"]
        assert current.entities == ["后端组"]
        assert current.metadata == {"deadline": deadline, "status": "doing"}
