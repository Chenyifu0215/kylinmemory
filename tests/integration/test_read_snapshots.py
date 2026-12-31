from contextlib import closing
import os
import sqlite3
from unittest.mock import patch

import pytest

from kylinmemory.atom.models import Atom
from kylinmemory.pipeline.manager import MemoryPipelineManager
from kylinmemory.user_profile.models import Evidence, ProfileEntry
from kylinmemory.user_profile.storage import EncryptedFileProfileStore
from tests.integration.test_profile_queue import MixedProfileModel, enqueue, system
from tests.scene.test_propagation import SCOPE, fact


def test_snapshot_is_immutable_and_replaced_by_external_profile_writer(tmp_path):
    with system(tmp_path, MixedProfileModel()) as mem:
        old = enqueue(mem, "篮球")
        mem.commit()
        rt = mem.agent._user_profile_runtime
        store = rt.service.store
        with patch.object(store, "load", wraps=store.load) as load:
            snapshot = rt.group_snapshot(rt.user_id)
            assert snapshot.groups[old.id] == {"interests"}
            assert rt.group_snapshot(rt.user_id) is snapshot
            assert load.call_count == 0
            with pytest.raises(TypeError):
                snapshot.groups["unknown"] = frozenset()
            writer = EncryptedFileProfileStore(store.directory, store.key_provider)
            profile = writer.load(rt.user_id)
            profile.entries["interests.items"].evidence[0].atom_id = "x" * len(old.id)
            writer.save(profile)
            os.utime(snapshot.path, ns=(snapshot.version[3], snapshot.version[3]))
            assert not rt.groups_for_atoms(rt.user_id, [old.id])
            assert rt.groups_for_atoms(rt.user_id, ["x" * len(old.id)]) == {"interests"}
            assert load.call_count == 1
            assert snapshot.groups[old.id] == {"interests"}


def test_profile_load_outside_sqlite_writer_and_stale_snapshot_requeues(tmp_path):
    with system(tmp_path, MixedProfileModel()) as mem:
        old = enqueue(mem, "篮球")
        mem.commit()
        rt = mem.agent._user_profile_runtime
        store = rt.service.store
        atoms = mem.provider._pipeline.atoms
        original = store.load

        def checked_load(user):
            assert not atoms._conn.in_transaction
            return original(user)

        with patch.object(store, "load", side_effect=checked_load):
            store._groups = None
            assert atoms.confirm(old, profile_group="interests")
            assert not mem.provider.prepare_profile_sources()["messages"]
            store._groups = None
            new = Atom.from_mapping(dict(old.as_dict(), id="replacement"))
            atoms.upsert(new, replace_ids=[old.id], profile_group="interests")
            assert not mem.provider.prepare_profile_sources()["messages"]
            stale = rt.group_snapshot(rt.user_id)
            store.delete(rt.user_id)
            with patch.object(rt, "group_snapshot", return_value=stale):
                assert atoms.confirm(new, profile_group="interests")
            assert mem.provider.prepare_profile_sources()["input_refs"] == ["l1:replacement"]


def test_scene_snapshot_reuses_verified_inputs_and_checks_external_changes(tmp_path):
    with closing(MemoryPipelineManager(tmp_path)) as pipe:
        old = pipe.atoms.upsert(fact("alpha"))
        pipe.consolidate(scene_name="project", body="## alpha")
        store = pipe.scene_store()
        path = store.scene_dir / "project.md"
        with patch.object(store, "read_listed", wraps=store.read_listed) as read, \
                patch.object(pipe.atoms, "get_many", wraps=pipe.atoms.get_many) as fetch:
            assert pipe.current_scenes(**SCOPE)
            assert pipe.current_scenes(**SCOPE)
            if store._watch is not None:
                assert (read.call_count, fetch.call_count) == (1, 1)
            assert not pipe.current_scenes(**dict(SCOPE, user_id="other"))
            assert pipe.current_scenes(**SCOPE)
            initial = path.read_bytes()
            path.write_bytes(initial.replace(b"alpha", b"bravo"))
            assert not pipe.current_scenes(**SCOPE)
            path.write_bytes(initial)
            assert pipe.current_scenes(**SCOPE)
            with closing(sqlite3.connect(pipe.atoms.db_path)) as other, other:
                other.execute("UPDATE l1_records SET content='modified' WHERE id=?", (old.id,))
            assert not pipe.current_scenes(**SCOPE)


def test_warm_scene_rechecks_time_and_provenance(tmp_path, monkeypatch):
    with closing(MemoryPipelineManager(tmp_path)) as pipe:
        item = fact("timed")
        item.valid_until = "2099-01-01T00:00:00Z"
        pipe.atoms.upsert(item)
        pipe.consolidate(scene_name="clock", body="## clock")
        assert pipe.current_scenes(**SCOPE)
        with monkeypatch.context() as clock:
            clock.setattr("kylinmemory.scene.sources.utc_iso", lambda: item.valid_until)
            assert not pipe.current_scenes(**SCOPE)
        assert pipe.current_scenes(**SCOPE)
        next(pipe._provenance.root.rglob("*.json")).unlink()
        assert not pipe.current_scenes(**SCOPE)


@pytest.mark.parametrize("mode", ["offline", "save_failed", "natural", "replaced"])
def test_boundary_withdrawal_survives_restart(tmp_path, mode, monkeypatch):
    path = "boundaries.content_policies"
    with system(tmp_path, MixedProfileModel()) as mem:
        rt = mem.agent._user_profile_runtime
        atoms = mem.provider._pipeline.atoms
        old = enqueue(mem, "不要透露住址", group="")
        profile = rt.service.get_or_create(rt.user_id)
        profile.entries[path] = ProfileEntry(value=[old.content], lifecycle="boundary",
            evidence=[Evidence(atom_id=old.id, quote=old.content)], confidence=1, source="explicit")
        rt.service.store.save(profile)
        if mode == "save_failed":
            def fail_save(_):
                raise OSError("offline")
            monkeypatch.setattr(rt.service.store, "save", fail_save)
        else:
            atoms.profile_owner = None
        if mode == "replaced":
            new = Atom.from_mapping(dict(old.as_dict(), id="replacement"))
            old = atoms.upsert(new, replace_ids=[old.id])
        if mode == "natural":
            with atoms._conn:
                atoms._conn.execute("UPDATE l1_records SET valid_until='2000-01-01T00:00:00Z' WHERE id=?", (old.id,))
        else:
            assert atoms.expire(old.id)
        rt.atoms = None
    with system(tmp_path, MixedProfileModel()) as mem:
        rt = mem.agent._user_profile_runtime
        assert (path in rt.service.store.load(rt.user_id).entries) == (mode == "natural")
