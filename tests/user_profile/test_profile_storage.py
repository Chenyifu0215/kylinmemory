import json
from datetime import datetime, timedelta, timezone

import pytest
from cryptography.fernet import Fernet

from kylinmemory.user_profile.codec import decode_profile, encode_profile
from kylinmemory.user_profile.models import ProfileUpdate, UserProfile
from kylinmemory.user_profile.onboarding import submit_answer
from kylinmemory.user_profile.policy import apply_updates, effective_profile
from kylinmemory.user_profile.storage import EncryptedFileProfileStore, FileKeyProvider

START = datetime(2026, 1, 1, tzinfo=timezone.utc)
PETS = "life.relations.pets"


def test_legacy_file_compacts_on_save_and_remains_updatable(tmp_path):
    provider = FileKeyProvider(tmp_path / "key")
    cipher = Fernet(provider.create())
    store = EncryptedFileProfileStore(tmp_path, provider)
    profile = UserProfile(user_id="demo")
    original = ProfileUpdate(path=PETS, value=["年糕：橘猫"], explicit=True, evidence_quote="年糕是橘猫")
    apply_updates(profile, [original], START)
    path = store._profile_path("demo")
    old_document = profile.model_dump(mode="json")
    old_document["entries"][PETS]["created_at"] = START.isoformat()
    legacy = cipher.encrypt(json.dumps(old_document, ensure_ascii=False, separators=(",", ":")).encode())
    path.write_bytes(legacy)
    loaded = store.load("demo")
    assert loaded == profile
    assert path.read_bytes() == legacy
    store.save(loaded)
    assert path.stat().st_size < len(legacy)
    entry = json.loads(cipher.decrypt(path.read_bytes()))["entries"][PETS]
    assert set(entry) == {"source", "value", "updated_at", "evidence"}
    assert entry["evidence"] == [{"quote": "年糕是橘猫"}]
    loaded = store.load("demo")
    assert loaded == profile

    guess = ProfileUpdate(path=PETS, value=["年糕：狸花猫"], confidence=0.99, evidence_quote="年糕是狸花猫")
    assert apply_updates(loaded, [guess]).conflicts == [PETS]
    correction = guess.model_copy(update={"explicit": True})
    assert apply_updates(loaded, [correction], START + timedelta(days=1)).applied == [PETS]
    store.save(loaded)
    restored = store.load("demo")
    assert restored == loaded
    assert "created_at" not in json.loads(cipher.decrypt(path.read_bytes()))["entries"][PETS]
    assert restored.entries[PETS].value == correction.value
    assert [item.observed_at for item in restored.entries[PETS].evidence] == [START, START + timedelta(days=1)]
    delete = ProfileUpdate(path=PETS, action="delete", explicit=True)
    assert apply_updates(restored, [delete]).deleted == [PETS]
    store.save(restored)
    assert PETS not in store.load("demo").entries


def test_inference_priority_and_decay_survive_round_trip():
    profile = UserProfile(user_id="demo")
    submit_answer(profile, "小王")
    path = "interests.long_term.topics"
    update = ProfileUpdate(path=path, value=["足球"], confidence=0.8, evidence_quote="看足球")
    apply_updates(profile, [update], START)
    restored = decode_profile(encode_profile(profile))
    assert restored == profile
    later = START + timedelta(days=365)
    assert effective_profile(restored, later).entries[path].confidence == pytest.approx(0.4)
    assert effective_profile(restored, later + timedelta(days=365)).entries[path].archived
    other = ProfileUpdate(path=path, value=["音乐"], confidence=0.75, evidence_quote="听音乐")
    assert apply_updates(restored, [other], later).conflicts == [path]
    other.confidence = 0.9
    assert apply_updates(restored, [other], later).applied == [path]
    assert decode_profile(encode_profile(restored)) == restored


def test_nondefault_metadata_is_preserved():
    profile = UserProfile(user_id="demo")
    submit_answer(profile, "小王")
    entry = next(iter(profile.entries.values()))
    entry.confidence = 0.85
    entry.archived = True
    entry.lifecycle = "dynamic"
    entry.evidence = []
    assert decode_profile(encode_profile(profile)) == profile


def test_unknown_storage_version_is_rejected():
    with pytest.raises(ValueError, match="storage version"):
        decode_profile(b'{"storage_version":3,"user_id":"demo","entries":{}}')
