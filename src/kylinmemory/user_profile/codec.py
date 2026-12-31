"""Compact on-disk JSON, separate from the public UserProfile schema."""

from __future__ import annotations

import json

from .models import ProfileEntry, UserProfile
from .schema import FIELD_BY_PATH


def compact_document(profile: UserProfile) -> dict:
    document = profile.model_dump(mode="json")
    document["storage_version"] = 2
    for path, entry in document["entries"].items():
        if entry["lifecycle"] == FIELD_BY_PATH[path].lifecycle:
            del entry["lifecycle"]
        if entry["source"] in ("explicit", "onboarding") and entry["confidence"] == 1.0:
            del entry["confidence"]
        if not entry["archived"]:
            del entry["archived"]
        if not entry["evidence"]:
            del entry["evidence"]
        else:
            for item in entry["evidence"]:
                if not item["atom_id"]:
                    del item["atom_id"]
                if item["observed_at"] == entry["updated_at"]:
                    del item["observed_at"]
    return document


def encode_profile(profile: UserProfile) -> bytes:
    return json.dumps(compact_document(profile), ensure_ascii=False, separators=(",", ":")).encode()


_PRIVACY_LABELS = {
    "boundaries.location_privacy": "位置隐私",
    "boundaries.third_party_privacy": "第三方隐私",
    "boundaries.sensitive_topics": "敏感话题",
}
_MERGED_FIELDS = {
    "boundaries.content_policies": set(_PRIVACY_LABELS),
    "interests.items": {f"interests.long_term.{suffix}" for suffix in ("topics", "activities", "content")},
    "ecosystem.software": {f"ecosystem.software.{suffix}" for suffix in
                           ("communication", "productivity", "development", "creative")},
    "life.lifestyle.routines": {"life.lifestyle.sleep", "life.lifestyle.free_time", "life.lifestyle.exercise"},
}
_OLD_PATHS = {old: target for target, paths in _MERGED_FIELDS.items() for old in paths}
_OLD_PATHS["background.learning_style"] = "interaction.learning_style"
_OLD_PATHS["interests.long_term"] = "interests.items"


def _restore_entry(path: str, entry: dict) -> None:
    if path not in FIELD_BY_PATH or not isinstance(entry, dict) or "updated_at" not in entry:
        raise ValueError("Invalid stored profile entry")
    entry.setdefault("lifecycle", FIELD_BY_PATH[path].lifecycle)
    if entry.get("source") in ("explicit", "onboarding"):
        entry.setdefault("confidence", 1.0)
    evidence = entry.get("evidence", [])
    if not isinstance(evidence, list):
        raise ValueError("Invalid stored profile evidence")
    for item in evidence:
        if isinstance(item, dict):
            item.setdefault("observed_at", entry["updated_at"])


def _merge_list(entries: dict, target: str, old_paths: set[str]) -> None:
    if not old_paths.intersection(entries):
        return
    records = []
    for path in tuple(entries):
        if path not in old_paths and path != target:
            continue
        entry = entries.pop(path)
        _restore_entry(target, entry)
        record = ProfileEntry.model_validate(entry)
        if path in _PRIVACY_LABELS:
            items = record.value if isinstance(record.value, list) else [record.value]
            record.value = [f"{_PRIVACY_LABELS[path]}：{item}" for item in items]
        records.append(record)
    active = [entry for entry in records if not entry.archived] or records
    values = [v for e in active for v in (e.value if isinstance(e.value, list) else [e.value])]
    quotes = sorted((q for e in active for q in e.evidence), key=lambda q: q.observed_at)
    latest = {q.quote: q for q in quotes}
    # Keep explicit values protected against later inferred replacements.
    base = max(active, key=lambda e: (e.source != "inferred", e.updated_at))
    entries[target] = base.model_copy(update={
        "value": list(dict.fromkeys(values)),
        "updated_at": max(e.updated_at for e in active),
        "evidence": sorted(latest.values(), key=lambda q: q.observed_at)[-10:],
    }).model_dump(mode="json")


def decode_profile(data: bytes) -> UserProfile:
    document = json.loads(data)
    # Discard retired fields before validating either on-disk format.
    if isinstance(document, dict) and isinstance(document.get("entries"), dict):
        entries = document["entries"]
        entries.pop("needs.items", None)
        entries.pop("background.experience", None)
        entries.pop("background.certifications", None)
        if "background.learning_style" in entries:
            entries.setdefault("interaction.learning_style", entries.pop("background.learning_style"))
        for field in ("area", "housing", "household", "facilities", "environment"):
            entries.pop(f"life.residence.{field}", None)
        for path in ("life.relations.work", "life.relations.community", "life.care_responsibilities"):
            entries.pop(path, None)
        entries.pop("ecosystem.smart_home", None)
        entries.pop("ecosystem.physical_tools", None)
        for field in ("transport", "commute", "spending"):
            entries.pop(f"life.lifestyle.{field}", None)
        for target, old_paths in _MERGED_FIELDS.items():
            _merge_list(entries, target, old_paths)
        for path in ("life.lifestyle.routines", "background.skills", "boundaries.content_policies"):
            entry = entries.get(path)
            if isinstance(entry, dict) and isinstance(entry.get("value"), str):
                entry["value"] = [entry["value"]]
        for path in ("boundaries.retention_policies", "boundaries.inference_policies"):
            policy = entries.get(path)
            if isinstance(policy, dict):
                value = policy.get("value")
                if value == "background":
                    value = [value]
                if isinstance(value, list) and all(isinstance(v, str) for v in value):
                    paths = [_OLD_PATHS.get(v, v) for v in value]
                    if "background" in paths:
                        paths.append("interaction.learning_style")
                    policy["value"] = list(dict.fromkeys(paths))
                elif isinstance(value, str) and value in _OLD_PATHS:
                    policy["value"] = _OLD_PATHS[value]
        # Onboarding previously saved the user's own job title under category.
        category = entries.pop("occupation.category", None)
        if isinstance(category, dict) and category.get("source") == "onboarding":
            entries.setdefault("occupation.title", category)
        for field in ("industry", "engagement", "location_mode", "schedule"):
            entries.pop(f"occupation.{field}", None)
        for path in tuple(entries):
            if path.startswith(("locale.", "personality.")):
                del entries[path]
    if not isinstance(document, dict) or "storage_version" not in document:
        return UserProfile.model_validate(document)
    if document.pop("storage_version") != 2:
        raise ValueError("Unsupported profile storage version")

    entries = document.get("entries")
    if not isinstance(entries, dict):
        raise ValueError("Missing profile entries")
    for path, entry in entries.items():
        _restore_entry(path, entry)
    return UserProfile.model_validate(document)
