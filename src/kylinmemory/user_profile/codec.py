"""Compact on-disk JSON, separate from the public UserProfile schema."""

from __future__ import annotations

import json

from .models import UserProfile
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
                if item["observed_at"] == entry["updated_at"]:
                    del item["observed_at"]
    return document


def encode_profile(profile: UserProfile) -> bytes:
    return json.dumps(compact_document(profile), ensure_ascii=False, separators=(",", ":")).encode()


def decode_profile(data: bytes) -> UserProfile:
    document = json.loads(data)
    if not isinstance(document, dict) or "storage_version" not in document:
        return UserProfile.model_validate(document)
    if document.pop("storage_version") != 2:
        raise ValueError("Unsupported profile storage version")

    entries = document.get("entries")
    if not isinstance(entries, dict):
        raise ValueError("Missing profile entries")
    for path, entry in entries.items():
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
    return UserProfile.model_validate(document)
