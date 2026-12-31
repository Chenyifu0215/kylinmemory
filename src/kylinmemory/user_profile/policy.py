"""Deterministic validation, privacy boundaries, conflict handling, and decay."""

from __future__ import annotations

import math
from copy import deepcopy
from datetime import datetime
from typing import Iterable

from .models import ApplyResult, Evidence, ProfileEntry, ProfileUpdate, ProfileValue, UserProfile, utc_now
from .schema import FIELD_BY_PATH

MIN_INFERRED_CONFIDENCE = 0.70


def _string_list(value: object) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, list):
        return {item for item in value if isinstance(item, str)}
    return set()


def _boundary_paths(profile: UserProfile, boundary_path: str) -> set[str]:
    entry = profile.entries.get(boundary_path)
    return _string_list(entry.value) if entry else set()


def _matches_path(path: str, restrictions: Iterable[str]) -> bool:
    return any(path == item or path.startswith(f"{item}.") for item in restrictions)


def _same_value(left: ProfileValue, right: ProfileValue) -> bool:
    # Python considers True == 1. Profile values must keep their JSON types.
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            type(a) is type(b) and a == b for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right


def _edit_list(existing: ProfileEntry | None, update: ProfileUpdate) -> ProfileValue | None:
    """Only explicit, exact item edits can change part of a list."""
    if not update.explicit or not isinstance(update.value, list) or not update.value:
        return None
    current = existing.value if existing else []
    if not isinstance(current, list):
        return None
    items = list(current)
    if update.action == "append":
        for item in update.value:
            if not any(_same_value(item, old) for old in items):
                items.append(item)
        return items
    remaining = [old for old in items if not any(_same_value(item, old) for item in update.value)]
    return remaining if len(remaining) < len(items) else None


def apply_updates(
    profile: UserProfile,
    updates: list[ProfileUpdate],
    now: datetime | None = None,
) -> ApplyResult:
    result = ApplyResult()
    timestamp = now or utc_now()

    # Privacy boundary changes take effect before other updates in the same batch.
    ordered = sorted(updates, key=lambda item: not item.path.startswith("boundaries."))
    for update in ordered:
        field = FIELD_BY_PATH[update.path]
        if (field.lifecycle == "boundary" or update.path == "interaction.preferences") and not update.explicit:
            result.rejected.append(update.path)
            continue
        if update.action == "delete":
            if not update.explicit or update.value is not None:
                result.rejected.append(update.path)
                continue
            if profile.entries.pop(update.path, None) is not None:
                result.deleted.append(update.path)
            continue
        if update.value is None or not update.evidence_quote.strip():
            result.rejected.append(update.path)
            continue
        if not update.explicit and update.confidence < MIN_INFERRED_CONFIDENCE:
            result.rejected.append(update.path)
            continue
        if not update.path.startswith("boundaries."):
            never_store = _boundary_paths(profile, "boundaries.retention_policies")
            do_not_infer = _boundary_paths(profile, "boundaries.inference_policies")
            if _matches_path(update.path, never_store):
                profile.entries.pop(update.path, None)
                result.rejected.append(update.path)
                continue
            if not update.explicit and _matches_path(update.path, do_not_infer):
                result.rejected.append(update.path)
                continue
        existing = profile.entries.get(update.path)
        value = update.value
        if update.path in {
            "ecosystem.software", "life.lifestyle.routines", "background.skills",
            "interaction.preferences", "interests.items", "boundaries.content_policies",
        }:
            items = value if isinstance(value, list) else [value]
            if not items or not all(isinstance(item, str) and item.strip() for item in items):
                result.rejected.append(update.path)
                continue
            if update.action == "upsert":
                value = list(dict.fromkeys(item.strip() for item in items))
        if update.action in {"append", "remove"}:
            value = _edit_list(existing, update)
            if value is None:
                result.rejected.append(update.path)
                continue
            if not value:
                del profile.entries[update.path]
                result.deleted.append(update.path)
                continue

        quote = update.evidence_quote.strip()
        source = Evidence(quote=quote, observed_at=timestamp, atom_id=update._atom_id)
        if existing:
            same = _same_value(existing.value, value)
            protected = existing.source in {"onboarding", "explicit"}
            stronger = update.explicit and not protected
            if not update.explicit:
                stronger = not protected and update.confidence > existing.confidence
                if not same and not stronger:
                    result.conflicts.append(update.path)
                    continue
            if same and not stronger:
                # Reconfirmation refreshes decay without weakening provenance.
                existing.updated_at = timestamp
                new_link = source.atom_id and all(e.atom_id != source.atom_id for e in existing.evidence)
                if (not existing.evidence or new_link) and (update.explicit or not protected):
                    prior = [item for item in existing.evidence if item.quote != quote]
                    existing.evidence = prior[-9:] + [source]
                result.applied.append(update.path)
                continue

        evidence = [item for item in existing.evidence if item.quote != quote] if existing else []
        evidence = evidence[-9:] + [source]
        profile.entries[update.path] = ProfileEntry(
            value=value,
            confidence=1.0 if update.explicit else update.confidence,
            source="explicit" if update.explicit else "inferred",
            lifecycle=field.lifecycle,
            evidence=evidence,
            updated_at=timestamp,
        )
        result.applied.append(update.path)

    profile.updated_at = timestamp
    return result


def effective_profile(profile: UserProfile, now: datetime | None = None) -> UserProfile:
    """Return a view with time-decayed dynamic confidence; never mutates storage."""

    timestamp = now or utc_now()
    view = deepcopy(profile)
    for path, entry in view.entries.items():
        field = FIELD_BY_PATH[path]
        if field.lifecycle != "dynamic" or not field.half_life_days or entry.source == "explicit":
            continue
        age_days = max(0.0, (timestamp - entry.updated_at).total_seconds() / 86_400)
        entry.confidence *= math.pow(0.5, age_days / field.half_life_days)
        entry.archived = entry.archived or entry.confidence < 0.25
    return view
