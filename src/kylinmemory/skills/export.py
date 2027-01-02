"""Explicit, evidence-backed export of procedural memory (no execution)."""
from hashlib import sha256
import json
from itertools import combinations
import re

from kylinmemory.common.timestamps import utc_iso


def skill_version(atom, scene_content):
    """Bind confirmations to the method identity, its text and the scene content."""
    data = json.dumps([atom.id, atom.content, scene_content], ensure_ascii=False)
    return sha256(data.encode('utf-8')).hexdigest()


def candidate(database, filename, scene_content, atoms, atom_id):
    now = utc_iso()
    atom = next((item for item in atoms if item.id == atom_id), None)
    if not atom or atom.type != 'method' or atom.superseded_by or not atom.active_at(now):
        raise ValueError('An active method from this scene is required')
    sources = database.read_user_evidence(atom)
    # The export contract names one source session. Never attribute later
    # confirmations or evidence from another session to that session.
    extra = {mid for mid, _ in getattr(atom, "_source_links", ())}
    sources = [row for row in sources if row["id"] not in extra]
    if not sources:
        raise ValueError('The work method has no verifiable user evidence')
    return atom, {
        'schema_version': 1, 'version': skill_version(atom, scene_content),
        'scene': filename, 'atom_id': atom.id, 'method': atom.content,
        'source_session_id': sources[0]['session_id'],
        'source_message_ids': sorted({row['id'] for row in sources}),
    }


def export_skill(database, filename, scene_content, atoms, atom_id, confirmations):
    atom, preview = candidate(database, filename, scene_content, atoms, atom_id)
    version = preview['version']
    if not isinstance(confirmations, list) or not 2 <= len(confirmations) <= 20:
        raise ValueError('Provide between 2 and 20 user confirmation references')
    evidence_ids = database.read_skill_confirmations(atom, confirmations)
    verified = []
    for row in evidence_ids:
        match = re.fullmatch(r'CONFIRM SKILL SUCCESS ([a-f0-9]{64}) ([a-zA-Z0-9_-]{1,64})', row['content'].strip())
        if match and match[1] == version:
            verified.append({'session_id': row['session_id'], 'source_message_ids': [row['id']], 'run_id': match[2]})
    for first, second in combinations(verified, 2):
        if first['session_id'] != second['session_id'] and first['run_id'] != second['run_id']:
            return {**preview, 'confirmations': [first, second]}
    raise ValueError('Two independent user-confirmed runs in distinct sessions are required')
