"""Bound prompt size and avoid repeating evidence already covered by facts."""
import re
from kylinmemory.security.redact import redact_sensitive_text
from .tokenizer import bigrams, jaccard_similarity


def distinct(text, seen, threshold):
    # Small changes to numbers and negations can reverse the meaning.
    key = re.findall(r'\d+|不|无|未|禁止|否|\b(?:no|not|never)\b', text.casefold())
    grams = bigrams(text)
    if any(key == k and jaccard_similarity(grams, g) >= threshold for k, g in seen):
        return False
    seen.append((key, grams))
    return True


def deduplicate_atoms(ranked, threshold=0.9):
    seen = {}
    for atom, scores in ranked:
        scope = (atom.teamId, atom.userId, atom.agentId, atom.taskId, atom.type)
        if distinct(atom.content, seen.setdefault(scope, []), threshold):
            yield atom, scores


def pack_context(hits, *, l0_hits=(), scenes=(), max_context_chars=3500, max_context_tokens=None,
                 dedup_threshold=0.9):
    budget = max(0, int(max_context_chars))
    if max_context_tokens is not None:
        budget = min(budget, max(0, int(max_context_tokens))*2)
    seen, sections = [], []
    facts = [f"[{a.type}|{a.scene_name or 'general'}] {a.content}" for a, _ in hits
             if distinct(a.content, seen, dedup_threshold)]
    evidence = [f"[{h.role} #{h.message_id}] {redact_sensitive_text(h.content, force=True)}" for h in l0_hits
                if h.role in ("user", "assistant") and distinct(h.content, seen, dedup_threshold)]
    weights = []
    for name, lines in [('L1 atoms', facts), ('L0 evidence', evidence), ('L2 scenes', scenes)]:
        if lines:
            weights.append({'L1 atoms': 55, 'L0 evidence': 25, 'L2 scenes': 20}[name])
            sections.append(f'[atom-memory] recalled {name} (informational):\n' + '\n'.join(lines))
    room = max(0, budget - 2*(len(sections)-1))
    sizes = [0]*len(sections)
    total = sum(weights)
    # Satisfy short sections first, then split the remaining space by weight.
    for i in sorted(range(len(sections)), key=lambda i: len(sections[i]) / weights[i]):
        sizes[i] = min(len(sections[i]), room * weights[i] // total)
        room -= sizes[i]
        total -= weights[i]

    def clip(section, size):
        if len(section) <= size:
            return section
        prefix = section[:size]
        # Prefer whole entries when there is room for at least one.
        return prefix.rsplit('\n', 1)[0] if prefix.count('\n') >= 2 else prefix

    return '\n\n'.join(clip(s, n) for s, n in zip(sections, sizes))[:budget]
