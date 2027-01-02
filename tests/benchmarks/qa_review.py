"""Second pass over saved QA logs. No model calls and no changes to original verdicts.

Export a sheet without the original judge or retrieval traces, mark every row
independently, then join by ID and exact question/reference/answer. Require
requested date precision, units, counts and every essential list item. Accept
equivalent phrasing and harmless detail. Abstention needs an unanswerable task.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


_FIELDS = ('id', 'category', 'question', 'reference', 'prediction')


def sheet(rows):
    return [dict({k: r[k] for k in _FIELDS}, strict_correct=None, reason='') for r in rows]


def compare(rows, reviews):
    by_id = {r['id']: r for r in reviews}
    if (not rows or len(by_id) != len(reviews) or len(rows) != len(by_id)
            or {r['id'] for r in rows} != by_id.keys()):
        raise ValueError('Expected exactly one review for every answer')
    totals = Counter()
    groups = {}
    changes = []
    for row in rows:
        verdict = by_id[row['id']]
        if any(verdict[k] != row[k] for k in _FIELDS):
            raise ValueError(f"Review from a different run: {row['id']}")
        raw, strict = row['correct'], verdict['strict_correct']
        if type(raw) is not bool or type(strict) is not bool:
            raise ValueError(f"Missing or invalid verdict: {row['id']}")
        if raw != strict:
            reason = verdict.get('reason')
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"Explain a changed verdict: {row['id']}")
            changes.append(dict(id=row['id'], original=raw, strict=strict, reason=reason))
        for counts in (totals, groups.setdefault(row['category'], Counter())):
            counts.update(n=1, original=int(raw), strict=int(strict))
    return dict(total=totals, groups=groups, changes=changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--review', type=Path, help='Completed JSONL sheet, omit to export a blank one')
    args = parser.parse_args()

    def read(path):
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

    rows = read(args.log)
    if args.review:
        print(json.dumps(compare(rows, read(args.review)), ensure_ascii=False, indent=2))
    else:
        for item in sheet(rows):
            print(json.dumps(item, ensure_ascii=False))


if __name__ == '__main__':
    main()
