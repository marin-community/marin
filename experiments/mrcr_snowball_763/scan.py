"""CPU scan of the whole #763 pool: phantom terms (the 684/687 definition) and the 687 decontamination guard.

  python scan.py OUT.json PILLAR [SHARD NUM_SHARDS]
With a shard, only rows whose position in the pillar is SHARD mod NUM_SHARDS are scanned and the row-count check is skipped.
Phantom: the final reply's reasoning_content (the shared rule), and separately its content (reported, not gated).
Decontam: Guard(b2/index).check over every message text, reasoning + "\n" + content, as the 687 worker does.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pool
from phantom_terms import phantom_terms

GUARD_BASE = pool.BASE / "pilot-100-453456e333d0d21e"
pool.checked(GUARD_BASE / "SHA256SUMS", "453456e3")
pool.checked(GUARD_BASE / "decontam.py", "f5ca7844")
sys.path.insert(0, str(GUARD_BASE))
from decontam import Guard  # noqa: E402

GUARD = Guard(GUARD_BASE / "b2/index")


def texts(messages):
    return [((m.get("reasoning_content") or "") + "\n" + str(m.get("content") or "")).strip() for m in messages]


def main(out, pillar, shard=0, num_shards=1):
    report = dict(rows={}, phantom_reasoning=[], phantom_content=[], decontam=[], duplicates=[])
    seen = {}
    rows = pool.PILLARS[pillar]
    n = Counter()
    for k, (name, r) in enumerate(rows()):
        if k % num_shards != shard:
            continue
        msgs = r["messages"]
        final, convo = msgs[-1], msgs[:-1]
        n[":".join(name.split(":")[:2]) if pillar == "pillar3" else name.split(":")[0]] += 1
        if terms := phantom_terms(final.get("reasoning_content") or "", convo):
            report["phantom_reasoning"].append([name, terms])
        if terms := phantom_terms(str(final.get("content") or ""), convo):
            report["phantom_content"].append([name, terms])
        try:
            GUARD.check(texts(msgs))
        except ValueError:
            report["decontam"].append(name)
        key = json.dumps(msgs, sort_keys=True)
        if key in seen:
            report["duplicates"].append([seen[key], name])
        seen.setdefault(key, name)
    report["rows"][pillar] = dict(n)
    total = sum(n.values())
    assert num_shards > 1 or total == pool.EXPECTED_ROWS[pillar], (pillar, total)
    print(pillar, total, dict(n), flush=True)
    Path(out).write_text(json.dumps(report, indent=1))
    print({k: len(v) for k, v in report.items() if k != "rows"})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
