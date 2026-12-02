"""§11 stage 2: draw the stratified judge sample with fixed seeds.

Draw per DESIGN §11.2 (coordinator amendments incorporated):
- (a)  100 static-fired failed rows.
- (a') all 32 static-fired passing rows (false-flag metric).
- (b)  300 static-silent failed rows (oversampled).
- (c1) all (0 in this archive; kept for future dumps).
- (c2) all 63 #10197 infra-masked rows.
- (d)  100 static-silent passing rows.
Deduplicate by task identity (data_source, uid) within a dump, keeping the
first occurrence. Seeds fixed before draws (2026-11-30): per-stratum seeds are
derived from the stratum name and the protocol date; recorded here.
"""

import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRATA = HERE / "strata.jsonl"
OUT = HERE / "sample.jsonl"

# Pre-registered draw sizes (DESIGN §11.2 table).
DRAW = {"a": 100, "a_prime": 32, "b": 300, "c1": 63, "c2": 63, "d": 100}
# c1/c2 target "all available"; the 63 is an upper bound from the measured
# archive — the draw takes min(target, available).
SEED = 20261130


def main():
    rows = [json.loads(line) for line in STRATA.read_text().splitlines()]
    # Dedupe by task identity within a dump: keep the first occurrence.
    seen = set()
    unique = []
    for row in rows:
        key = (row["dump"], row["data_source"], row["uid"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    by_stratum = {}
    for row in unique:
        by_stratum.setdefault(row["stratum"], []).append(row)

    drawn = []
    for stratum in sorted(DRAW):
        pool = by_stratum.get(stratum, [])
        target = DRAW[stratum]
        rng = random.Random(SEED + hash(stratum) % 1000)
        if len(pool) <= target:
            take = pool
        else:
            take = rng.sample(pool, target)
        drawn.extend(take)
        print(f"{stratum}: pool={len(pool)} drawn={len(take)}")

    rng = random.Random(SEED)
    rng.shuffle(drawn)
    OUT.write_text("\n".join(json.dumps(r) for r in drawn))
    print(f"wrote {len(drawn)} rows to {OUT}")
    print("drawn strata:", dict(sorted(Counter(r['stratum'] for r in drawn).items())))
    print("drawn dumps:", dict(sorted(Counter(r['dump'].split('/')[0] for r in drawn).items())))


if __name__ == "__main__":
    main()
