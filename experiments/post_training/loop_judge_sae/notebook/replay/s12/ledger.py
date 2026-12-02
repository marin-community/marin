"""§12 spend ledger (DESIGN §12.7 hard cap: 100M prompt tokens incl. §11.7).

Each runner appends its usage; before launching a stage, check remaining headroom.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEDGER = HERE / "spend_ledger.json"
# Raised 100M -> 150M by the coordinator (message 6f40ae3b7dd6b48a7d7d50d00f112fdb,
# 2026-11-30): the original cap was sized on stripped traces; reasoning-faithful
# contexts are ~3-4x larger. Priority order unchanged if the projection still binds.
CAP = 150_000_000


def load():
    if LEDGER.exists():
        return json.loads(LEDGER.read_text())
    return {"entries": [], "total_prompt_tokens": 0}


def record(stage, prompt_tokens, completion_tokens=0, calls=0, note=""):
    data = load()
    data["entries"].append({
        "stage": stage, "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens, "calls": calls, "note": note,
    })
    data["total_prompt_tokens"] = sum(e["prompt_tokens"] for e in data["entries"])
    LEDGER.write_text(json.dumps(data, indent=1))
    return data


def remaining():
    return CAP - load()["total_prompt_tokens"]


if __name__ == "__main__":
    d = load()
    print(f"total prompt tokens: {d['total_prompt_tokens']:,} / {CAP:,} (remaining {remaining():,})")
    for e in d["entries"]:
        print(f"  {e['stage']}: {e['prompt_tokens']:,} prompt / {e['calls']} calls {e['note']}")
