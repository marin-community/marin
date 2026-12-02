"""§11 stage 1: static verdicts + strata on the archived dumps.

Static verdicts run the LANDED shape1 family code (vendored from the
benfeuer/long-loop-prototype worktree) so the strata match exactly what
production charges.

Strata (DESIGN §11.2, coordinator amendments incorporated):
- (a)  static fired, failed        — loop_family fires OR (stop not accepted and
      outcome <= 0): the rows shape1 charges today.
- (a') static fired, passed        — the detector fires on a passing row (the
      outcome gate suppresses the charge); carried for the false-flag metric.
- (b)  static silent, failed      — score 0, non-masked, no fire, accepted stop.
- (c1) static silent, chargeable non-accepted stop — stop not accepted but the
      family stayed silent (outcome gate suppressed non_termination). Empty in
      this archive (no `length` stops; no passing timeouts); kept for future
      dumps.
- (c2) #10197 infra-masked rows    — error_treatment == mask / exception;
      judged for measurement only, never charged.
- (d)  static silent, passed.

Writes s11/strata.jsonl: one row per (dump, uid) with the stratum, static
verdict detail, and context sizes.
"""

import glob
import json
import sys
from collections import Counter
from pathlib import Path

REPLAY = Path(__file__).resolve().parent.parent.parent
WORKTREE = Path("/Users/benfeuer/Documents/marin-worktrees/loop-detector-family")
sys.path.insert(0, str(WORKTREE / "lib" / "rolloutengine" / "src"))
sys.path.insert(0, str(WORKTREE / "vendor" / "skyrl" / "skyrl-train"))

import pyarrow.parquet as pq  # noqa: E402

from skyrl_train.config.reward_shaping import parse_trajectory_reward_shaping_config  # noqa: E402
from skyrl_train.trajectory_runners.trajectory_reward_shaping import _loop_family_hit  # noqa: E402

# The shape1 arm's approved shaping config: widened 512/4096 loop windows.
SHAPE1_SHAPING = {
    "enabled": True,
    "loop": {"max_period_tokens": 512, "tail_tokens": 4096, "penalty": 1.0},
    "non_termination": {"penalty": 1.0},
}

DUMPS = sorted(glob.glob(str(REPLAY / "replay" / "data" / "*.parquet")))
SEVEN37 = [
    path
    for path in sorted(glob.glob(str(REPLAY / "replay" / "s11" / "data" / "737-step50" / "global_step_50_evals" / "*.jsonl")))
    if not path.endswith("aggregated_results.jsonl")
]
OUT = REPLAY / "replay" / "s11" / "strata.jsonl"

ACCEPTED_STOPS = {"stop", "complete", "eos", "end_turn"}


def row_fields(row):
    """Normalize a dump row (parquet or 737 jsonl) to the fields stage 1 uses."""
    messages = row.get("messages_json") or row.get("messages")
    if isinstance(messages, str):
        messages = json.loads(messages)
    return {
        "uid": row["uid"],
        "task_id": row["task_id"],
        "data_source": row["data_source"],
        "score": row["score"],
        "stop_reason": row["stop_reason"],
        "error_treatment": row.get("error_treatment"),
        "exception_type": row.get("exception_type"),
        "response_token_ids": row["response_token_ids"],
        "messages": messages or [],
        "prompt_chars": len(row.get("input_prompt") or ""),
        "response_chars": len(row.get("output_response") or ""),
        "verification_reason": (row.get("verification") or {}).get("reason") if isinstance(row.get("verification"), dict) else row.get("verification_reason"),
    }


def stratum_of(cls, loop_family, stop_accepted):
    """Assign the §11.2 stratum. Masked rows are always c2 (never charged)."""
    if cls == "masked":
        return "c2"
    if cls == "pass":
        if loop_family:
            return "a_prime"
        if not stop_accepted:
            return "c1"
        return "d"
    # failed, non-masked
    if loop_family or not stop_accepted:
        return "a"
    return "b"


def process(row, cfg, dump):
    """Compute the static verdict + stratum for one normalized row."""
    response_ids = row["response_token_ids"]
    loss_mask = [1] * len(response_ids)  # dumps carry no masks; single-live-turn rows
    # Production passes one identity per generated row; these dumps have
    # exactly one live generation, so the action rules (near-dup chain,
    # cycle) cannot fire — only the token rules contribute, which is
    # production-faithful for single-live-turn episodes.
    identities = [""]
    loop_family = bool(_loop_family_hit(response_ids, loss_mask, identities, cfg.loop))
    stop = (row["stop_reason"] or "").strip().lower()
    stop_accepted = stop in ACCEPTED_STOPS
    if row["error_treatment"] == "mask" or row["exception_type"]:
        cls = "masked"
    elif (row["score"] or 0) > 0:
        cls = "pass"
    else:
        cls = "fail"
    return {
        "dump": dump,
        "uid": row["uid"],
        "task_id": row["task_id"],
        "data_source": row["data_source"],
        "cls": cls,
        "score": row["score"],
        "stop_reason": row["stop_reason"],
        "error_treatment": row["error_treatment"],
        "exception_type": row["exception_type"],
        "stratum": stratum_of(cls, loop_family, stop_accepted),
        "loop_family": loop_family,
        "non_termination_chargeable": (not stop_accepted) and cls in ("fail", "masked"),
        "n_response_tokens": len(response_ids),
        "n_messages": len(row["messages"]),
        "prompt_chars": row["prompt_chars"],
        "response_chars": row["response_chars"],
        "verification_reason": row["verification_reason"],
    }


def main():
    cfg = parse_trajectory_reward_shaping_config(SHAPE1_SHAPING)
    rows = []
    for path in DUMPS:
        for raw in pq.read_table(path).to_pylist():
            rows.append(process(row_fields(raw), cfg, Path(path).stem))
    for path in SEVEN37:
        with open(path) as handle:
            for line in handle:
                rows.append(process(row_fields(json.loads(line)), cfg, "lr-3e-6-ratio-2026.11.29.737/step50"))
    OUT.write_text("\n".join(json.dumps(r) for r in rows))
    counters = Counter(r["stratum"] for r in rows)
    print(f"wrote {len(rows)} rows to {OUT}")
    print("strata:", dict(sorted(counters.items())))
    # cross-checks against REPORT.md's measured facts (5-dump archive only)
    base = [r for r in rows if not r["dump"].startswith("lr-3e-6")]
    fails = [r for r in base if r["cls"] == "fail"]
    timeouts = [r for r in fails if r["stop_reason"] == "total_turn_timeout"]
    masked = [r for r in base if r["cls"] == "masked"]
    passes = [r for r in base if r["cls"] == "pass"]
    a_prime = [r for r in base if r["stratum"] == "a_prime"]
    print(f"base-dump fails={len(fails)} (REPORT: 452) timeouts={len(timeouts)} (REPORT: 85) "
          f"masked={len(masked)} (REPORT: 53) passes={len(passes)} (REPORT: 465) "
          f"a_prime={len(a_prime)} (REPORT: ~8 ungated family pass fires)")
    seven37 = [r for r in rows if r["dump"].startswith("lr-3e-6")]
    print(f"737 rows={len(seven37)} strata:", dict(sorted(Counter(r['stratum'] for r in seven37).items())))


if __name__ == "__main__":
    main()
