"""Run metadata for the mochi .744 shaped-arm follow-up (BRIEF.md in
~/Documents/experiments/active/mochi-744-shaped-followup/)."""

from __future__ import annotations

from typing import TypedDict

S3_ROOT = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/mochi-lr-steps"
OUT_ROOT = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-744-followup"

# Iris root jobs on cw-us-east-08a, for provenance.
IRIS_ROOTS = {
    "744": "/benfeuer/mochi-lr-3e-5-ratio-shape1-2026.11.30.744",
    "735": "/benfeuer/mochi-lr-3e-5-ratio-2026.11.29.735",
}


class ArmConfig(TypedDict):
    label: str
    run_id: str
    train_pkl_prefix: str
    train_pkl_steps: list[int]
    compare_pkl_steps: list[int]
    val_jsonl_prefix: str
    val_steps: list[int]
    micro210_finestore: str
    micro210_evaldash: str
    micro210_score: float
    micro210_scored: str
    micro210_attempt: str
    train_traces_repo: str
    micro210_traces_repo: str
    commit: str
    notes: str


ARMS: dict[str, ArmConfig] = {
    "744": {
        "label": ".744 shaped",
        "run_id": "mochi-lr-steps/lr-3e-5-ratio-shape1-2026.11.30.744",
        "train_pkl_prefix": f"{S3_ROOT}/lr-3e-5-ratio-shape1/2026.11.30.744/exports/dumped_data",
        "train_pkl_steps": list(range(6, 51)),  # native steps 6..50 (resume of .741 from step 5)
        "compare_pkl_steps": list(range(6, 51)),
        "val_jsonl_prefix": (f"{S3_ROOT}/lr-3e-5-ratio-shape1/2026.11.30.744/exports/dumped_evals/a1a903a5fe58"),
        "val_steps": [5, 25, 50],
        "micro210_finestore": (
            "s3://marin-us-east-02a/marin/evals/mochi-lr-steps/lr-3e-5-ratio-shape1/"
            "micro210-2026.11.30.744-2026.11.23-together/finestore/data/_finestore_blob_parts/"
            "w=long-loop-archive/g=0"
        ),
        "micro210_evaldash": (
            "https://marina.oa.dev/evaldash/runs/mochi-lr-steps%2Flr-3e-5-ratio-shape1%2F"
            "micro210-2026.11.30.744-2026.11.23-together"
        ),
        "micro210_score": 0.6096677588736411,
        "micro210_scored": "430/434",
        "micro210_attempt": "a911dc9c37b0",
        "train_traces_repo": "open-athena/mochi-rl-744-shape1-train-traces",
        "micro210_traces_repo": "open-athena/mochi-rl-744-shape1-micro210-traces",
        "commit": "7cccefdd87 (benfeuer/long-loop-prototype)",
        "notes": "L3r 3e-5 ratio 50 steps + outcome-gated loop.penalty 1.0 (widened 512/4096), "
        "non_termination.penalty 1.0, RLOO all-fail clamp; full-state resume of .741 from native step 5.",
    },
    "735": {
        "label": ".735 unshaped twin",
        "run_id": "mochi-lr-steps/lr-3e-5-ratio-2026.11.29.735",
        "train_pkl_prefix": f"{S3_ROOT}/lr-3e-5-ratio/2026.11.29.735/exports/dumped_data",
        "train_pkl_steps": list(range(1, 151)),  # ran to 150; Micro210 export was step 50
        # Comparison horizon matches .744 (coordinator instruction): steps 1..50 only.
        "compare_pkl_steps": list(range(1, 51)),
        "val_jsonl_prefix": (f"{S3_ROOT}/lr-3e-5-ratio/2026.11.29.735/exports/dumped_evals/aca300c23b7a"),
        "val_steps": [0, 25, 50, 75, 100, 125],
        "micro210_finestore": (
            "s3://marin-us-east-02a/marin/evals/mochi-lr-steps/lr-3e-5-ratio/"
            "micro210-step-50-early-2026.11.29.735-2026.11.23-together/finestore/data/"
            "_finestore_blob_parts/w=long-loop-archive/g=0"
        ),
        "micro210_evaldash": (
            "https://marina.oa.dev/evaldash/runs/mochi-lr-steps%2Flr-3e-5-ratio%2F"
            "micro210-step-50-early-2026.11.29.735-2026.11.23-together"
        ),
        "micro210_score": 0.5944,
        "micro210_scored": "per evaldash record",
        "micro210_attempt": "a37934df5796",
        "train_traces_repo": "open-athena/mochi-rl-735-unshaped-train-traces",
        "micro210_traces_repo": "open-athena/mochi-rl-735-unshaped-micro210-traces",
        "commit": "campaign branch codex/91-mochi-rl-data-campaign (logbook #91)",
        "notes": "L3r 3e-5 ratio, no shaping; ran 150 steps but its Micro210 export is step 50.",
    },
}

# Seeded per-step, per-source training-rollout sample size (both arms exceed the ~50 GB
# all-rows threshold: .744 198.2 GB, .735 602.0 GB).
SAMPLE_ROWS_PER_GROUP = 32
SAMPLE_SEED = 20261201
