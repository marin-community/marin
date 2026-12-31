# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Trial eval policy approximating the October 2026 policy on curated TaskSpec benchmarks."""

from pathlib import Path

from experiments.evaluation.curated import load_evaluations
from experiments.evaluation.policy.schema import Policy

POLICY = Policy(
    version="marin-2026-11-20-trial",
    baselines=("muse-glimmer-30b", "nvidia-nemotron-3.5-super-vl-120b-a12b-bf16", "qwen3.6-35b-a3b"),
    evaluations=load_evaluations(Path(__file__).with_name("evaluations.yaml")),
    evaluations_per_server=4,
    agent_evaluations_per_server=2,
    smoke_limit=20,
)
