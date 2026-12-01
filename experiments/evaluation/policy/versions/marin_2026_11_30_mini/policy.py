# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A directional subset of ``marin-2026-11-30``: its baselines, window and evaluation settings on fixed item subsets.

``items.yaml`` names the evaluations and the corpus source rows each runs; everything else is the full policy's.
README.md says how the items were chosen.
"""

from pathlib import Path

import yaml

from experiments.evaluation.policy.schema import Policy
from experiments.evaluation.policy.versions.marin_2026_11_30.policy import POLICY as FULL

ITEMS: dict[str, list[str]] = yaml.safe_load(Path(__file__).with_name("items.yaml").read_text())

if unknown := set(ITEMS) - {evaluation.name for evaluation in FULL.evaluations}:
    raise ValueError(f"items.yaml names evaluations {sorted(unknown)} that {FULL.version} does not declare")

EVALUATIONS = tuple(
    evaluation.model_copy(
        update={"run": evaluation.run.model_copy(update={"source_rows": tuple(sorted(ITEMS[evaluation.name]))})}
    )
    for evaluation in FULL.evaluations
    if evaluation.name in ITEMS
)

POLICY = Policy(
    version="marin-2026-11-30-mini",
    baselines=FULL.baselines,
    evaluations=EVALUATIONS,
    serving_window=FULL.serving_window,
    # Each evaluation is small, so its slowest reply or episode, not throughput, sets its length; running them all
    # at once keeps the server's wall-clock near the slowest one.
    evaluations_per_server=len(EVALUATIONS),
)
