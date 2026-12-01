# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A directional subset of ``marin-2026-11-30``: its baselines and window, on fixed item subsets.

``items.yaml`` names the evaluations and the corpus source rows each runs; some run fewer trials or a shorter
reply cap, and everything else is the full policy's.
README.md says how the items were chosen.
"""

from pathlib import Path

import yaml
from evalrecords.records import EvaluationOverrides, EvaluationSelection

from experiments.evaluation.policy.schema import Policy
from experiments.evaluation.policy.versions.marin_2026_11_30.policy import POLICY as FULL

ITEMS: dict[str, list[str]] = yaml.safe_load(Path(__file__).with_name("items.yaml").read_text())

if unknown := set(ITEMS) - {evaluation.name for evaluation in FULL.evaluations}:
    raise ValueError(f"items.yaml names evaluations {sorted(unknown)} that {FULL.version} does not declare")

# The full policy lets these replies run to the window, which takes hours. The cap bounds the mini's time, at the cost
# of gains a checkpoint makes by reasoning past it.
REPLY_CAP = 65536
CAPPED = frozenset(
    {"arc-agi-2", "imo-answerbench", "imo-proofbench", "frontierscience-olympiad", "frontierscience-research"}
)
# These protocols sample each item three or four times. ARC-AGI-2 keeps its two trials, which its pass@2 needs.
ONE_TRIAL = frozenset({"gpqa-diamond", "pdbthink", "imo-answerbench", "imo-proofbench"})


def _mini_run(evaluation: EvaluationSelection) -> EvaluationOverrides:
    update: dict[str, object] = {"source_rows": tuple(sorted(ITEMS[evaluation.name]))}
    if evaluation.name in CAPPED:
        update["max_tokens"] = REPLY_CAP
    if evaluation.name in ONE_TRIAL:
        update["trials"] = 1
    return evaluation.run.model_copy(update=update)


EVALUATIONS = tuple(
    evaluation.model_copy(update={"run": _mini_run(evaluation)})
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
    separate_agent_server=True,
)
