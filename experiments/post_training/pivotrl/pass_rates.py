# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-candidate pass rates from the per-corpus Mochi sampling archives.

Each archive holds the latest finished attempt of every trial. An attempt without a score (an infrastructure
failure the driver gave up on) is counted as unscored and excluded from the rate, never counted as a failure.
"""

import json
from collections import defaultdict
from dataclasses import dataclass, field

from evalrecords.rollout_results import logical_samples
from finestore.reader import ReadView

from experiments.post_training.pivotrl.candidates import Family

BENCHMARK_PREFIX = "pivotrl-"


@dataclass
class CandidatePassRate:
    """Mochi's graded samples of one candidate."""

    family: str
    doc_id: str
    source_row: str
    scored: int = 0
    passed: int = 0
    unscored: int = 0
    metric_passes: dict[str, int] = field(default_factory=dict)

    @property
    def pass_rate(self) -> float | None:
        return self.passed / self.scored if self.scored else None


def archive_pass_rates(archive: str) -> list[CandidatePassRate]:
    """Pass rates of every candidate sampled in one archive, in document order."""
    rates: dict[str, CandidatePassRate] = {}
    passes: dict[str, defaultdict[str, int]] = {}
    for sample in logical_samples(ReadView(archive)):
        task = sample["task"]
        if not task.startswith(BENCHMARK_PREFIX):
            raise ValueError(f"Not a pivot sampling benchmark: {task}")
        doc_id = sample["doc_id"]
        if doc_id not in rates:
            family = Family(task.removeprefix(BENCHMARK_PREFIX))
            rates[doc_id] = CandidatePassRate(family.value, doc_id, json.loads(sample["doc"])["source"])
            passes[doc_id] = defaultdict(int)
        rate = rates[doc_id]
        score = sample["grading"]["score"]
        if score is None:
            rate.unscored += 1
            continue
        rate.scored += 1
        rate.passed += score == 1
        for name, value in sample["metrics"] or ():
            passes[doc_id][name] += value == 1
    for doc_id, rate in rates.items():
        rate.metric_passes = dict(passes[doc_id])
    return sorted(rates.values(), key=lambda rate: rate.doc_id)
