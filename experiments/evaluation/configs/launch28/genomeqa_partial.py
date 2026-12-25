# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score the live #105 treatment genomeqa archive for the #10197 >=90% coverage seal.

Run as an in-region CPU job: ``python -m experiments.evaluation.configs.launch28.genomeqa_partial``.
"""

import json

from evalrecords.rollout_results import SCORED_OUTCOMES, benchmark_scores, terminal_attempts
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

RESULTS = (
    "s3://marin-us-east-02a/marin/evals/"
    "policy-marin-2026-12-10-mochi-rl-loop-judge-treatment-step50-genomeqa-"
    "893a0fa7293286dced044bbc811cc8af-9a1d22952b8a-a1/results"
)
DECLARED_TRIALS = 5200
SEAL_THRESHOLD = 4680


def main() -> None:
    configure_coreweave_s3()
    reader = ReadView(RESULTS)
    attempts = terminal_attempts(reader)
    scored = sum(1 for row in attempts.values() if row.get("outcome") in SCORED_OUTCOMES)
    print(
        json.dumps(
            {
                "attempts": len(attempts),
                "scored": scored,
                "declared": DECLARED_TRIALS,
                "fraction": scored / DECLARED_TRIALS,
                "threshold": SEAL_THRESHOLD,
                "ready": scored >= SEAL_THRESHOLD,
            }
        ),
        flush=True,
    )
    scores = benchmark_scores(reader)
    for name, score in scores.items():
        print(
            json.dumps(
                {
                    "benchmark": name,
                    "metrics": score.metrics,
                    "coverage": json.loads(score.coverage.model_dump_json()),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
