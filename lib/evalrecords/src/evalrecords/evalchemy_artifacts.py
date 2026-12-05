# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read Evalchemy result documents and identify harness scratch artifacts."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from finestore.reader import ReadView

# A ``tempfile.mkdtemp`` directory name that ended up inside a results tree. See
# :func:`is_scratch_artifact`.
_SCRATCH_SEGMENT = re.compile(r"(?:^|/)tmp[a-z0-9_]{6,}/")
EVALCHEMY_RESULTS_TABLE = "evalchemy_results"


def is_scratch_artifact(relative_path: str) -> bool:
    """Whether an artifact under a run came from the harness's scratch directory.

    evalchemy runs the harness in a ``tempfile`` working directory and copies the tree into the
    results path, so a retried evaluation leaves a second complete tree under a ``tmp<random>/``
    segment. The canonical copy produced the metrics on the run's record. The scratch copy may have
    different loglikelihoods, so it is excluded from metric reads.
    """
    return _SCRATCH_SEGMENT.search(relative_path) is not None


def _has_partial_evalchemy_scores(document: dict) -> bool:
    results = document.get("results", {})
    outcomes = document.get("task_outcomes", {})
    if not results or not outcomes:
        return False
    for task, outcome in outcomes.items():
        if not results.get(task) or not outcome.get("scored_count", 0):
            return False
        if outcome.get("status") == "succeeded":
            continue
        if outcome.get("failure", {}).get("category") not in {"model_transport", "AgentTimeoutError"}:
            return False
    return True


def read_evalchemy_results(out_path: str, *, expected_prefixes: Sequence[str] = ()) -> dict[str, dict]:
    """Read evaluator-owned result documents keyed by their task-config prefix."""
    rows = list(ReadView(out_path).iter_rows(EVALCHEMY_RESULTS_TABLE))
    if not rows:
        raise FileNotFoundError(f"archive at {out_path!r} contains no Evalchemy results table rows")
    missing = sorted(set(expected_prefixes) - {row["source_prefix"] for row in rows})
    if missing:
        raise FileNotFoundError(f"archive at {out_path!r} contains no Evalchemy results for {missing}")
    documents = {row["source_prefix"]: json.loads(row["document"]) for row in rows}
    # A completion flag also reflects dropped requests. Valid partial aggregates must reach the
    # sample coverage checks rather than being rejected as if no scoring happened.
    unscored = sorted(
        row["source_prefix"]
        for row in rows
        if not row["scored"] and not _has_partial_evalchemy_scores(documents[row["source_prefix"]])
    )
    if unscored:
        raise ValueError(f"Evalchemy recorded unscored results for {unscored} in {out_path!r}")
    return documents
