# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reading per-item attempts from a curated evaluation archive for a paired comparison of two runs."""

import json
import math
from pathlib import Path

import pytest
from evalrecords.eval_stats import ItemAttempts, imbens_manski_critical, paired_difference_interval
from evalrecords.rollout_attempts import ATTEMPTS_TABLE, RUN_OBJECT, Attempt
from evalrecords.rollout_results import benchmark_scores, item_attempts
from finestore.eval import (
    ARCHIVE_SAMPLES_TABLE,
    EvalSample,
    EvaluationStore,
    Grading,
    SampleKind,
    sample_to_archive_row,
)
from finestore.reader import ReadView
from finestore.schema import arrow_schema
from finestore.store import DataStore
from taskcompendium.evaluation.selection import SELECTIONS_TABLE, Selection
from taskcompendium.evaluation.spec import EvaluationProtocol, Metric, Sampling, SummaryKind, TrialPolicy
from taskcompendium.grading_result import Outcome

# One attempt: source row, trial, retry, outcome, and the accuracy it scored. An outcome of None
# leaves the attempt started and never finished.
type Observation = tuple[str, int, int, Outcome | None, float | None]


def _write_archive(
    root: Path,
    trials: int,
    datasets: dict[str, list[Observation]],
    excluded: frozenset[str] = frozenset(),
    summary: SummaryKind = SummaryKind.MEAN,
    weights: dict[str, float] | None = None,
) -> ReadView:
    """Write a curated archive of the benchmark "colors", one dataset snapshot per key of ``datasets``.

    Every observed source row is selected unless it is in ``excluded``. Source row ``rows:N`` holds task
    ``task-N``, as the driver keys attempts by task id and source row separately. ``weights`` gives a
    source row's accuracy weight in its grading detail; a row without one records no accuracy weight,
    which a weighted-mean summary reads as 1.
    """
    protocol = EvaluationProtocol(
        benchmark="colors",
        version="1",
        operation="chat_generation",
        sampling=Sampling(temperature=0, top_p=None, top_k=None, max_tokens=16, stop=(), chat_template_kwargs={}),
        likelihood_metrics=(),
        trials=TrialPolicy(count=trials, seed=0),
        metrics=(Metric(name="accuracy", kind="binary", higher_is_better=True),),
        primary_metric="accuracy",
        num_fewshot=None,
        summary=summary,
        expected_population=8,
    )
    with DataStore.open(str(root)) as store:
        EvaluationStore(store)
        store.table(
            ATTEMPTS_TABLE,
            schema=arrow_schema(Attempt),
            primary_key=("dataset", "source_row", "trial", "retry", "phase"),
            schema_version=1,
        )
        store.table(
            SELECTIONS_TABLE, schema=arrow_schema(Selection), primary_key=("dataset", "source_row"), schema_version=1
        )
        with store.transaction() as transaction:
            transaction.write_object(
                RUN_OBJECT,
                json.dumps(
                    {
                        "datasets": [
                            {
                                "dataset": dataset,
                                "protocol": protocol.model_dump(mode="json"),
                                "manifest": {"rows": 8, "source_dataset": "colors", "source_revision": "1"},
                            }
                            for dataset in datasets
                        ]
                    }
                ).encode(),
            )
            for dataset, observations in datasets.items():
                for ordinal, source_row in enumerate(sorted({observation[0] for observation in observations})):
                    transaction.table(SELECTIONS_TABLE).add(
                        Selection(
                            dataset=dataset,
                            source_row=source_row,
                            source_ordinal=ordinal,
                            status="excluded" if source_row in excluded else "selected",
                            reason=None,
                            rank=ordinal,
                            context_window=1024,
                            max_tokens=16,
                            prompt_tokens=1,
                            reference_tokens=None,
                        ).model_dump(mode="json")
                    )
                for source_row, trial, retry, outcome, score in observations:
                    task_id = source_row.replace("rows:", "task-")
                    attempt = Attempt(
                        dataset=dataset,
                        task_id=task_id,
                        source_row=source_row,
                        trial=trial,
                        retry=retry,
                        phase="started" if outcome is None else "finished",
                        seed=0,
                        outcome=outcome,
                        error=None,
                        result_blob="evidence",
                        prompt_tokens=1,
                        completion_tokens=1,
                    )
                    transaction.table(ATTEMPTS_TABLE).add(attempt.model_dump(mode="json"))
                    if outcome is None:
                        continue
                    row_weights = {"accuracy": weights[source_row]} if weights and source_row in weights else {}
                    sample = EvalSample(
                        task="colors",
                        doc_id=task_id,
                        kind=SampleKind.GENERATION,
                        output="red",
                        metrics={} if score is None else {"accuracy": score},
                        grading=Grading(
                            method="fixture",
                            metric="accuracy",
                            score=score,
                            detail=json.dumps({"detail": {"metric_weights": row_weights}}),
                        ),
                    )
                    transaction.table(ARCHIVE_SAMPLES_TABLE).add(
                        sample_to_archive_row(sample, trial_id=f"{dataset}/{trial}/{retry}")
                    )
    return ReadView(str(root))


def test_item_attempts_pair_two_archives_by_source_row_across_copies_of_one_corpus(tmp_path):
    """Two runs of four selected rows with two trials each, from two physical copies of one corpus.

    Run a: rows:1 trial 0 failed and passed on retry, and the latest finished attempt counts; rows:2
    trial 1 hit an infrastructure error, so that trial is ungraded and the item lies in [0.5, 1].
    Run b: rows:3 trial 1 was graded without a primary value, so it is ungraded, and a retry of rows:0
    trial 1 started and never finished, so its finished first attempt counts. The excluded rows:4 is
    not an item. Item differences (low, high): rows:0 (0.5, 0.5), rows:1 (0.5, 0.5), rows:2 (0, 0.5),
    rows:3 (-0.5, 0). The bounds' means are 0.125 and 0.375 with sample variances 0.6875 / 3 and
    0.1875 / 3 over four items.
    """
    graded = Outcome.GRADED
    a = _write_archive(
        tmp_path / "a",
        2,
        {
            "colors@copy-a": [
                ("rows:0", 0, 0, graded, 1.0),
                ("rows:0", 1, 0, graded, 1.0),
                ("rows:1", 0, 0, graded, 0.0),
                ("rows:1", 0, 1, graded, 1.0),
                ("rows:1", 1, 0, graded, 0.0),
                ("rows:2", 0, 0, graded, 1.0),
                ("rows:2", 1, 0, Outcome.INFRA_ERROR, None),
                ("rows:3", 0, 0, graded, 0.0),
                ("rows:3", 1, 0, graded, 0.0),
                ("rows:4", 0, 0, graded, 1.0),
            ]
        },
        excluded=frozenset({"rows:4"}),
    )
    b = _write_archive(
        tmp_path / "b",
        2,
        {
            "colors@copy-b": [
                ("rows:0", 0, 0, graded, 1.0),
                ("rows:0", 1, 0, graded, 0.0),
                ("rows:0", 1, 1, None, None),
                ("rows:1", 0, 0, graded, 0.0),
                ("rows:1", 1, 0, graded, 0.0),
                ("rows:2", 0, 0, graded, 1.0),
                ("rows:2", 1, 0, graded, 0.0),
                ("rows:3", 0, 0, graded, 0.0),
                ("rows:3", 1, 0, graded, None),
            ]
        },
    )

    items_a, items_b = item_attempts(a), item_attempts(b)
    interval = paired_difference_interval(items_a, items_b)

    assert items_a == {
        "colors": {
            "rows:0": ItemAttempts((1.0, 1.0), 2),
            "rows:1": ItemAttempts((1.0, 0.0), 2),
            "rows:2": ItemAttempts((1.0,), 2),
            "rows:3": ItemAttempts((0.0, 0.0), 2),
        }
    }
    assert items_b["colors"]["rows:0"] == ItemAttempts((1.0, 0.0), 2)
    assert items_b["colors"]["rows:3"] == ItemAttempts((0.0,), 2)
    sigma_low, sigma_high = math.sqrt(0.6875 / 3 / 4), math.sqrt(0.1875 / 3 / 4)
    critical = imbens_manski_critical(0.25, sigma_low)
    assert interval.low == pytest.approx(0.125 - critical * sigma_low)
    assert interval.high == pytest.approx(0.375 + critical * sigma_high)


def test_item_attempts_counts_a_trial_that_never_finished_as_ungraded(tmp_path):
    """rows:0 trial 1 started and never finished, so rows:0 still sets out to grade two trials and lies
    in [0.5, 1]."""
    archive = _write_archive(
        tmp_path / "archive",
        2,
        {
            "colors@copy-a": [
                ("rows:0", 0, 0, Outcome.GRADED, 1.0),
                ("rows:0", 1, 0, None, None),
                ("rows:1", 0, 0, Outcome.GRADED, 0.0),
                ("rows:1", 1, 0, Outcome.GRADED, 1.0),
            ]
        },
    )

    assert item_attempts(archive) == {
        "colors": {"rows:0": ItemAttempts((1.0,), 2), "rows:1": ItemAttempts((0.0, 1.0), 2)}
    }


def test_item_attempts_refuses_a_source_row_selected_in_two_datasets_of_one_benchmark(tmp_path):
    """Pairing by source row would merge two different tasks into one item."""
    archive = _write_archive(
        tmp_path / "archive",
        1,
        {
            "colors@shard-0": [("rows:0", 0, 0, Outcome.GRADED, 1.0), ("rows:1", 0, 0, Outcome.GRADED, 0.0)],
            "colors@shard-1": [("rows:0", 0, 0, Outcome.GRADED, 0.0)],
        },
    )

    with pytest.raises(ValueError, match="source row rows:0 in two datasets"):
        item_attempts(archive)


def test_item_attempts_refuses_a_weighted_mean_only_when_item_weights_differ(tmp_path):
    """Weights 1 and 3 score (1.0 * 1 + 0.0 * 3) / 4 = 0.25, where equally weighted items give 0.5; equal
    weights, as instruction following gives its prompt-level metric, leave the item mean equal to the score."""
    observations = {"colors@copy-a": [("rows:0", 0, 0, Outcome.GRADED, 1.0), ("rows:1", 0, 0, Outcome.GRADED, 0.0)]}
    unequal = _write_archive(
        tmp_path / "unequal", 1, observations, summary=SummaryKind.WEIGHTED_MEAN, weights={"rows:1": 3.0}
    )
    equal = _write_archive(tmp_path / "equal", 1, observations, summary=SummaryKind.WEIGHTED_MEAN)

    assert benchmark_scores(unequal)["colors"].metrics["accuracy"] == pytest.approx(0.25)
    with pytest.raises(ValueError, match="weighted mean"):
        item_attempts(unequal)
    assert item_attempts(equal) == {"colors": {"rows:0": ItemAttempts((1.0,), 1), "rows:1": ItemAttempts((0.0,), 1)}}


def test_item_attempts_refuses_a_weighted_mean_with_an_ungraded_attempt(tmp_path):
    """Only a grade records an attempt's weight. If rows:1 weighs 3 and failed on infrastructure, the graded
    weights look equal, yet equally weighted bounds would give rows:1 half of the benchmark, not three quarters."""
    archive = _write_archive(
        tmp_path / "archive",
        1,
        {"colors@copy-a": [("rows:0", 0, 0, Outcome.GRADED, 1.0), ("rows:1", 0, 0, Outcome.INFRA_ERROR, None)]},
        summary=SummaryKind.WEIGHTED_MEAN,
        weights={"rows:1": 3.0},
    )

    with pytest.raises(ValueError, match="ungraded attempt"):
        item_attempts(archive)
