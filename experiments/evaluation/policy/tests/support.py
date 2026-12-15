# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for eval policy tests using real records and FineStore archives."""

import json
from dataclasses import replace
from pathlib import Path

from evalrecords.policy_runs import PolicyRunId
from evalrecords.records import (
    EvalRunRecord,
    EvaluationOverrides,
    EvaluationSelection,
    HardwareRef,
    PromptFormat,
    Provenance,
    RunStatus,
    ServingParams,
    write_record,
)
from evalrecords.rollout_attempts import ATTEMPTS_TABLE, RUN_OBJECT, Attempt, AttemptPhase
from finestore.eval import (
    ARCHIVE_SAMPLES_TABLE,
    SAMPLES_MERGE_KEY,
    EvalSample,
    Grading,
    SampleKind,
    sample_to_archive_row,
    samples_schema,
)
from finestore.schema import arrow_schema
from finestore.store import DataStore
from marin.execution.step_status import StatusFile
from rigging.filesystem.step_status import STATUS_SUCCESS
from rigging.filesystem.storage_path import prefix_join
from taskcompendium.evaluation.selection import SELECTIONS_TABLE, Selection, SelectionStatus

from experiments.evaluation.curated import selection_dataset
from experiments.evaluation.policy.identity import CheckoutState, PlannedEvaluation
from experiments.evaluation.policy.plan import plan_evaluations, select_evaluations
from experiments.evaluation.policy.schema import Policy
from experiments.evaluation.policy.versions import POLICIES

POLICY = POLICIES["marin-2026-11-20-trial"]
QWEN_NAME = "qwen3.6-35b-a3b"
EVALUATIONS = {evaluation.name: evaluation for evaluation in POLICY.evaluations}
HEAD_SHA = "0123456789abcdef" * 2 + "01234567"
OLD_SHA = "fedcba9876543210" * 2 + "fedcba98"
HEAD_CHECKOUT = CheckoutState(commit=HEAD_SHA)
OLD_CHECKOUT = CheckoutState(commit=OLD_SHA)


def with_run_overrides(evaluation: EvaluationSelection, **updates: object) -> EvaluationSelection:
    run = EvaluationOverrides.model_validate({**evaluation.run.model_dump(), **updates})
    return evaluation.model_copy(update={"run": run})


def plan_for(
    model,
    names: set[str],
    *,
    records_prefix: str,
    limit: int | None = None,
    policy: Policy = POLICY,
    baseline: bool = True,
) -> dict[str, PlannedEvaluation]:
    selected = select_evaluations(policy, model, baseline=baseline, names=names)
    return {item.name: item for item in plan_evaluations(policy, selected, limit=limit, records_prefix=records_prefix)}


def write_policy_record(
    planned: PlannedEvaluation,
    *,
    policy: Policy = POLICY,
    checkout: CheckoutState = HEAD_CHECKOUT,
    attempt: int = 1,
    status: RunStatus = RunStatus.SUCCEEDED,
    step_succeeded: bool = True,
    created_at: str = "2026-12-01T00:00:00+00:00",
    results_path: str | None = None,
    git_dirty: bool | None = None,
    served_window: int | None = None,
) -> EvalRunRecord:
    """Write a real EvalRunRecord and optional StepStatus marker under ``planned.records_prefix``."""
    window = planned.model.serve.max_model_len if served_window is None else served_window
    run_id = PolicyRunId.make(
        version=policy.version,
        model=planned.model.name,
        evaluation=planned.name,
        inputs_digest=planned.inputs_digest,
        commit=checkout.commit,
        dirty_tree=checkout.dirty_tree,
        attempt=attempt,
    ).format()
    record = EvalRunRecord(
        run_id=run_id,
        group_id=f"group-{checkout.short_commit}-a{attempt}",
        created_at=created_at,
        user="test",
        version=policy.version,
        model=planned.model_ref,
        eval=planned.eval_ref,
        hardware=HardwareRef(platform="gpu", accelerator="H100x4", region_or_cluster="cw-us-east-02a"),
        status=status,
        serving=ServingParams(max_model_len=window, effective=window is not None),
        error=None if status is RunStatus.SUCCEEDED else "boom",
        results_path=results_path or prefix_join(planned.records_prefix, f"{run_id}/results"),
        metrics={},
        canonical_metrics={},
        coverage={},
        jobs={},
        log_tails={},
        provenance=Provenance(
            git_sha=checkout.commit,
            git_dirty=checkout.dirty if git_dirty is None else git_dirty,
            eval_runtime=planned.eval_runtime,
            launch_host="test-host",
        ),
    )
    write_record(record, planned.records_prefix)
    if step_succeeded and status is RunStatus.SUCCEEDED:
        StatusFile(prefix_join(planned.records_prefix, run_id), "test").write_status(STATUS_SUCCESS)
    return record


def write_archive(
    path: str | Path,
    evaluation: EvaluationSelection,
    *,
    context_window: int,
    items: int = 4,
    excluded: int = 0,
    total_rows: int | None = None,
    trials: int | None = None,
    stop_reasons: tuple[str | None, ...] | None = None,
    outcomes: tuple[str, ...] | None = None,
    prompt_format: PromptFormat = PromptFormat.CHAT,
) -> None:
    """Write a minimal valid FineStore evaluation archive that ``score_curated_record`` can reduce."""
    dataset_recipe = selection_dataset(evaluation, prompt_format)
    protocol = dataset_recipe.protocol
    trial_count = protocol.trials.count if trials is None else trials
    total = items + excluded if total_rows is None else total_rows
    with DataStore.open(str(path)) as store:
        store.table(
            ATTEMPTS_TABLE,
            schema=arrow_schema(Attempt),
            primary_key=("dataset", "source_row", "trial", "retry", "phase"),
            schema_version=1,
        )
        store.table(
            SELECTIONS_TABLE,
            schema=arrow_schema(Selection),
            primary_key=("dataset", "source_row"),
            schema_version=1,
        )
        store.table(
            ARCHIVE_SAMPLES_TABLE,
            schema=samples_schema(),
            primary_key=SAMPLES_MERGE_KEY,
            schema_version=1,
        )
        with store.transaction() as tx:
            attempt_index = 0
            for index in range(items):
                row = f"row:{index}"
                tx.table(SELECTIONS_TABLE).add(
                    Selection(
                        dataset="d",
                        source_row=row,
                        source_ordinal=index,
                        status=SelectionStatus.SELECTED,
                        reason=None,
                        rank=index,
                        context_window=context_window,
                        max_tokens=1000,
                        prompt_tokens=10,
                        reference_tokens=None,
                    ).model_dump(mode="json")
                )
                for trial in range(trial_count):
                    reason = (
                        stop_reasons[attempt_index]
                        if stop_reasons is not None and attempt_index < len(stop_reasons)
                        else "stop"
                    )
                    outcome = (
                        outcomes[attempt_index] if outcomes is not None and attempt_index < len(outcomes) else "graded"
                    )
                    attempt_index += 1
                    tx.table(ATTEMPTS_TABLE).add(
                        Attempt(
                            dataset="d",
                            task_id=f"t{index}",
                            source_row=row,
                            trial=trial,
                            retry=0,
                            phase=AttemptPhase.FINISHED,
                            seed=None,
                            outcome=outcome,
                            error=None,
                            result_blob=None,
                            prompt_tokens=10,
                            completion_tokens=20,
                            stop_reason=reason,
                        ).model_dump(mode="json")
                    )
                    if outcome == "graded":
                        tx.table(ARCHIVE_SAMPLES_TABLE).add(
                            sample_to_archive_row(
                                EvalSample(
                                    task=protocol.benchmark,
                                    doc_id=f"t{index}",
                                    kind=SampleKind.GENERATION,
                                    metrics={protocol.primary_metric: 1.0},
                                    grading=Grading(method="test", score=1.0, detail='{"detail": {}}'),
                                ),
                                trial_id=f"d/{trial}/0",
                            )
                        )
            for index in range(items, items + excluded):
                tx.table(SELECTIONS_TABLE).add(
                    Selection(
                        dataset="d",
                        source_row=f"row:{index}",
                        source_ordinal=index,
                        status=SelectionStatus.EXCLUDED,
                        reason="context_window",
                        rank=None,
                        context_window=context_window,
                        max_tokens=None,
                        prompt_tokens=None,
                        reference_tokens=None,
                    ).model_dump(mode="json")
                )
            run_descriptor = {
                "config": {"model": {"context_window": context_window}},
                "datasets": [
                    {
                        "dataset": "d",
                        "manifest": {
                            "rows": total,
                            "source_dataset": "test/ds",
                            "source_revision": "rev1",
                            "protocol_name": dataset_recipe.protocol_name,
                        },
                        "protocol": protocol.model_dump(mode="json"),
                    }
                ],
            }
            tx.write_object(RUN_OBJECT, json.dumps(run_descriptor).encode())


def model_with_window(model, window: int):
    return replace(model, serve=replace(model.serve, max_model_len=window, auto_overrides=False))
