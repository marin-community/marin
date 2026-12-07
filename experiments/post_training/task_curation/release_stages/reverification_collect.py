# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind fresh physical-control artifacts with the maintained qualification collectors."""

import json
from pathlib import Path

from finestore.rl.curation import ContentEvidenceReference
from taskcompendium.models import ExecutionRequirements
from taskcompendium.pipeline.oracle_filter import NativeOracleSuccessPolicy, NativeVerifierGrade

from experiments.post_training.task_curation.negative_controls import negative_control_from_archive
from experiments.post_training.task_curation.oracle_filter import receipt_from_trial
from experiments.post_training.task_curation.release_stages.reverification import TaskProbe


def collect_controls(packet: dict, physical: dict, archive: ContentEvidenceReference) -> TaskProbe:
    """Use actual scored outcomes; a provider failure cannot become a source failure."""
    if physical["state"] != "executed":
        return TaskProbe(task_id=packet["task_id"], state="unavailable", outcome=None, detail=physical["detail"])
    path = Path(physical["oracle_result"])
    native_grade = physical["oracle_native_grade"]
    oracle = receipt_from_trial(
        path,
        json.loads(path.read_text()),
        physical["task_checksum"],
        NativeVerifierGrade.model_validate(native_grade) if native_grade is not None else None,
    )
    negative = negative_control_from_archive(
        archive,
        "negative-arm/negative-control.json",
        source_task_sha256=packet["task_sha256"],
        source_task_checksum=physical["source_task_checksum"],
        execution_requirements=ExecutionRequirements.model_validate(packet["execution_requirements"]),
    )
    observations = {
        "oracle": oracle.model_dump(mode="json"),
        "negative_control": negative.model_dump(mode="json"),
        "compiled_task_sha256": packet["task_sha256"],
    }
    if not oracle.scored or not negative.conclusive or not negative.trial.graded:
        return TaskProbe(
            task_id=packet["task_id"],
            state="unavailable",
            outcome=None,
            observations=observations,
            detail="The physical oracle/noop pair does not contain two conclusive graded outcomes",
        )
    policy = packet["native_success_policy"]
    policy = NativeOracleSuccessPolicy.model_validate(policy) if policy is not None else None
    passed = policy.passes(oracle, physical["task_checksum"]) if policy else oracle.passed(physical["task_checksum"])
    unsolved = not negative.passed(policy)
    return TaskProbe(
        task_id=packet["task_id"],
        state="passed" if passed and unsolved else "failed",
        outcome={
            "oracle": oracle.result["verifier_result"]["rewards"],
            "noop": negative.trial.result["verifier_result"]["rewards"],
        },
        observations=observations,
    )
