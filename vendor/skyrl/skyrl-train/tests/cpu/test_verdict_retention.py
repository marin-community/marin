# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verdict-only retention: every attempt keeps a verdict and failure record even when
its content loses the sampling roll."""

import gzip
import json
import zipfile

from rigging.task_errors import ErrorCategory, ErrorIdentity, RetryDisposition
from skyrl_gym.verification import VerificationResult
from skyrl_train.task_errors import EXCEPTION_CAUSE_KEY, TASK_MACHINE_ERROR
from skyrl_train.task_inputs import TrajectoryMetadata
from skyrl_train.trajectory_runners.trajectory_retention import TrajectorySink, execute_publication
from skyrl_train.trajectory_runners.trajectory_retention_config import parse_trajectory_retention_config
from skyrl_train.trajectory_runners.trajectory_retention_publisher import InlineTrajectoryPublisher
from skyrl_train.trajectory_runners.types import BatchMetadata, ERROR_IDENTITIES_KEY, PreferenceRequestBatch, TrajectoryID


def _config(tmp_path) -> dict:
    return {
        "enabled": True, "required": True, "output_path": str(tmp_path), "run_id": "micro210-test",
        "phases": ["train"], "sample_fraction": 0, "eval_sample_fraction": None,
        "sample_count_per_step": 0, "always_retain_failures": False,
        "always_retain_non_terminating": False, "always_retain_loops": False,
        "max_bytes_per_step": None, "max_bytes_per_run": None, "model_checkpoint_step": 20,
    }


def _request(index: int = 0) -> PreferenceRequestBatch:
    return PreferenceRequestBatch(
        prompts=([{"role": "user", "content": "question"}],), preferences=({},),
        metadata=(TrajectoryMetadata("task", "test"),), trajectory_ids=(TrajectoryID("task", index),),
        batch_metadata=BatchMetadata(1, "train"),
    )


def _output(failure: ErrorIdentity) -> dict:
    return {
        "prompt_token_ids": [[1]], "response_ids": [[2]], "loss_masks": [[1]],
        "rewards": [0.0], "stop_reasons": ["error"],
        "exception_types": [TASK_MACHINE_ERROR], "error_treatments": [None], "server_errors": [None],
        ERROR_IDENTITIES_KEY: [failure],
        "verification_results": [
            VerificationResult.error(
                "Rollout execution failed",
                failure="execution",
                diagnostics={"stderr": "skopeo: executable file not found", "exit_code": 1},
            )
        ],
    }


def _machine_failure() -> ErrorIdentity:
    return ErrorIdentity(
        exception_type=TASK_MACHINE_ERROR,
        category=ErrorCategory.INFRASTRUCTURE,
        cause_type="FileNotFoundError",
        operation="run",
        provider_status_code=None,
        retry_disposition=RetryDisposition.PERMANENT,
        diagnostics={EXCEPTION_CAUSE_KEY: "FileNotFoundError: skopeo: executable file not found in $PATH"},
    )


def test_failed_attempt_losing_the_sampling_roll_keeps_a_verdict_only_record(tmp_path):
    config = parse_trajectory_retention_config(_config(tmp_path))
    sink = TrajectorySink(config, None, InlineTrajectoryPublisher(execute_publication))
    sink.bind_runner("test")
    sink.retain(_request(), _output(_machine_failure()))
    sink.close()
    (archive_path,) = tmp_path.rglob("*.zip")
    with zipfile.ZipFile(archive_path) as archive:
        records = [json.loads(gzip.decompress(archive.read(name))) for name in archive.namelist() if name.endswith(".json.gz")]
    (record,) = records
    assert record["verdict_only"] is True
    # No content survives; the verdict and failure identity do.
    assert record["prompt"]["messages"] is None
    assert record["response"]["token_ids"] == []
    assert record["response"]["text"] is None
    assert record["disposition"]["exception_type"] == TASK_MACHINE_ERROR
    assert record["disposition"]["failure_diagnostics"][EXCEPTION_CAUSE_KEY] == "FileNotFoundError: skopeo: executable file not found in $PATH"
    verification = record["verification_result"]
    assert verification["status"] == "error"
    assert verification["failure"] == "execution"
    assert verification["diagnostics"]["exit_code"] == 1
    assert verification["diagnostics"]["stderr"] == "skopeo: executable file not found"


def test_passing_attempt_losing_the_sampling_roll_keeps_its_verdict(tmp_path):
    """A passing row with no content selection still records its verdict — the 100%-verdict rule."""
    config = parse_trajectory_retention_config(_config(tmp_path))
    output = {
        "prompt_token_ids": [[1]], "response_ids": [[2]], "loss_masks": [[1]],
        "rewards": [1.0], "stop_reasons": ["stop"],
        "verification_results": [
            VerificationResult.verified(1.0, passed=True, detail={"reason": "correct"}, diagnostics={"stdout": "1.0\n"})
        ],
        "reasoning_span_token_penalties": [-0.25],
    }
    sink = TrajectorySink(config, None, InlineTrajectoryPublisher(execute_publication))
    sink.bind_runner("test")
    sink.retain(_request(), output)
    sink.close()
    (archive_path,) = tmp_path.rglob("*.zip")
    with zipfile.ZipFile(archive_path) as archive:
        records = [json.loads(gzip.decompress(archive.read(name))) for name in archive.namelist() if name.endswith(".json.gz")]
    (record,) = records
    assert record["verdict_only"] is True
    assert record["verification_result"]["status"] == "verified"
    assert record["verification_result"]["passed"] is True
    assert record["verification_result"]["detail"] == {"reason": "correct"}
    assert record["reward"]["outcome"] == 1.0
    # The marker-token charge leaves the shaped scalar untouched; the record must
    # still let a reader reconcile the stored shaped reward with the trained reward.
    assert record["reward"]["reasoning_span_token_penalty"] == -0.25


def test_selected_attempts_keep_content_and_unselected_ones_keep_verdicts(tmp_path):
    """Content-selected records are full; only unselected rows fall back to verdict-only."""
    config = parse_trajectory_retention_config({
        **_config(tmp_path), "sample_count_per_step": 1, "always_retain_failures": True,
    })
    failure = _machine_failure()
    passing = {
        "prompt_token_ids": [[1]], "response_ids": [[2]], "loss_masks": [[1]],
        "rewards": [1.0], "stop_reasons": ["stop"],
        "verification_results": [VerificationResult.verified(1.0, passed=True)],
    }
    passing_sibling = {
        "prompt_token_ids": [[1]], "response_ids": [[2]], "loss_masks": [[1]],
        "rewards": [1.0], "stop_reasons": ["stop"],
        "verification_results": [VerificationResult.verified(1.0, passed=True)],
    }
    failing = {
        "prompt_token_ids": [[1]], "response_ids": [[2]], "loss_masks": [[1]],
        "rewards": [0.0], "stop_reasons": ["error"],
        "exception_types": [TASK_MACHINE_ERROR], "error_treatments": [None], "server_errors": [None],
        ERROR_IDENTITIES_KEY: [failure],
        "verification_results": [VerificationResult.error("Rollout execution failed")],
    }
    sink = TrajectorySink(config, None, InlineTrajectoryPublisher(execute_publication))
    sink.bind_runner("test")
    for index, output in enumerate((passing, passing_sibling, failing)):
        sink.retain(
            PreferenceRequestBatch(
                prompts=([{"role": "user", "content": "question"}],),
                preferences=({},),
                metadata=(TrajectoryMetadata("task", "test"),),
                trajectory_ids=(TrajectoryID("task", index),),
                batch_metadata=BatchMetadata(1, "train"),
            ),
            output,
        )
    sink.close()
    records = []
    for archive_path in tmp_path.rglob("*.zip"):
        with zipfile.ZipFile(archive_path) as archive:
            records.extend(
                json.loads(gzip.decompress(archive.read(name)))
                for name in archive.namelist()
                if name.endswith(".json.gz")
            )
    assert {record["verdict_only"] for record in records} == {True, False}
    assert sum(record["verdict_only"] for record in records) == 1
    content = next(record for record in records if not record["verdict_only"])
    assert content["response"]["token_ids"] == [2]
    slim = next(record for record in records if record["verdict_only"])
    assert slim["response"]["token_ids"] == []
