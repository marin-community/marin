# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The worker submission forwards every secret the stages resolve, env-or-GSM.

The controls' eval-account key must reach the worker even when the host
environment does not carry it: the worker's ADC-less GSM path cannot resolve
Application Default Credentials, so the submission forwards the GSM spec the
same way it forwards the registry credential.
"""

from experiments.post_training.task_curation.acceptance_controls import EVAL_KEY_SPEC
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig, IngestMode
from experiments.post_training.task_curation.ingest_stages.submission import worker_command
from experiments.post_training.task_curation.ingest_stages.worker import WorkerPhase


def _execution_stub() -> IngestExecution:
    policy = IngestConfig(
        source_id="Test:fixture-source",
        upstream={"repository": "test/dataset", "revision": "a" * 40, "path": "data"},
        intended_use=["train"],
        converter_module="experiments.post_training.task_curation.datasets.harbor_cohort.repair",
        cluster="cw-us-east-02a",
        mode=IngestMode.REPAIR,
    )
    return IngestExecution(
        policy=policy,
        source_revision="b" * 40,
        artifact_version="v1",
        artifact_root="s3://stub/root",
        worker_argv=("worker",),
        initial_artifacts={},
    )


def _command(secret_names):
    return worker_command(_execution_stub(), WorkerPhase.PREPARE, "converter_dir", secret_names)


def _secret_args(command: list[str]) -> list[tuple[str, str]]:
    pairs = []
    for index, arg in enumerate(command):
        if arg == "--secret":
            pairs.append((command[index + 1], command[index + 2]))
    return pairs


def test_the_eval_account_key_rides_as_a_gsm_spec_when_the_host_env_lacks_it():
    command = _command(tuple(name for name in ("HF_TOKEN",) if name))
    assert ("DAYTONA_EVAL_API_KEY", EVAL_KEY_SPEC) in _secret_args(command)
    assert ("DAYTONA_EVAL_API_KEY", "env:DAYTONA_EVAL_API_KEY") not in _secret_args(command)


def test_host_env_secrets_ride_by_name_and_the_gsm_spec_is_not_duplicated(monkeypatch):
    monkeypatch.setenv("DAYTONA_EVAL_API_KEY", "eval-key")
    command = _command(("DAYTONA_EVAL_API_KEY",))
    pairs = _secret_args(command)
    assert ("DAYTONA_EVAL_API_KEY", "env:DAYTONA_EVAL_API_KEY") in pairs
    assert ("DAYTONA_EVAL_API_KEY", EVAL_KEY_SPEC) not in pairs
    assert sum(name == "DAYTONA_EVAL_API_KEY" for name, _ in pairs) == 1


def test_the_registry_credential_gsm_fallback_is_untouched():
    command = _command(())
    assert (
        "TASKFORGE_REGISTRY_CREDENTIAL",
        "gcp-secret://projects/hai-gcp-models/secrets/capability-registry-publisher/versions/1",
    ) in _secret_args(command)
