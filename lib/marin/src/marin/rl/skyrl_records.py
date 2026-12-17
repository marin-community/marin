# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Readers for native launch files and FineStore attempt records."""

from typing import Any, TypedDict, TypeGuard, cast

import yaml
from finestore.rl.run_records import (
    AttemptRecord,
    LaunchReceipt,
    RunIndexIdentity,
    read_attempt,
    read_attempts,
)
from pydantic import AliasPath, BaseModel, ConfigDict, Field, ValidationError
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import prefix_join
from rigging.redaction import redact_value

RESOLVED_LAUNCH_FILENAME = "resolved-launch.yaml"
TERMINAL_RECEIPT_FILENAME = "terminal.json"
EXPORTS_SUBDIRECTORY = "exports"


class RecordedSource(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    uri: str
    identity: str
    local_path: str
    relative_path: str


class RecordedEvaluationProfile(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    sampling_params: dict[str, Any]
    n_samples_per_prompt: int
    max_generate_length: int = Field(validation_alias=AliasPath("sampling_params", "max_generate_length"))


class RecordedCallback(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    type: str
    eval_before_train: bool | None = None
    eval_steps: int | None = None
    additional_evaluations: dict[str, RecordedEvaluationProfile] | None = None


class RecordedEngine(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    backend: str
    model_dtype: str
    vllm_attention_backend: str | None
    enable_prefix_caching: bool
    max_num_seqs: int
    max_num_batched_tokens: int | None
    enable_chunked_prefill: bool | None
    enforce_eager: bool
    engine_init_kwargs: dict[str, Any]


class RecordedLaunch(BaseModel):
    """Fields consumed by native attempt, evaluation and progress readers."""

    model_config = ConfigDict(extra="ignore", strict=True)
    run_id: str = Field(validation_alias=AliasPath("run", "id"))
    attempt_id: str = Field(validation_alias=AliasPath("run", "attempt_id"))
    run_mode: str = Field(validation_alias=AliasPath("run", "mode"))
    model_name: str | None = Field(default=None, validation_alias=AliasPath("run", "model"))
    coordinator_iris_job_id: str | None = Field(validation_alias=AliasPath("run", "coordinator_iris_job_id"))
    export_root: str = Field(validation_alias=AliasPath("artifacts", "export_root"))
    cluster: str = Field(validation_alias=AliasPath("iris", "cluster"))
    wandb_entity: str | None = Field(validation_alias=AliasPath("iris", "wandb_entity"))
    num_nodes: int = Field(validation_alias=AliasPath("iris", "allocation", "num_nodes"))
    gpus_per_node: int = Field(validation_alias=AliasPath("iris", "allocation", "gpus_per_node"))
    training_type: str | None = Field(validation_alias=AliasPath("runtime", "training_type"))
    task_env: dict[str, str] = Field(validation_alias=AliasPath("runtime", "task_env"))
    train_data: list[RecordedSource] = Field(validation_alias=AliasPath("inputs", "train_data"))
    validation_data: list[RecordedSource] = Field(validation_alias=AliasPath("inputs", "validation_data"))
    evaluation_data: dict[str, list[RecordedSource]] = Field(
        default_factory=dict, validation_alias=AliasPath("inputs", "evaluation_data")
    )
    model_uri: str = Field(validation_alias=AliasPath("inputs", "model", "uri"))
    model_identity: str = Field(validation_alias=AliasPath("inputs", "model", "identity"))
    model_local_path: str = Field(validation_alias=AliasPath("inputs", "model", "local_path"))
    seed: int = Field(validation_alias=AliasPath("skyrl", "trainer", "seed"))
    max_steps: int | None = Field(validation_alias=AliasPath("skyrl", "trainer", "max_steps"))
    max_prompt_length: int = Field(validation_alias=AliasPath("skyrl", "trainer", "max_prompt_length"))
    project_name: str = Field(validation_alias=AliasPath("skyrl", "trainer", "project_name"))
    logger: list[str] = Field(validation_alias=AliasPath("skyrl", "trainer", "logger"))
    callbacks: list[RecordedCallback] | None = Field(validation_alias=AliasPath("skyrl", "trainer", "callbacks"))
    eval_before_train: bool | None = Field(
        default=None, validation_alias=AliasPath("skyrl", "trainer", "eval_before_train")
    )
    eval_interval: int | None = Field(default=None, validation_alias=AliasPath("skyrl", "trainer", "eval_interval"))
    batch_invariant: bool = Field(validation_alias=AliasPath("skyrl", "trainer", "algorithm", "batch_invariant"))
    max_turns: int = Field(validation_alias=AliasPath("skyrl", "generator", "max_turns"))
    eval_sampling_params: dict[str, Any] = Field(
        validation_alias=AliasPath("skyrl", "generator", "eval_sampling_params")
    )
    eval_max_generate_length: int = Field(
        validation_alias=AliasPath("skyrl", "generator", "eval_sampling_params", "max_generate_length")
    )
    eval_n_samples_per_prompt: int = Field(validation_alias=AliasPath("skyrl", "generator", "eval_n_samples_per_prompt"))
    chat_template: dict[str, Any] | None = Field(validation_alias=AliasPath("skyrl", "generator", "chat_template"))
    engine: RecordedEngine = Field(validation_alias=AliasPath("skyrl", "generator"))

    @classmethod
    def from_document(cls, document: dict, *, attempt: str) -> "RecordedLaunch":
        try:
            return cls.model_validate(document)
        except ValidationError as error:
            fields = "; ".join(
                f"{'.'.join(map(str, item['loc']))}: {item['type']}"
                for item in error.errors(include_input=False, include_context=False, include_url=False)
            )
            raise ValueError(f"Attempt {attempt} has malformed recorded configuration: {fields}") from None


def recorded_launch(record: AttemptRecord) -> RecordedLaunch:
    if record.config is None:
        raise ValueError(f"Attempt {record.attempt_id} has no native launch configuration")
    return RecordedLaunch.from_document(record.config, attempt=record.attempt_id)


class AttemptTracking(TypedDict, total=False):
    run_id: str
    attempt_id: str
    iris_job_id: str | None
    coordinator_iris_job_id: str | None
    started_at: str
    engine: dict[str, Any]
    wandb_url: str | None


def read_skyrl_launch_config(run_output: str) -> dict:
    """Read the native resolved-launch envelope's compiled configuration."""
    fs, key = filesystem_for(prefix_join(run_output, RESOLVED_LAUNCH_FILENAME))
    return yaml.safe_load(fs.cat(key))["config"]


def read_stored_skyrl_attempt(run_output: str) -> AttemptRecord | None:
    """Read the current native attempt, including its receipt and startup facts."""
    try:
        config = read_skyrl_launch_config(run_output)
    except FileNotFoundError:
        return None
    attempt_id = config["run"]["attempt_id"]
    record = read_attempt(config["artifacts"]["export_root"], attempt_id)
    if record is None or record.result is None:
        fs, key = filesystem_for(prefix_join(run_output, TERMINAL_RECEIPT_FILENAME))
        if fs.exists(key):
            terminal = LaunchReceipt.model_validate_json(fs.cat(key))
            if (terminal.config["run"]["id"], terminal.config["run"]["attempt_id"]) == (config["run"]["id"], attempt_id):
                record = (
                    AttemptRecord(
                        run_id=config["run"]["id"], attempt_id=attempt_id, config=terminal.config, result=terminal.result
                    )
                    if record is None
                    else record.model_copy(update={"result": terminal.result})
                )
    if record is None:
        return None
    if record.run_id != config["run"]["id"]:
        raise ValueError(f"Stored attempt {attempt_id} belongs to a different native run")
    config = record.config if record.config is not None else config
    index = record.index
    if index is None and (raw_index := config["run"].get("index")) is not None:
        index = RunIndexIdentity.model_validate(raw_index)
    return record.model_copy(update={"config": config, "index": index})


def attempt_owned_by(attempt: AttemptRecord | None, coordinator: str) -> TypeGuard[AttemptRecord]:
    """Check the coordinator that owns a stored native attempt."""
    return attempt is not None and attempt.native.config["run"].get("coordinator_iris_job_id") == coordinator


def read_skyrl_attempt_config(run_output: str, record: AttemptRecord | None) -> dict | None:
    """Read the stored attempt configuration or its resolved launch file."""
    try:
        return record.native.config if record is not None else read_skyrl_launch_config(run_output)
    except FileNotFoundError:
        return None


def read_stored_skyrl_attempts(
    run_output: str, *, export_root: str | None = None, run_id: str | None = None
) -> tuple[str | None, dict[str, AttemptRecord]]:
    """Read the current ID and native training attempts without querying Iris."""
    current = read_stored_skyrl_attempt(run_output)
    config = read_skyrl_attempt_config(run_output, current)
    if config and run_id not in (None, config["run"]["id"]):
        config = None
    if config is None or export_root not in (None, config["artifacts"]["export_root"]):
        # Indexed attempts are prepared before the native coordinator writes its resolved launch.
        attempts = read_attempts(export_root or prefix_join(run_output, EXPORTS_SUBDIRECTORY))
        return None, {
            key: record
            for key, record in attempts.items()
            if (run_id is None or record.run_id == run_id)
            and record.index is not None
            and record.config is not None
            and record.config["run"]["mode"] != "checkpoint_export"
        }
    attempts = {
        attempt_id: record
        for attempt_id, record in read_attempts(config["artifacts"]["export_root"]).items()
        if record.config is not None
        and record.run_id == config["run"]["id"]
        and record.native.config["run"]["mode"] != "checkpoint_export"
    }
    if current is not None:
        attempts[current.attempt_id] = current
    return config["run"]["attempt_id"], attempts


def attempt_tracking(record: AttemptRecord, config: RecordedLaunch) -> AttemptTracking:
    """Describe the native attempt's startup, engine configuration and W&B run."""
    if record.started_at is None:
        return {}
    engine = config.engine.model_dump()
    engine.update(
        batch_invariant=config.batch_invariant,
        vllm_env={key: value for key, value in config.task_env.items() if key.startswith("VLLM_")},
        vllm_version=record.vllm_version,
    )
    engine = cast(dict, redact_value(engine))
    project = record.index.wandb_project if record.index is not None else config.project_name
    wandb_url = (
        f"https://wandb.ai/{config.wandb_entity}/{project}/runs/{record.attempt_id}"
        if config.wandb_entity and "wandb" in config.logger
        else None
    )
    return {
        "run_id": record.run_id,
        "attempt_id": record.attempt_id,
        "iris_job_id": record.native.result.iris_job_id,
        "coordinator_iris_job_id": config.coordinator_iris_job_id,
        "started_at": record.started_at,
        "engine": engine,
        "wandb_url": wandb_url,
    }
