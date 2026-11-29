"""Validate, submit, and record one resolved SkyRL launch config."""

from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from finestore.rl.run_records import (
    AttemptRecord,
    ExportedPolicy,
    LaunchReceipt,
    LaunchResult,
    LaunchState,
    read_attempt,
    write_attempt,
)
from iris.client.client import JobFailedError
from iris.cluster.client.job_info import get_job_info
from iris.resources.state import JobState, TERMINAL_JOB_STATES
from omegaconf import DictConfig, OmegaConf
from loguru import logger

from cloud.iris.artifacts import terminal_checkpoint_step, write_json
from cloud.iris.launch_config import FinalizationMode, RunMode, SubmissionMode, hugging_face_models, load_launch_config
from cloud.iris.hf_model_cache import UnsupportedHuggingFaceSnapshot, ensure_hugging_face_model_cache
from marinskyrl.distillation import TeacherSource, compile_distillation_plan_from_config
from marinskyrl.checkpoint_paths import (
    BEST_CHECKPOINT_FILENAME,
    LATEST_CHECKPOINT_FILE,
    policy_export_path,
    selected_export_checkpoint,
)
from marinskyrl.hf_model import validate_portable_hf_model_files
from marinskyrl.packed_tasks import select_task_references
from marinskyrl.speculative_decoding import SpeculatorModelConfig, SpeculatorModelSourceKind
from marinskyrl.task_sources import TaskTroveParquetSource, TaskTroveSelectionSnapshot, data_source, data_source_dict
from rigging.filesystem.storage_path import StoragePath
from rigging.provenance import launch_provenance
from skyrlrecipe.model_staging import HuggingFaceModelCache

from marinskyrl.resource_locator import join_resource_path
from skyrl_train.checkpoint_listing import (
    best_checkpoint_step,
    cleanup_old_checkpoints,
    committed_checkpoint_steps,
    periodic_checkpoint_steps,
)
from skyrl_train.hf_export import protected_hf_export_steps
from skyrl_train.io import io as checkpoint_io


class FinalizationState(StrEnum):
    NOT_REQUESTED = "not_requested"
    COMPLETED = "completed"
    SKIPPED_NO_CHECKPOINT = "skipped_no_checkpoint"
    FAILED = "failed"


@dataclass(frozen=True)
class LaunchOutcome:
    """Result of one launcher backend submission."""

    job_id: str
    job_state: str
    exit_code: int
    failure: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


class LaunchBackend(Protocol):
    """I/O boundary for one validated launch config."""

    def validate(self, config_path: Path) -> None: ...

    def launch(self, config_path: Path) -> LaunchOutcome: ...

    def export_terminal_policy(self, config_path: Path) -> None: ...


def _prepared_sources(values: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prepared = []
    for value in values:
        source = data_source(value)
        if isinstance(source, TaskTroveParquetSource):
            summary = select_task_references(source)
            source = replace(
                source,
                snapshot=TaskTroveSelectionSnapshot(
                    count=len(summary.references),
                    digest=summary.digest,
                    distinct_environment_count=summary.distinct_environment_count,
                ),
            )
        prepared.append(data_source_dict(source))
    return prepared


def _prepare_config(config: DictConfig) -> DictConfig:
    prepared = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
    OmegaConf.set_struct(prepared, False)
    prepared.inputs.train_data = _prepared_sources(list(config.inputs.train_data))
    prepared.inputs.validation_data = _prepared_sources(list(config.inputs.validation_data))
    if config.inputs.get("evaluation_data"):
        prepared.inputs.evaluation_data = {
            name: _prepared_sources(list(sources)) for name, sources in config.inputs.evaluation_data.items()
        }
    OmegaConf.set_struct(prepared, True)
    return prepared


def _prepare_model_caches(config: DictConfig) -> None:
    models = hugging_face_models(config)
    speculative = config.skyrl.get("generator", {}).get("speculative_decoding") or {}
    draft_mapping = speculative.get("model") if config.run.mode != RunMode.CHECKPOINT_EXPORT else None
    draft = (
        SpeculatorModelConfig.from_mapping(
            OmegaConf.to_container(draft_mapping, resolve=True), context="generator.speculative_decoding.model"
        )
        if draft_mapping
        else None
    )
    hub_draft = draft is not None and draft.source_kind is SpeculatorModelSourceKind.HUGGING_FACE
    if not models and not hub_draft:
        return
    if get_job_info() is None:
        raise RuntimeError(
            "Hugging Face model pre-caching requires an Iris CPU coordinator; run your rl_build_options experiment with --run"
        )
    plan = compile_distillation_plan_from_config(config.skyrl)
    teacher_models = (
        {teacher.model for teacher in plan.teachers if teacher.source is TeacherSource.LOCAL_INFERENCE}
        if plan is not None
        else set()
    )
    caches = []
    for model in models:
        tokenizer_uri = str(config.inputs.model.tokenizer_uri or "")
        separate_tokenizer = bool(tokenizer_uri and tokenizer_uri != model.path)
        policy_only = model.path == str(config.inputs.model.uri) and model not in teacher_models
        try:
            uri, manifest = ensure_hugging_face_model_cache(
                model.path,
                model.revision,
                ttl_days=int(config.artifacts.draft_model_cache_ttl_days),
                source_prefix=str(config.artifacts.checkpoint_root),
                tokenizer_mode="policy" if policy_only and separate_tokenizer else "embedded",
            )
        except UnsupportedHuggingFaceSnapshot as error:
            logger.warning(
                "Cannot mirror {}@{}; retaining node-side Hub fallback: {}", model.path, model.revision, error
            )
            continue
        assert manifest.revision is not None
        caches.append(HuggingFaceModelCache(model.path, model.revision, uri, manifest.identity, manifest.revision))
    if hub_draft:
        assert draft is not None and draft.hugging_face_repo_id is not None
        cached = next(
            (
                model
                for model in caches
                if model.model_id == draft.hugging_face_repo_id and model.revision == draft.source_identity
            ),
            None,
        )
        if cached is None:
            uri, manifest = ensure_hugging_face_model_cache(
                draft.hugging_face_repo_id,
                draft.source_identity,
                ttl_days=int(config.artifacts.draft_model_cache_ttl_days),
                source_prefix=str(config.artifacts.checkpoint_root),
                tokenizer_mode="policy",
            )
            assert manifest.revision is not None
            cached = HuggingFaceModelCache(
                draft.hugging_face_repo_id, draft.source_identity, uri, manifest.identity, manifest.revision
            )
            caches.append(cached)
        config.skyrl.generator.speculative_decoding.model = asdict(SpeculatorModelConfig(cached.uri, cached.identity))
    config.inputs.hugging_face_models = caches


def _exported_policy(config: DictConfig) -> ExportedPolicy | None:
    checkpoint_root = str(config.artifacts.checkpoint_root)
    selected = selected_export_checkpoint(
        checkpoint_root, str(config.skyrl.trainer.hf_export_checkpoint), terminal_checkpoint_step(checkpoint_root)
    )
    if selected is None:
        return None
    policy_uri = selected.initializer_uri
    if policy_uri is None:
        policy_uri = policy_export_path(str(config.artifacts.export_root), selected.step)
        root = StoragePath(policy_uri)
        names = {(directory / name).relative_to(root) for directory, _, files in root.walk() for name in files}
        validate_portable_hf_model_files(names, policy_uri)
    return ExportedPolicy(
        policy_export_uri=policy_uri,
        global_step=selected.step,
        tokenizer_uri=config.inputs.model.tokenizer_uri,
        tokenizer_revision=config.inputs.model.tokenizer_revision,
        checkpoint_root=checkpoint_root,
        terminal_manifest_uri=str(config.artifacts.terminal_manifest_uri),
    )


def _retain_terminal_checkpoints(config: DictConfig) -> None:
    trainer = config.skyrl.trainer
    if (selection := trainer.get("checkpoint_retention")) is None:
        return
    root = str(config.artifacts.checkpoint_root)
    marker = StoragePath(root) / LATEST_CHECKPOINT_FILE
    if not marker.exists():
        return
    latest = terminal_checkpoint_step(root)
    best = best_checkpoint_step(root) if selection == "best" else None
    selected = latest if best is None else best
    kept = periodic_checkpoint_steps(root, trainer.get("checkpoint_keep_every"), latest, strict=True)
    kept.update(set(trainer.get("checkpoint_keep_steps", [])) & committed_checkpoint_steps(root, latest, strict=True))
    if selected > 0:
        kept.add(selected)
    protected = protected_hf_export_steps(root, strict=True)
    if protected:
        kept.update(committed_checkpoint_steps(root, latest, strict=True) & protected)
    if not kept:
        checkpoint_io.remove(str(marker))
    elif (newest := max(kept)) != latest:
        # Publish a retained checkpoint before deleting the former marker target.
        checkpoint_io.write_bytes_atomic(str(marker), str(newest).encode())
    cleanup_old_checkpoints(root, 0, kept | protected)


def _result(
    config: DictConfig,
    state: LaunchState,
    *,
    outcome: LaunchOutcome | None = None,
    model: ExportedPolicy | None = None,
    failure: str | None = None,
    finalization: FinalizationState = FinalizationState.NOT_REQUESTED,
    finalization_failure: str | None = None,
) -> LaunchResult:
    return LaunchResult(
        run_id=str(config.run.id),
        attempt_id=str(config.run.attempt_id),
        state=state,
        iris_job_id=outcome.job_id if outcome else None,
        iris_job_state=outcome.job_state if outcome else None,
        provenance=asdict(launch_provenance()),
        runtime_profile=str(config.runtime.profile),
        model=model,
        failure=failure,
        started_at=outcome.started_at if outcome else None,
        finished_at=outcome.finished_at if outcome else None,
        finalization=finalization,
        finalization_failure=finalization_failure,
    )


def _record_failure(
    config: DictConfig,
    outcome: LaunchOutcome,
    failure: str,
    *,
    finalization_failure: str | None = None,
) -> LaunchResult:
    result = _result(
        config, LaunchState.FAILED, outcome=outcome, failure=failure,
        finalization=FinalizationState.FAILED if finalization_failure else FinalizationState.NOT_REQUESTED,
        finalization_failure=finalization_failure,
    )
    _write_attempt_receipt(config, result)
    if config.run.finalization == FinalizationMode.ANY_TERMINAL and outcome.job_state in TERMINAL_JOB_STATES:
        write_json(str(config.artifacts.terminal_manifest_uri), _write_attempt_receipt(config, result).model_dump(mode="json"))
    return result


def _has_committed_export_checkpoint(config: DictConfig) -> bool:
    path = StoragePath(join_resource_path(str(config.artifacts.checkpoint_root), BEST_CHECKPOINT_FILENAME))
    if path.exists() and json.loads(path.read_text())["model_format"] == "native":
        return True
    marker = StoragePath(join_resource_path(str(config.artifacts.checkpoint_root), "latest_ckpt_global_step.txt"))
    if not marker.exists():
        return False
    step = int(marker.read_text().strip())
    return StoragePath(join_resource_path(str(config.artifacts.checkpoint_root), f"global_step_{step}", "trainer_state.pt")).exists()


def _write_attempt_receipt(config: DictConfig, result: LaunchResult) -> LaunchReceipt:
    export_root = str(config.artifacts.export_root)
    receipt = LaunchReceipt(config=OmegaConf.to_container(config, resolve=True), result=result)
    write_attempt(
        export_root,
        AttemptRecord(
            run_id=str(config.run.id),
            attempt_id=str(config.run.attempt_id),
            **({"iris_job_id": result.iris_job_id} if result.iris_job_id is not None else {}),
            result=result,
        ),
    )
    return receipt


def execute_launch(
    config_path: Path, *, backend: LaunchBackend | None = None, forward_env: tuple[str, ...] = ()
) -> LaunchResult:
    """Execute the lifecycle declared by one resolved launch config."""
    config = _prepare_config(load_launch_config(config_path))
    previous_path = StoragePath(str(config.artifacts.resolved_config_uri))
    if previous_path.exists():
        previous = OmegaConf.create(previous_path.read_text())
        previous = previous.get("config", previous)
        if previous.inputs.get("starting_checkpoint") != config.inputs.starting_checkpoint:
            raise ValueError("inputs.starting_checkpoint changed for an existing run; use a new RL artifact version")

    finalization_mode = FinalizationMode(config.run.finalization)
    terminal_receipt_uri = str(config.artifacts.terminal_manifest_uri)
    if StoragePath(terminal_receipt_uri).exists():
        raise ValueError(f"Terminal manifest is immutable and already exists: {terminal_receipt_uri}")

    if backend is None:
        # The concrete Iris backend imports the training/export stack. Keep it
        # outside the CPU-only config validation and launcher import boundary.
        from cloud.iris.iris_backend import IrisBackend  # noqa: PLC0415

        active_backend: LaunchBackend = IrisBackend(forward_env=forward_env)
    else:
        active_backend = backend
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", encoding="utf-8") as resolved_file:
        OmegaConf.save(config, resolved_file.name, resolve=False)
        resolved_path = Path(resolved_file.name)
        if config.run.submission == SubmissionMode.PREPARE:
            active_backend.validate(resolved_path)
            return _result(config, LaunchState.PREPARED)
        _prepare_model_caches(config)
        OmegaConf.save(config, resolved_file.name, resolve=False)
        record = read_attempt(str(config.artifacts.export_root), str(config.run.attempt_id))
        if record is None or record.config is None:
            write_attempt(
                str(config.artifacts.export_root),
                AttemptRecord(
                    run_id=str(config.run.id),
                    attempt_id=str(config.run.attempt_id),
                    config=OmegaConf.to_container(config, resolve=True),
                ),
            )
        try:
            outcome = active_backend.launch(resolved_path)
        except JobFailedError as error:
            outcome = LaunchOutcome(
                job_id=str(error.job_id),
                job_state=error.status.state.value,
                exit_code=1,
                failure=error.status.error_message or error.status.status_message or None,
                started_at=error.status.started_at.as_formatted_date() if error.status.started_at else None,
                finished_at=error.status.finished_at.as_formatted_date() if error.status.finished_at else None,
            )

        if config.run.submission == SubmissionMode.DETACH:
            if outcome.exit_code != 0:
                return _record_failure(config, outcome, f"Iris job reached {outcome.job_state}")
            return _result(config, LaunchState.SUBMITTED, outcome=outcome)
        failure = (
            outcome.failure or f"Iris job reached {outcome.job_state}"
            if outcome.exit_code != 0 or outcome.job_state != JobState.SUCCEEDED.value else None
        )
        if failure and (finalization_mode != FinalizationMode.ANY_TERMINAL or outcome.job_state not in TERMINAL_JOB_STATES):
            return _record_failure(config, outcome, f"Iris job reached {outcome.job_state}")
        skipped = finalization_mode == FinalizationMode.ANY_TERMINAL and not _has_committed_export_checkpoint(config)
        if config.run.export_hf and not skipped:
            try:
                active_backend.export_terminal_policy(resolved_path)
            except (OSError, subprocess.CalledProcessError, ValueError) as error:
                reason = f"Terminal policy export failed: {error}"
                return _record_failure(config, outcome, failure or reason, finalization_failure=reason)

    model = None
    if config.run.export_hf and not skipped:
        try:
            model = _exported_policy(config)
        except ValueError as error:
            return _record_failure(config, outcome, failure or str(error), finalization_failure=str(error))
    if not skipped and not StoragePath(str(config.artifacts.resolved_config_uri)).exists():
        return _record_failure(
            config,
            outcome,
            f"Successful Iris job did not persist resolved config: {config.artifacts.resolved_config_uri}",
        )
    result = _result(
        config,
        LaunchState.FAILED if failure else LaunchState.SUCCEEDED,
        outcome=outcome,
        model=model,
        failure=failure,
        finalization=(FinalizationState.SKIPPED_NO_CHECKPOINT if skipped else FinalizationState.COMPLETED),
    )
    receipt = _write_attempt_receipt(config, result)
    write_json(terminal_receipt_uri, receipt.model_dump(mode="json"))
    if config.run.mode == RunMode.TRAIN:
        try:
            _retain_terminal_checkpoints(config)
        except Exception:
            logger.exception(f"Failed to prune checkpoints for {config.run.id}")
    return result


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch SkyRL from one resolved Hydra config")
    commands = parser.add_subparsers(dest="component", required=True)
    iris = commands.add_parser("iris")
    iris_commands = iris.add_subparsers(dest="action", required=True)
    launch = iris_commands.add_parser("launch")
    launch.add_argument("--config", required=True, type=Path)
    launch.add_argument("--forward-env", action="append", default=[], metavar="NAME")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = create_parser().parse_args(argv)
    with contextlib.redirect_stdout(sys.stderr):
        result = execute_launch(args.config, forward_env=tuple(args.forward_env))
    json.dump(result.model_dump(mode="json"), sys.stdout, sort_keys=True)
    sys.stdout.write("\n")
    return 0 if result.state in {LaunchState.PREPARED, LaunchState.SUBMITTED, LaunchState.SUCCEEDED} else 1


if __name__ == "__main__":
    sys.exit(main())
