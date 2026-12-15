"""Shared checkpoint and export path contracts."""

import json
from dataclasses import dataclass
from urllib.parse import quote

from rigging.filesystem.storage_path import StoragePath

from .resource_locator import join_resource_path

GLOBAL_STEP_PREFIX = "global_step_"
LATEST_CHECKPOINT_FILE = "latest_ckpt_global_step.txt"
HF_EXPORT_REQUEST_FILENAME = "hf_export_request.json"
BEST_CHECKPOINT_FILENAME = "best_checkpoint.json"
POLICY_CHECKPOINT_SUBDIRECTORY = "policy"
CHECKPOINT_SCORES_DIRECTORY = "checkpoint-scores"


def read_latest_checkpoint_step(checkpoint_root: str | StoragePath) -> int:
    """Read the step named by the native checkpoint marker."""
    return int((StoragePath(checkpoint_root) / LATEST_CHECKPOINT_FILE).read_text().strip())


def policy_export_path(export_root: str, global_step: int) -> str:
    """Return the durable policy export path for one trainer step."""
    return join_resource_path(export_root, f"{GLOBAL_STEP_PREFIX}{global_step}", POLICY_CHECKPOINT_SUBDIRECTORY)


def learner_attempt_root(policy_dir: str, attempt_id: str) -> str:
    """Locate the native Levanter policy written by one attempt."""
    if not attempt_id:
        raise ValueError("Native checkpoints require a SkyRL attempt ID")
    return join_resource_path(policy_dir, f"attempt-{quote(attempt_id, safe='')}")


def learner_checkpoint_path(policy_dir: str, attempt_id: str | None, step: int) -> str:
    root = policy_dir if attempt_id is None else learner_attempt_root(policy_dir, attempt_id)
    return join_resource_path(root, f"step-{step}")


def score_export_lease_path(checkpoint_path: str) -> str:
    """Locate the scoring lease outside the directory it protects."""
    root = StoragePath(checkpoint_path)
    return str(root.parent / "score-export-leases" / f"{root.name}.json")


def checkpoint_scores_path(run_output: str | StoragePath) -> StoragePath:
    """Return the checkpoint scoring directory within the training run."""
    return StoragePath(run_output) / CHECKPOINT_SCORES_DIRECTORY


@dataclass(frozen=True)
class ExportCheckpoint:
    step: int
    initializer_uri: str | None = None


def selected_export_checkpoint(checkpoint_root: str, selection: str, latest_step: int) -> ExportCheckpoint | None:
    """Resolve the checkpoint selected for HF export, if one is eligible."""
    if selection == "latest":
        return ExportCheckpoint(latest_step)
    if selection != "best":
        raise ValueError(f"Unknown HF checkpoint selection: {selection}")
    try:
        evidence = (StoragePath(checkpoint_root) / BEST_CHECKPOINT_FILENAME).read_text()
    except FileNotFoundError:
        return None
    best = json.loads(evidence)
    step = int(best["step"])
    if best["model_format"] == "native":
        return ExportCheckpoint(step)
    if best["model_format"] == "hf" and step == 0:
        uri = best.get("model_uri")
        if isinstance(uri, str) and uri.strip():
            return ExportCheckpoint(step, initializer_uri=uri)
        raise ValueError("The best step-zero checkpoint requires an initializer HF model URI")
    raise ValueError(f"Unsupported best checkpoint format {best['model_format']!r} at step {step}")
