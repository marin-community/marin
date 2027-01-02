"""Shared checkpoint and export contracts."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import quote

from rigging.filesystem.storage_path import StoragePath

from .resource_locator import join_resource_path

GLOBAL_STEP_PREFIX = "global_step_"
LATEST_CHECKPOINT_FILE = "latest_ckpt_global_step.txt"
HF_EXPORT_REQUEST_FILENAME = "hf_export_request.json"
BEST_CHECKPOINT_FILENAME = "best_checkpoint.json"
POLICY_CHECKPOINT_SUBDIRECTORY = "policy"
LEARNER_WRITER_FILENAME = "learner_writer.json"
CHECKPOINT_SCORES_DIRECTORY = "checkpoint-scores"

# A learner checkpoint can store a whole expert bank in one chunk. Reserve another
# 32 GiB for process overhead beyond the read and output buffers.
MOCHI_LEARNER_READ_HOST_BUDGET_BYTES = 384 * 1024**3
MOCHI_LEARNER_EXPORT_HOST_BUDGET_BYTES = 32 * 1024**3
MOCHI_LEARNER_EXPORT_MEMORY_BYTES = (
    MOCHI_LEARNER_READ_HOST_BUDGET_BYTES + MOCHI_LEARNER_EXPORT_HOST_BUDGET_BYTES + 32 * 1024**3
)


def mix_transition_digest(
    source_inputs: Sequence[tuple[str, str]],
    source_groups: Mapping[str, int],
    destination_inputs: Sequence[tuple[str, str]],
    destination_groups: Mapping[str, int],
) -> str:
    """Pin ordered (training URI, artifact identity) pairs and per-update quotas on both sides of a restart."""
    sides = []
    for inputs, groups in ((source_inputs, source_groups), (destination_inputs, destination_groups)):
        if not inputs or not groups or any(not uri or not identity for uri, identity in inputs):
            raise ValueError("A mix transition requires pinned training inputs and family quotas")
        sides.append({"inputs": list(inputs), "groups_per_family": dict(groups)})
    if sides[0] == sides[1]:
        raise ValueError("A mix transition requires a different training selection or quotas")
    return hashlib.sha256(json.dumps(sides, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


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


def learner_checkpoint_path(policy_dir: str, attempt_id: str, step: int) -> str:
    return join_resource_path(learner_attempt_root(policy_dir, attempt_id), f"step-{step}")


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
