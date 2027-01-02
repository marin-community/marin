# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build-context recipe for the pinned BioNeMo-SynClaw actor image.

The image applies the checked-in ``RuntimeDockerfile`` to the pinned SynClaw v0.1.1 checkout,
the pinned runtime lock, the verified SQLite database and the state file every task repeats.
"""

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from taskcompendium.synclaw import SYNCLAW_PROMPT_FINGERPRINT, SynClawImageState

from experiments.post_training.task_curation.datasets.synclaw.environment import (
    DATABASE_SHA256,
    EMOLECULES_RELEASE,
    SYNCLAW_REVISION,
    SYNCLAW_VERSION,
)

HERE = Path(__file__).resolve().parent
RUNTIME_DOCKERFILE = HERE / "RuntimeDockerfile"
RUNTIME_MODULES = HERE / "image_runtime"


@dataclass(frozen=True)
class ActorImageContext:
    directory: Path
    dockerfile: Path
    state: SynClawImageState


def pinned_state(database_sha256: str = DATABASE_SHA256) -> SynClawImageState:
    return SynClawImageState(
        implementation_revision=SYNCLAW_REVISION,
        synclaw_version=SYNCLAW_VERSION,
        emolecules_release=EMOLECULES_RELEASE,
        database_sha256=database_sha256,
        prompt_fingerprint=SYNCLAW_PROMPT_FINGERPRINT,
    )


def prepare_context(
    workdir: Path,
    *,
    synclaw_checkout: Path,
    database: Path,
    requirements_lock: Path,
    state: SynClawImageState | None = None,
) -> ActorImageContext:
    """Stage the Docker build context: SynClaw checkout, runtime modules, lock, DB and state."""
    with database.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    resolved = state or pinned_state(digest)
    if resolved.database_sha256 != digest:
        raise ValueError(f"SynClaw database has SHA-256 {digest}, not the pinned {resolved.database_sha256}")
    context = workdir / "context"
    context.mkdir(parents=True, exist_ok=False)
    shutil.copytree(
        synclaw_checkout,
        context / "synclaw",
        symlinks=True,
        ignore=shutil.ignore_patterns(".venv", ".git", "__pycache__"),
    )
    shutil.copytree(RUNTIME_MODULES, context / "image_runtime")
    shutil.copyfile(requirements_lock, context / "requirements.lock")
    shutil.copyfile(database, context / "synclaw.sqlite")
    (context / "state.json").write_text(resolved.model_dump_json(indent=2) + "\n", encoding="utf-8")
    dockerfile = context / "Dockerfile"
    shutil.copyfile(RUNTIME_DOCKERFILE, dockerfile)
    return ActorImageContext(context, dockerfile, resolved)


def verify_state_file(path: Path, state: SynClawImageState) -> None:
    served = json.loads(path.read_text(encoding="utf-8"))
    expected = state.model_dump(mode="json")
    if served != expected:
        raise ValueError(f"Served SynClaw state differs from the pinned state: {served}")
