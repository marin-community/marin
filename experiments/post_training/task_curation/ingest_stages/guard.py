# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reject source-policy literals, unlanded checkouts and changed worker bundles."""

import ast
import re
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Annotated

from iris.cluster.client.bundle import DEFAULT_EXCLUDE
from pydantic import BaseModel, ConfigDict, Field
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.ingest_stages.ingest_config import GIT_REVISION, IngestConfig
from experiments.post_training.task_curation.ingest_stages.receipts import SHA256
from experiments.post_training.task_curation.release_stages.guard import (
    atlas_landed_tip,
    scan_release_literals,
    sha_in_landing_log,
    sha_is_ancestor,
)

STAGE_DIRECTORY = Path("experiments/post_training/task_curation/ingest_stages")
SOURCE_SUFFIXES = frozenset({".py", ".json", ".toml", ".yaml", ".yml", ".sh", ".lock", ".proto"})

# The worker bundle carries what the workers import and sync: the machinery's
# experiments tree, the workspace sources the container's scoped uv-sync builds
# (the WORKER_PACKAGES path-dep closure spans lib/ and infra/ — marin-root's
# closure reaches marin-deploy at infra/deploy, and the machinery imports
# infra.marina.apps.rl_data_catalog), and the root lock/config the sync reads.
# The root LICENSE rides (marin-root's hatchling reads ../../LICENSE) and the
# root config/ rides (lib/rigging's hatchling forced-includes ../../config as
# rigging/clusters — the worker's uv sync fails without it).
# Everything else in the repository is excluded so the bundle stops tracking
# total repository growth. checkout_witness reads the MEASURED tree's own
# declared roots (tree_bundle_roots) and rebuilds this pattern for that tree:
# the witness attests what that tree's bundle carries, because the worker
# re-verifies every witness digest against the bundle's checkout in-region.
BUNDLE_SOURCE_ROOTS = (
    "experiments/",
    "lib/",
    "infra/",
    "config/",
    "vendor/harbor/src/",
)
# Every root-level file rides with the machinery: hatchling reads the root
# LICENSE and each member's README, the sync reads pyproject.toml/uv.lock and
# the pyrefly baseline, and the submission writes its request/landing/resurvey
# documents at the root — "no slash in the path" carries the whole root file
# set, so the next root file the witness attests lands without another fix.


def bundle_exclude_pattern(roots: tuple[str, ...]) -> str:
    """The keep-set roots as the exclusion pattern the submission and witness share."""
    return "^(?!(" + "|".join(re.escape(root) for root in roots) + "|[^/]+$))"


BUNDLE_EXCLUDE_PATTERN = bundle_exclude_pattern(BUNDLE_SOURCE_ROOTS)
PIN_LITERAL = re.compile(r"(?<![0-9a-f])(?:[0-9a-f]{64}|[0-9a-f]{40}|[0-9a-f]{32})(?![0-9a-f])")
LOCATION_LITERAL = re.compile(r"(?:s3|gs|hf|file|https?)://[^\s/]+|/(?:Users|home|workspace|tmp)/\S+")
MEASURED_FIELDS = frozenset(
    {
        "task_count",
        "expected_tasks",
        "measured_tasks",
        "retained_tasks",
        "population_count",
        "raw_count",
        "unique_count",
        "snapshot_id",
        "snapshot_name",
        "release_id",
        "population_path",
    }
)


@dataclass(frozen=True)
class SourceViolation:
    path: Path
    line: int
    reason: str


class SourceWitness(BaseModel):
    """Small source inventory carried with an explicitly pinned worker request."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_revision: str = Field(pattern=GIT_REVISION)
    policy_sha256: str = Field(pattern=SHA256)
    files: dict[str, Annotated[str, Field(pattern=SHA256)]] = Field(min_length=1)

    def digest(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))


def scan_stage_sources(paths: Iterable[Path]) -> list[SourceViolation]:
    """Report locations and reasons without echoing potentially sensitive values."""
    paths = tuple(paths)
    violations = [
        SourceViolation(row.path, row.line, "release or snapshot literal") for row in scan_release_literals(paths)
    ]
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if PIN_LITERAL.search(node.value) or LOCATION_LITERAL.search(node.value):
                    violations.append(SourceViolation(path, node.lineno, "pinned identity or artifact location literal"))
            fields: list[tuple[str, ast.expr]] = []
            if isinstance(node, ast.Assign):
                fields = [(target.id, node.value) for target in node.targets if isinstance(target, ast.Name)]
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                fields = [(node.target.id, node.value)]
            elif isinstance(node, ast.Call):
                fields = [(keyword.arg, keyword.value) for keyword in node.keywords if keyword.arg is not None]
            elif isinstance(node, ast.Dict):
                fields = [
                    (key.value, value)
                    for key, value in zip(node.keys, node.values, strict=True)
                    if isinstance(key, ast.Constant) and isinstance(key.value, str)
                ]
            for name, value in fields:
                if name.lower() in MEASURED_FIELDS and isinstance(value, ast.Constant) and value.value is not None:
                    violations.append(SourceViolation(path, value.lineno, "literal measured field"))
    return violations


def assert_stage_sources_clean(repo_root: Path) -> None:
    paths = tuple(sorted((repo_root / STAGE_DIRECTORY).rglob("*.py")))
    if not paths:
        raise ValueError("maintained ingest stage sources are missing")
    violations = scan_stage_sources(paths)
    if violations:
        detail = ", ".join(f"{row.path.relative_to(repo_root)}:{row.line} ({row.reason})" for row in violations)
        raise ValueError(f"ingest stage source guard refused: {detail}")


def converter_path(repo_root: Path, policy: IngestConfig) -> Path:
    relative = Path(*policy.converter_module.split("."))
    if policy.converter_module.startswith("taskcompendium."):
        relative = Path("lib/taskcompendium/src") / relative
    module = repo_root / relative.with_suffix(".py")
    if not module.is_file():
        raise ValueError("the configured converter must resolve to a repository module file")
    return module


def converter_directory(repo_root: Path, policy: IngestConfig) -> Path:
    return converter_path(repo_root, policy).parent


def required_source_files(repo_root: Path, policy: IngestConfig) -> set[Path]:
    paths = set((repo_root / STAGE_DIRECTORY).rglob("*.py"))
    paths.update(
        path
        for path in converter_directory(repo_root, policy).rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    )
    return paths


def local_source_path(repo_root: Path, name: str) -> Path:
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("source witness paths must stay inside the repository")
    path = repo_root / relative
    path.resolve().relative_to(repo_root.resolve())
    return path


def tree_bundle_roots(repo_root: Path) -> tuple[str, ...] | None:
    """The measured tree's own declared keep-set roots, or ``None`` when it declares none.

    A resume measures a checkout of the sealed execution's revision, whose
    guard may carry an older keep-set than the running host's — the host's
    keep-set grows over time, and a host-built witness attests files the
    sealed worker's own verify refuses as drops from its bundle. Trees that
    predate the keep-set declaration carry no filter of their own and fall
    back to the running roots.
    """
    guard = repo_root / STAGE_DIRECTORY / "guard.py"
    if not guard.is_file():
        return None
    for node in ast.parse(guard.read_text(encoding="utf-8")).body:
        names: list[str] = []
        if isinstance(node, ast.Assign):
            names = [target.id for target in node.targets if isinstance(target, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names = [node.target.id]
        if "BUNDLE_SOURCE_ROOTS" not in names:
            continue
        value = node.value if isinstance(node, ast.Assign) else node.value if isinstance(node, ast.AnnAssign) else None
        if isinstance(value, ast.Tuple) and all(
            isinstance(item, ast.Constant) and isinstance(item.value, str) for item in value.elts
        ):
            return tuple(item.value for item in value.elts)
    return None


def checkout_witness(repo_root: Path, policy: IngestConfig) -> SourceWitness:
    """Measure a tree's Git-visible source bytes for a witness its worker accepts.

    The witness attests the tracked source-suffix files inside the MEASURED
    tree's own bundle keep-set plus the stage and converter files the policy
    requires. The measured tree's declared roots are the authority, not the
    running host's: a resumed execution's sealed worker verifies this witness
    against its own revision's keep-set, which may predate the host's, so
    host-root files the sealed bundle drops must stay unattested.
    """
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
    names = (
        subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=repo_root)
        .decode()
        .split("\0")
    )
    tree_roots = tree_bundle_roots(repo_root)
    exclude = bundle_exclude_pattern(tree_roots) if tree_roots is not None else BUNDLE_EXCLUDE_PATTERN
    required = required_source_files(repo_root, policy)
    out_of_bundle = sorted(
        path.relative_to(repo_root).as_posix()
        for path in required
        if re.search(exclude, path.relative_to(repo_root).as_posix()) is not None
    )
    if out_of_bundle:
        raise ValueError(f"required stage or converter files sit outside the worker bundle: {out_of_bundle[:8]}")
    paths = {
        repo_root / name
        for name in names
        if name and Path(name).suffix in SOURCE_SUFFIXES and re.search(exclude, name) is None
        # iris's collector base drops these trees before staging; the witness
        # filters identically so the container's verify never sees a file the
        # bundle drops.
        and DEFAULT_EXCLUDE.search(name) is None
    } | required
    files = {}
    for path in sorted(paths):
        name = path.relative_to(repo_root).as_posix()
        files[name] = file_sha256(StoragePath(str(local_source_path(repo_root, name))))
    return SourceWitness(source_revision=revision, policy_sha256=policy.digest(), files=files)


def verify_source_witness(repo_root: Path, policy: IngestConfig, witness: SourceWitness) -> None:
    if witness.policy_sha256 != policy.digest():
        raise ValueError("source witness belongs to another ingest policy")
    out_of_bundle = sorted(name for name in witness.files if re.search(BUNDLE_EXCLUDE_PATTERN, name) is not None)
    if out_of_bundle:
        raise ValueError(f"the witness attests files the worker bundle drops: {out_of_bundle[:8]}")
    required = {path.relative_to(repo_root).as_posix() for path in required_source_files(repo_root, policy)}
    if required - witness.files.keys():
        raise ValueError("worker has unattested stage or converter files")
    for name, digest in witness.files.items():
        path = local_source_path(repo_root, name)
        if file_sha256(StoragePath(str(path))) != digest:
            raise ValueError(f"worker source bytes differ from the witness: {name}")
    assert_stage_sources_clean(repo_root)


def assert_checkout_allowed(
    repo_root: Path, policy: IngestConfig, witness: SourceWitness, landing_log: Path, *, require_landed: bool = True
) -> None:
    """Require clean source at the attested revision before submission.

    The attested revision must have landed through atlas-push, except for the held
    pending source's sanctioned measurement mode, which runs from a frozen non-tip
    worktree and never reaches declare or landing.
    """
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=repo_root)
    if dirty:
        raise ValueError("ingest submission requires a clean committed checkout")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
    if head != witness.source_revision:
        raise ValueError("checkout revision differs from the worker source witness")
    verify_source_witness(repo_root, policy, witness)
    if not require_landed:
        return
    if sha_in_landing_log(head, landing_log):
        return
    if not sha_is_ancestor(head, atlas_landed_tip(repo_root), repo_root):
        raise ValueError("ingest source must land through atlas-push before submission")


def assert_bundle_allowed(
    repo_root: Path, policy: IngestConfig, witness: SourceWitness, landing_log: Path, *, require_landed: bool = True
) -> None:
    """Verify a copied worker bundle using the explicit landing-log receipt.

    The held pending source's sanctioned measurement mode bundles an unlanded frozen
    revision: the landing-log receipt is waived, and the witness still verifies.
    """
    if require_landed and not sha_in_landing_log(witness.source_revision, landing_log):
        raise ValueError("worker source revision is absent from the bundled landing log")
    verify_source_witness(repo_root, policy, witness)
