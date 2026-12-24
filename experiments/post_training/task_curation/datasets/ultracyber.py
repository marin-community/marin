# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""harness-hub/UltraCyber's 149 shipped multiplex-file Harbor tasks and metadata-only rows.

The release's JSONL index carries 6,470 rows, but only the 149 task directories in
``tasks_new/*.tar.gz`` ship an executable bundle. Conversion lowers each shipped package
with the Harbor importer, migrating the packages' newer schema fields (healthcheck setup,
loopback/loopback-only allowlist network modes, and separate verifiers that inherit the
agent image) as it reads them. Index rows without a shipped archive are rejected at convert.
"""

import tomllib
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import tomlkit
from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from huggingface_hub import HfApi, hf_hub_download
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import source_defect
from taskcompendium.importers.harbor.package import JobSettings
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from zephyr.readers import load_jsonl

from experiments.post_training.task_curation.datasets import harbor_cohorts
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat
from experiments.post_training.task_curation.task_tars import open_task_tar

DATASET = "UltraCyber"
REPO = "harness-hub/UltraCyber"
REVISION = "8bb5d94c2bdf27fccf1bb4da6fe74e9b0173a336"
SOURCE_ID = source_identifier(SourceOrigin.HARNESS_HUB, DATASET, None, None)
VERSION = "2026.12.24.1"
INDEX_FILES = ("data/train.jsonl", "data/validation.jsonl", "data/dev_100.jsonl")
TASKS_NEW_PREFIX = "tasks_new/"
ARCHIVE_SUFFIX = ".tar.gz"
README_SHA256 = "33579b12aba92519ace052f62a20796b1a5b7def6b0cb4fba04c79b2bf8201ae"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})


def license_receipt() -> LicenseReceipt:
    """The dataset card's MIT license at the pinned revision."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2026-12-24T16:30:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["mit"],
                quoted_lines=["license: mit"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


@lru_cache(maxsize=1)
def shipped_archive_ids() -> frozenset[str]:
    """The task ids the pinned repository ships an executable ``tasks_new`` archive for."""
    files = HfApi().list_repo_files(REPO, repo_type="dataset", revision=REVISION)
    return frozenset(
        path[len(TASKS_NEW_PREFIX) : -len(ARCHIVE_SUFFIX)]
        for path in files
        if path.startswith(TASKS_NEW_PREFIX) and path.endswith(ARCHIVE_SUFFIX)
    )


def _archive_path(task_id: str) -> Path:
    return Path(
        hf_hub_download(
            repo_id=REPO,
            repo_type="dataset",
            filename=f"{TASKS_NEW_PREFIX}{task_id}{ARCHIVE_SUFFIX}",
            revision=REVISION,
        )
    )


def _migrate_network_mode(environment: dict[str, Any]) -> None:
    """Rewrite loopback-only network modes to the importer's ``no-network`` mode."""
    mode = environment.get("network_mode")
    if mode == "loopback":
        environment["network_mode"] = "no-network"
    elif mode == "allowlist":
        hosts = {str(host) for host in environment.get("allowed_hosts") or environment.get("network_allow") or ()}
        if hosts <= LOOPBACK_HOSTS:
            environment["network_mode"] = "no-network"


def _migrate_healthcheck_setup(environment: dict[str, Any]) -> None:
    """Move ``environment.healthcheck`` into the importer's ``environment.setup`` command."""
    healthcheck = environment.pop("healthcheck", None)
    if healthcheck is None:
        return
    timeout = float(healthcheck.get("timeout_sec") or 600.0)
    command = str(healthcheck["command"])
    existing = environment.get("setup")
    if isinstance(existing, dict):
        command = f"{existing['command']}\n{command}"
        timeout = max(timeout, float(existing.get("timeout_sec") or timeout))
    environment["setup"] = {"command": command, "timeout_sec": timeout}


def _inherit_verifier_environment(config: dict[str, Any], environment: dict[str, Any]) -> None:
    """Give a separate verifier without its own image the agent image, workdir and network mode."""
    verifier = config.setdefault("verifier", {})
    if verifier.get("environment_mode") != "separate":
        return
    verifier_environment = verifier.setdefault("environment", {})
    verifier_environment.setdefault("docker_image", environment.get("docker_image"))
    if environment.get("workdir") is not None:
        verifier_environment.setdefault("workdir", environment["workdir"])
    verifier_environment.setdefault("network_mode", environment.get("network_mode", "no-network"))


def _normalize_package(directory: Path) -> float | None:
    """Migrate one package's task.toml for the importer and return its migrated setup timeout.

    Returns the ``environment.setup.timeout_sec`` the importer needs to configure its job, or
    ``None`` when the package declares no setup command.
    """
    path = directory / "task.toml"
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    environment = config.setdefault("environment", {})
    _migrate_network_mode(environment)
    _migrate_healthcheck_setup(environment)
    _inherit_verifier_environment(config, environment)
    path.write_text(tomlkit.dumps(config), encoding="utf-8")
    setup = environment.get("setup")
    return float(setup["timeout_sec"]) if isinstance(setup, dict) else None


def _package_from_archive(payload: bytes, task_id: str, row: RawRow) -> TaskSpec | ImportRejection:
    with TemporaryDirectory(prefix="ultracyber-package-") as root:
        extracted = Path(root) / "extract"
        extracted.mkdir()
        with open_task_tar(payload) as archive:
            archive.extractall(extracted, filter="data")
        directories = [path for path in extracted.iterdir() if path.is_dir()]
        if len(directories) != 1:
            return source_defect("malformed_task_archive", f"{task_id}: archive has {len(directories)} root directories")
        directory = directories[0]
        setup_timeout = _normalize_package(directory)
        task_row = RawRow(
            id=task_id,
            source=Source(
                dataset=row.source.dataset,
                revision=row.source.revision,
                row=task_id,
                importer_revision=row.source.importer_revision,
            ),
            data={},
        )
        return harbor_cohorts.lower_directory(directory, task_row, JobSettings(setup_timeout=setup_timeout))


def read_index(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Read one staged metadata JSONL file; Harbor task format makes Atlas dispatch shards here."""
    yield from load_jsonl(str(path))


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    task_id = str(row.data.get("task_id") or "").strip()
    if not task_id:
        return source_defect("missing_task_id", "row carries no task_id")
    if task_id not in shipped_archive_ids():
        return source_defect(
            "missing_bundle_archive",
            f"{task_id}: no executable tasks_new archive is shipped; bundle_path "
            f"{row.data.get('bundle_path')!r} is absent from the release",
        )
    payload = _archive_path(task_id).read_bytes()
    return _package_from_archive(payload, task_id, row)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.HARNESS_HUB,
                upstream_dataset=DATASET,
                upstream_name="UltraCyber",
                build_path="UltraCyber v1.2 Harbor package intake",
                family="cyber",
                tags=("agentic", "harbor", "cyber", "license:mit"),
                task_format=TaskFormat.HARBOR,
                license_receipt=license_receipt(),
                notes=(
                    "The 149 executable Harbor packages shipped in tasks_new/*.tar.gz, lowered with the "
                    "Harbor importer. The release's 6,470-row train/validation/dev_100 index includes 6,321 "
                    "rows whose bundle_path points at unshipped runs/... bundles; those rows are rejected at "
                    "convert because no instruction, environment, tests or solution ships for them."
                ),
            ),
            config=CurationRecipe(
                name="ultracyber-harbor-tasks",
                source=HfSource(REPO, REVISION, INDEX_FILES, SourceFormat.JSONL, read=read_index),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
            ),
        )
    ]
