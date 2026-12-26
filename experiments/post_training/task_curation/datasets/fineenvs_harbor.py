# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineEnvs' released Harbor task repositories, lowered with the Harbor importer.

``MiMo-V2.6-RL-harbor-{code,music}`` publish one complete Harbor package per task under ``tasks/``:
a digest-pinned base image, the agent instruction, the release's one-time setup and its own verifier.
Each package is staged as an archive by ``HarborRepoSource`` and lowered unchanged, keeping the pinned
image, replaying the idempotent start healthcheck as the sandbox's setup command and keeping the
package's own tests as the grader. ``MiMo-V2.6-RL-harbor-general`` declares workplace MCP servers that
only a Compose service group can serve, so the importer rejects every one of its packages as an
unsupported Harbor feature and the stage records the source as all rows rejected.
``fineproof-envs-train`` grades proofs with an external rubric judge whose key lives on the host; its
verifier reads host-valued ``JUDGE_*`` variables that a stage wave cannot supply, so its packages are
deferred rather than graded without their own judge. The audit retains every rejection's reason and
the source's card, license and NOTICE digests.
"""

import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

import tomlkit
from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import unsupported
from taskcompendium.importers.harbor.config import HarborTaskConfig, parse_task_config
from taskcompendium.importers.harbor.package import JobSettings
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.harbor_cohorts import REGISTRY_HOSTS, lower_directory
from experiments.post_training.task_curation.harbor_packages import package_rows
from experiments.post_training.task_curation.pipeline import CurationRecipe, HarborRepoSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat
from experiments.post_training.task_curation.task_tars import open_task_tar

VERSION = "2026.12.26.1"
HOST_VALUE = "${"
"""A Harbor ``${VAR}`` reference is resolved on the host that starts the trial, never inside a sandbox."""

MIMO_CODE = "FineEnvs/MiMo-V2.6-RL-harbor-code"
MIMO_CODE_DATASET = "MiMo-V2.6-RL-harbor-code"
MIMO_CODE_REVISION = "cf87dbe426ae26d15ca416ec599e549f65f84249"
MIMO_CODE_README_SHA256 = "a34cdcad21078578e5c23e8c5f0931a798ba7ddaa369916b4449ef16b78d1af7"
MIMO_GENERAL = "FineEnvs/MiMo-V2.6-RL-harbor-general"
MIMO_GENERAL_DATASET = "MiMo-V2.6-RL-harbor-general"
MIMO_GENERAL_REVISION = "85c8884bb32b82d5a2f39bb1044bffd8d5d574f1"
MIMO_GENERAL_README_SHA256 = "32e4864a2b8c610c5e73e6448afddae52f494fca58eb141e9b797c3ee6bd95d3"
MIMO_MUSIC = "FineEnvs/MiMo-V2.6-RL-harbor-music"
MIMO_MUSIC_DATASET = "MiMo-V2.6-RL-harbor-music"
MIMO_MUSIC_REVISION = "9873f056511ff67817d29abb8b788ce0780441c9"
MIMO_MUSIC_README_SHA256 = "f5c38c4f8dbb7bfa632f5c3b7a64c3a4309b270f2b6c613535fd0583dea30572"
MIMO_LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
MIMO_AGENT_LICENSE_SHA256 = "32bd919b8f54478499e6a57281bdf6136be6fe4e4e8ded0a66307470dc49d076"
MIMO_LICENSE_QUOTE = "Apache License Version 2.0"
MIMO_AGENT_LICENSE_QUOTE = "MIT License"
FINEPROOF = "FineEnvs/fineproof-envs-train"
FINEPROOF_DATASET = "fineproof-envs-train"
FINEPROOF_REVISION = "c441807017d67c8121b1f1e0dc7a6be8d2e09964"
FINEPROOF_README_SHA256 = "8dfbfb08f8bc91552ead7cbf1b89300debe0bcbd924e99c696c8d64a0bc0a56f"
FINEPROOF_LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
TASKS_ROOT = "tasks"


def _license_file(repo: str, revision: str, name: str, sha256: str, license_id: str, quote: str) -> LicenseEvidence:
    return LicenseEvidence(
        url=f"https://huggingface.co/datasets/{repo}/blob/{revision}/{name}",
        kind="licence_file",
        sha256=sha256,
        license_ids=[license_id],
        quoted_lines=[quote],
    )


def _readme_license(repo: str, revision: str, sha256: str, quote: str) -> LicenseEvidence:
    return LicenseEvidence(
        url=f"https://huggingface.co/datasets/{repo}/blob/{revision}/README.md",
        kind="readme_license",
        sha256=sha256,
        license_ids=["apache-2.0"],
        quoted_lines=[quote],
    )


def mimo_license_receipt(dataset: str, repo: str, revision: str, readme_sha256: str) -> LicenseReceipt:
    """The dataset card's Apache-2.0 license and the MIT files vendored from Xiaomi's harness."""
    return LicenseReceipt(
        source_id=source_identifier(SourceOrigin.FINEENVS, dataset, None, None),
        dataset_id=repo,
        revision=revision,
        resolved_at="2026-12-26T06:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            _readme_license(repo, revision, readme_sha256, "license: apache-2.0"),
            _license_file(repo, revision, "LICENSE", MIMO_LICENSE_SHA256, "apache-2.0", MIMO_LICENSE_QUOTE),
            _license_file(
                repo,
                revision,
                "LICENSE-mimoagent.md",
                MIMO_AGENT_LICENSE_SHA256,
                "mit",
                MIMO_AGENT_LICENSE_QUOTE,
            ),
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def fineproof_license_receipt() -> LicenseReceipt:
    """The dataset card's Apache-2.0 license and its Apache-2.0 LICENSE at the pin."""
    return LicenseReceipt(
        source_id=source_identifier(SourceOrigin.FINEENVS, FINEPROOF_DATASET, None, None),
        dataset_id=FINEPROOF,
        revision=FINEPROOF_REVISION,
        resolved_at="2026-12-26T06:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            _readme_license(FINEPROOF, FINEPROOF_REVISION, FINEPROOF_README_SHA256, "license: apache-2.0"),
            _license_file(
                FINEPROOF, FINEPROOF_REVISION, "LICENSE", FINEPROOF_LICENSE_SHA256, "apache-2.0", MIMO_LICENSE_QUOTE
            ),
        ],
        bundled_third_party=False,
        model_generated_outputs=True,
    )


def host_verifier_variables(config: HarborTaskConfig) -> list[str]:
    """The verifier variables whose value is read from the host that starts the trial."""
    variables = {name: value for name, value in config.verifier.env.items()}
    if config.verifier.environment is not None:
        variables.update(config.verifier.environment.env)
    return sorted(name for name, value in variables.items() if HOST_VALUE in value)


def migrate_healthcheck_setup(directory: Path) -> float | None:
    """Run a package's one-time start healthcheck as the sandbox's setup command.

    MiMo writes its whole one-time setup into ``[environment.healthcheck]`` and sets ``retries = 0``, which
    Harbor reads as a single start check. The importer models a healthcheck as a bounded start-readiness
    poll, which cannot express zero retries, and the check is idempotent setup rather than a readiness
    probe, so it moves to ``[environment].setup`` and its timeout becomes the job's setup timeout.
    Returns the declared setup timeout, or ``None`` when the package declares no setup.
    """
    path = directory / "task.toml"
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    environment = config.setdefault("environment", {})
    healthcheck = environment.pop("healthcheck", None)
    setup = environment.get("setup")
    command = str(setup["command"]) if isinstance(setup, dict) else None
    timeout = float(setup["timeout_sec"]) if isinstance(setup, dict) else None
    if healthcheck is not None:
        check = str(healthcheck["command"])
        command = check if command is None else f"{command}\n{check}"
        timeout = max(timeout or 0.0, float(healthcheck.get("timeout_sec") or 600.0))
    if command is not None:
        environment["setup"] = {"command": command, "timeout_sec": timeout}
    path.write_text(tomlkit.dumps(config), encoding="utf-8")
    return timeout


def _extracted_package(row: RawRow, root: Path) -> Path:
    directory = root / row.data["name"]
    with open_task_tar(row.data["archive"]) as package:
        package.extractall(directory, filter="data")
    return directory


def convert_mimo(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one MiMo package with its one-time setup healthcheck replayed as the sandbox setup."""
    with TemporaryDirectory(prefix="mimo-package-") as root:
        directory = _extracted_package(row, Path(root))
        setup_timeout = migrate_healthcheck_setup(directory)
        return lower_directory(directory, row, JobSettings(setup_timeout=setup_timeout))


def convert_fineproof(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one proof package unless its verifier needs a host judge credential this stage cannot supply."""
    with TemporaryDirectory(prefix="fineproof-package-") as root:
        directory = _extracted_package(row, Path(root))
        variables = host_verifier_variables(parse_task_config(directory))
        if variables:
            return unsupported(
                "verifier_host_credential",
                f"{row.data['name']}: the verifier reads {', '.join(variables)} from the host that starts the "
                "trial, and no stage wave supplies a rubric-judge credential",
            )
        return lower_directory(directory, row)


def _mimo_source(
    dataset: str,
    repo: str,
    revision: str,
    readme_sha256: str,
    *,
    name: str,
    family: str,
    tags: tuple[str, ...],
    notes: str,
) -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.FINEENVS,
            upstream_dataset=dataset,
            upstream_name=dataset,
            upstream_url=huggingface_dataset_url(repo, revision),
            family=family,
            task_format=TaskFormat.HARBOR,
            build_path="Harbor task packages staged from the pinned repository",
            tags=("agentic", "harbor", *tags, "license:apache-2.0"),
            license_receipt=mimo_license_receipt(dataset, repo, revision, readme_sha256),
            notes=notes,
        ),
        config=CurationRecipe(
            name=name,
            version=VERSION,
            source=HarborRepoSource(repo, revision, read=package_rows, root=TASKS_ROOT),
            convert=convert_mimo,
            intended_use=IntendedUse.TRAIN,
            web_hosts=REGISTRY_HOSTS,
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        _mimo_source(
            MIMO_CODE_DATASET,
            MIMO_CODE,
            MIMO_CODE_REVISION,
            MIMO_CODE_README_SHA256,
            name="fineenvs-mimo-code",
            family="code-swe",
            tags=("code", "swe"),
            notes=(
                "2,698 repository-issue tasks from the Code domain of Xiaomi's MiMo-V2.6-RL, each lowered from "
                "the release's Harbor package: the digest-pinned repository image, the agent instruction, the "
                "harness setup replayed as start readiness, and the hidden test patch the task's own test "
                "command applies for a deterministic 1/0 reward. The reference agent's answer-leak blocklist "
                "stays part of the package's setup."
            ),
        ),
        _mimo_source(
            MIMO_GENERAL_DATASET,
            MIMO_GENERAL,
            MIMO_GENERAL_REVISION,
            MIMO_GENERAL_README_SHA256,
            name="fineenvs-mimo-general",
            family="workplace-mcp",
            tags=("tool-use", "mcp", "enterprise"),
            notes=(
                "925 simulated-workplace tasks from the General domain of Xiaomi's MiMo-V2.6-RL. Every package "
                "declares local MCP servers in [environment.mcp_servers]; the Harbor importer serves MCP only "
                "through a Compose sidecar group, and these packages ship no Compose file, so every row is "
                "deferred as an unsupported Harbor feature."
            ),
        ),
        _mimo_source(
            MIMO_MUSIC_DATASET,
            MIMO_MUSIC,
            MIMO_MUSIC_REVISION,
            MIMO_MUSIC_README_SHA256,
            name="fineenvs-mimo-music",
            family="music",
            tags=("music", "abc-notation"),
            notes=(
                "1,000 ABC-notation composition tasks from the Music domain of Xiaomi's MiMo-V2.6-RL, each "
                "lowered from the release's Harbor package: the digest-pinned Python image, the brief, the "
                "harness setup replayed as start readiness, and Xiaomi's deterministic feature scorer with its "
                "validity gate as the grader."
            ),
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.FINEENVS,
                upstream_dataset=FINEPROOF_DATASET,
                upstream_name=FINEPROOF_DATASET,
                upstream_url=huggingface_dataset_url(FINEPROOF, FINEPROOF_REVISION),
                family="olympiad-proof",
                task_format=TaskFormat.HARBOR,
                build_path="Harbor task packages staged from the pinned repository",
                tags=("agentic", "harbor", "math", "proof", "license:apache-2.0"),
                license_receipt=fineproof_license_receipt(),
                notes=(
                    "5,073 olympiad proof tasks from lm-provers/FineProofs-RL, each a Harbor package with the "
                    "problem, a sympy sandbox and the release's reference proof. Its verifier grades the proof "
                    "0-7 with an external rubric judge whose JUDGE_API_KEY is read from the host, so every "
                    "package is deferred as verifier_host_credential rather than graded without its own judge."
                ),
            ),
            config=CurationRecipe(
                name="fineenvs-fineproof-train",
                version=VERSION,
                source=HarborRepoSource(FINEPROOF, FINEPROOF_REVISION, read=package_rows, root=TASKS_ROOT),
                convert=convert_fineproof,
                intended_use=IntendedUse.TRAIN,
                web_hosts=REGISTRY_HOSTS,
            ),
            pipeline=process_rows,
        ),
    ]
