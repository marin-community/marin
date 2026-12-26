# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineEnvs Harbor releases: MiMo-V2.6's terminal and webdev domains and Repo2RLEnv's generated environments.

Every release ships one Harbor package directory per task under ``tasks/``, so each source stages its
package directories as package archives and lowers them with the Harbor importer. The MiMo releases
express their one-time setup as an environment healthcheck, which the importer reads as a start
readiness probe; the conversion moves that command to the environment setup step, as the shipped
remote job does, so the task's shared image reaches its ready state before the agent works.

The Repo2RLEnv releases build a Python or Go repository in their Dockerfile and grade a patch with
pytest or a fail-to-pass/pass-to-pass suite. commit-runtime also ships an anti-contamination egress
guard as a Compose ``extra_hosts`` list that blackholes the hosts serving the repository's published
fix and hidden tests. The importer models neither Compose host pins nor sidecars, so the guard's host
pins become an environment setup step written into ``/etc/hosts`` and a Compose file that declares
anything else defers the task.

Several commit-runtime Go packages prefix their build with a toolchain path their base image never
creates; their build step is pointed at the image's own Go and at the toolchain ``go.mod`` names.
"""

import re
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import tomlkit
import yaml
from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.importers.harbor.config import UnsupportedHarborFeature
from taskcompendium.importers.harbor.package import JobSettings
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.harbor_cohorts import lower_directory
from experiments.post_training.task_curation.harbor_packages import package_rows
from experiments.post_training.task_curation.pipeline import CurationRecipe, HarborRepoSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat
from experiments.post_training.task_curation.task_tars import open_task_tar

MIMO_TERMINAL = "FineEnvs/MiMo-V2.6-RL-harbor-terminal"
MIMO_TERMINAL_REVISION = "b74a53f26a1c7a4070a32a2c96b0dc301dce9472"
MIMO_TERMINAL_README_SHA256 = "a49abe3e94674d6aa01e35fa8676340bce89fd18ec84bd890d62693e4089305c"
MIMO_WEBDEV = "FineEnvs/MiMo-V2.6-RL-harbor-webdev"
MIMO_WEBDEV_REVISION = "884ed0a8c1bdb0ce91498a1d7d8e39272385038f"
MIMO_WEBDEV_README_SHA256 = "674e0ad103c8e2b5146f6a19733184bc7a60c185683622bc4ec891b3e4b34486"
CLI_GYM = "FineEnvs/repo2rlenv-cli-gym"
CLI_GYM_REVISION = "bf3c054aef9ac2cf0b73df1c278cd2af0fb63a99"
CLI_GYM_LICENSES_SHA256 = "a43c6507cce60210beebd71923219ea346732fe736c02e3897f6a846974f07e1"
CODE_INSTRUCT = "FineEnvs/repo2rlenv-code-instruct"
CODE_INSTRUCT_REVISION = "76763ee6066461a63705ed6ba9caec55b2c759cd"
CODE_INSTRUCT_README_SHA256 = "dc6596735f30579bdaeb61996e483e1a51675927961e8213970400f3699c8caf"
COMMIT_RUNTIME = "FineEnvs/repo2rlenv-commit-runtime"
COMMIT_RUNTIME_REVISION = "24cba17e662625326d006b420ab6fa50f35c4bad"
COMMIT_RUNTIME_README_SHA256 = "f60dcf43e0da2cef0f408b270614aee40bb12c47d9e4f4dfed15918404edfd20"
MIMO_VERSION = "2026.12.26.1"
REPO2RLENV_VERSION = "2026.12.26.3"
RESOLVED_AT = "2026-12-26T12:00:00+00:00"
TASK_ROOT = "tasks"
COMPOSE_FILENAMES = ("docker-compose.yaml", "docker-compose.yml", "compose.yaml", "compose.yml")
GUARD_SETUP_TIMEOUT = 60.0
MISSING_GO_PATH = re.compile(r"export PATH=/usr/local/go\d+/bin:\$PATH")
GO_TOOLCHAIN_AUTO = "export GOTOOLCHAIN=auto && export PATH=$PATH:/usr/local/go/bin"


def _readme_receipt(
    source_id: str,
    repo: str,
    revision: str,
    *,
    filename: str,
    sha256: str,
    license_ids: list[str],
    quoted_lines: list[str],
    bundled_third_party: bool,
    unidentified_third_party_terms: bool = False,
) -> LicenseReceipt:
    return LicenseReceipt(
        source_id=source_id,
        dataset_id=repo,
        revision=revision,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{repo}/blob/{revision}/{filename}",
                kind="readme_license",
                sha256=sha256,
                license_ids=license_ids,
                quoted_lines=quoted_lines,
                unidentified_third_party_terms=unidentified_third_party_terms,
            )
        ],
        bundled_third_party=bundled_third_party,
        model_generated_outputs=False,
    )


def mimo_license_receipt(source_id: str, repo: str, revision: str, readme_sha256: str) -> LicenseReceipt:
    """The MiMo release card's Apache-2.0 license, whose NOTICE lists the MIT files vendored from mimoagent."""
    return _readme_receipt(
        source_id,
        repo,
        revision,
        filename="README.md",
        sha256=readme_sha256,
        license_ids=["apache-2.0"],
        quoted_lines=["license: apache-2.0"],
        bundled_third_party=True,
    )


def repo2rlenv_license_receipt(source_id: str, repo: str, revision: str, readme_sha256: str) -> LicenseReceipt:
    """The Repo2RLEnv release card's Apache-2.0 license over the mined commits it redistributes."""
    return _readme_receipt(
        source_id,
        repo,
        revision,
        filename="README.md",
        sha256=readme_sha256,
        license_ids=["apache-2.0"],
        quoted_lines=["license: apache-2.0"],
        bundled_third_party=True,
    )


def cli_gym_license_receipt() -> LicenseReceipt:
    """The CLI-Gym card's ``other`` license, whose LICENSES.md keeps each source's own terms."""
    source_id = source_identifier(SourceOrigin.FINEENVS, "repo2rlenv-cli-gym", None, None)
    return _readme_receipt(
        source_id,
        CLI_GYM,
        CLI_GYM_REVISION,
        filename="LICENSES.md",
        sha256=CLI_GYM_LICENSES_SHA256,
        license_ids=["other"],
        quoted_lines=[
            "This is a mixed-source research collection. Repository files and attributed source "
            "material retain their original licenses; this release does not relicense them."
        ],
        bundled_third_party=True,
        unidentified_third_party_terms=True,
    )


def _migrate_healthcheck_setup(directory: Path) -> float | None:
    """Move the MiMo environment healthcheck, which runs the task's one-time setup, into the setup step.

    The shipped harness runs the healthcheck once before the agent and treats its success as the task
    being ready, so the command is setup work rather than a readiness poll. The importer models a
    healthcheck as a start probe with Harbor's retry semantics, and these packages carry
    ``retries = 0``: the probe would allow no time at all for the setup it performs.
    """
    path = directory / "task.toml"
    config = tomlkit.parse(path.read_text(encoding="utf-8"))
    environment = config.get("environment")
    if environment is None:
        return None
    healthcheck = environment.pop("healthcheck", None)
    if healthcheck is None:
        return None
    if "setup" in environment:
        raise ValueError(f"{directory.name} declares both a healthcheck and a setup command")
    timeout = float(healthcheck.get("timeout_sec") or 1200.0)
    environment["setup"] = tomlkit.table()
    environment["setup"]["command"] = str(healthcheck["command"])
    environment["setup"]["timeout_sec"] = timeout
    path.write_text(tomlkit.dumps(config), encoding="utf-8")
    return timeout


def convert_mimo_package(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one MiMo package after moving its one-time healthcheck setup onto the environment."""
    with TemporaryDirectory(prefix="fineenvs-package-") as root:
        directory = Path(root) / str(row.data["name"])
        with open_task_tar(row.data["archive"]) as package:
            package.extractall(directory, filter="data")
        setup_timeout = _migrate_healthcheck_setup(directory)
        return lower_directory(directory, row, JobSettings(setup_timeout=setup_timeout))


def _egress_guard_hosts(directory: Path) -> list[str] | None:
    """Remove a Repo2RLEnv anti-contamination Compose guard and return the hosts it blackholes.

    The guard declares ``services.main.extra_hosts`` only: every listed name resolves to ``0.0.0.0``
    so an agent cannot fetch the repository's published fix or hidden tests. Harbor and the importer
    model neither host pins nor sidecars, so a file that declares any other service or setting defers
    the task rather than losing that behavior silently.
    """
    environment = directory / "environment"
    compose = next((environment / name for name in COMPOSE_FILENAMES if (environment / name).is_file()), None)
    if compose is None:
        return None
    document = yaml.safe_load(compose.read_text(encoding="utf-8")) or {}
    services = document.get("services")
    if not isinstance(services, dict) or set(services) != {"main"}:
        raise UnsupportedHarborFeature("compose_sidecar_services")
    main = services["main"] or {}
    if not isinstance(main, dict) or set(main) - {"extra_hosts"}:
        raise UnsupportedHarborFeature("compose_service_settings")
    hosts: list[str] = []
    for entry in main.get("extra_hosts") or ():
        host, separator, address = str(entry).partition(":")
        if not separator or not host or not address:
            raise UnsupportedHarborFeature("compose_extra_hosts_without_an_address")
        hosts.append(f"{address} {host}")
    compose.unlink()
    return hosts or None


def _write_host_pins(directory: Path, hosts: list[str]) -> float:
    """Append the guard's host pins to ``/etc/hosts`` from the environment setup step, as Compose does."""
    path = directory / "task.toml"
    config = tomlkit.parse(path.read_text(encoding="utf-8"))
    if "environment" not in config:
        config["environment"] = tomlkit.table()
    environment = config["environment"]
    if "setup" in environment:
        raise UnsupportedHarborFeature("compose_host_pins_on_a_package_with_its_own_setup")
    entries = " ".join(shlex.quote(line) for line in hosts)
    environment["setup"] = tomlkit.table()
    environment["setup"]["command"] = f"printf '%s\\n' {entries} >> /etc/hosts"
    environment["setup"]["timeout_sec"] = GUARD_SETUP_TIMEOUT
    path.write_text(tomlkit.dumps(config), encoding="utf-8")
    return GUARD_SETUP_TIMEOUT


def _repair_go_toolchain(directory: Path) -> None:
    """Point a Go build step at the image's toolchain instead of a version-specific path it never installs.

    Several commit-runtime packages prefix the build with ``export PATH=/usr/local/go125/bin:$PATH``, a
    directory their ``golang:1.23`` base does not create, and then run ``go mod download`` against a
    module that requires a newer toolchain. Letting Go fetch the version ``go.mod`` names, as the other
    packages' Dockerfiles already do, builds the same commit with the toolchain it asks for.
    """
    dockerfile = directory / "environment" / "Dockerfile"
    if not dockerfile.is_file():
        return
    text = dockerfile.read_text(encoding="utf-8")
    if "go mod download" not in text or not MISSING_GO_PATH.search(text):
        return
    dockerfile.write_text(MISSING_GO_PATH.sub(GO_TOOLCHAIN_AUTO, text), encoding="utf-8")


def convert_repo2rlenv_package(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one Repo2RLEnv package, keeping its anti-contamination host pins as environment setup."""
    try:
        with TemporaryDirectory(prefix="fineenvs-package-") as root:
            directory = Path(root) / str(row.data["name"])
            with open_task_tar(row.data["archive"]) as package:
                package.extractall(directory, filter="data")
            hosts = _egress_guard_hosts(directory)
            setup_timeout = _write_host_pins(directory, hosts) if hosts else None
            _repair_go_toolchain(directory)
            return lower_directory(directory, row, JobSettings(setup_timeout=setup_timeout))
    except UnsupportedHarborFeature as error:
        return ImportRejection(kind=ImportFailureKind.UNSUPPORTED, reason="harbor_feature", detail=error.reason)


def _recipe(
    *,
    dataset: str,
    repo: str,
    revision: str,
    upstream_name: str,
    family: str,
    tags: tuple[str, ...],
    notes: str,
    recipe_name: str,
    version: str,
    convert: Any,
    license_receipt: LicenseReceipt,
) -> RlDataSource[CurationRecipe]:
    info = SourceInfo(
        data_restriction=DataRestriction.OPEN,
        origin=SourceOrigin.FINEENVS,
        upstream_dataset=dataset,
        upstream_name=upstream_name,
        upstream_url=huggingface_dataset_url(repo, revision),
        family=family,
        build_path="Harbor package directories staged from the pinned repository",
        tags=tags,
        task_format=TaskFormat.HARBOR,
        license_receipt=license_receipt,
        notes=notes,
    )
    return RlDataSource(
        info=info,
        config=CurationRecipe(
            name=recipe_name,
            version=version,
            source=HarborRepoSource(repo, revision, read=package_rows, root=TASK_ROOT),
            convert=convert,
            intended_use=IntendedUse.TRAIN,
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        _recipe(
            dataset="MiMo-V2.6-RL-harbor-terminal",
            repo=MIMO_TERMINAL,
            revision=MIMO_TERMINAL_REVISION,
            upstream_name="MiMo-V2.6-RL Terminal (Harbor)",
            family="terminal",
            tags=("agentic", "harbor", "terminal"),
            notes=(
                "The 64 terminal-domain environments Xiaomi's MiMo-V2.6 trained on, shipped as Harbor "
                "tasks whose own pytest suite and anti-hack guard grade each attempt."
            ),
            recipe_name="fineenvs-mimo-harbor-terminal",
            version=MIMO_VERSION,
            convert=convert_mimo_package,
            license_receipt=mimo_license_receipt(
                source_identifier(SourceOrigin.FINEENVS, "MiMo-V2.6-RL-harbor-terminal", None, None),
                MIMO_TERMINAL,
                MIMO_TERMINAL_REVISION,
                MIMO_TERMINAL_README_SHA256,
            ),
        ),
        _recipe(
            dataset="MiMo-V2.6-RL-harbor-webdev",
            repo=MIMO_WEBDEV,
            revision=MIMO_WEBDEV_REVISION,
            upstream_name="MiMo-V2.6-RL Webdev (Harbor)",
            family="web-dev",
            tags=("agentic", "harbor", "webdev", "llm-judge", "vision"),
            notes=(
                "The 2,093 webdev environments Xiaomi's MiMo-V2.6 trained on, shipped as Harbor tasks. "
                "The task's verifier renders the delivered site and scores it with a fixed vision judge."
            ),
            recipe_name="fineenvs-mimo-harbor-webdev",
            version=MIMO_VERSION,
            convert=convert_mimo_package,
            license_receipt=mimo_license_receipt(
                source_identifier(SourceOrigin.FINEENVS, "MiMo-V2.6-RL-harbor-webdev", None, None),
                MIMO_WEBDEV,
                MIMO_WEBDEV_REVISION,
                MIMO_WEBDEV_README_SHA256,
            ),
        ),
        _recipe(
            dataset="repo2rlenv-cli-gym",
            repo=CLI_GYM,
            revision=CLI_GYM_REVISION,
            upstream_name="Repo2RLEnv CLI-Gym",
            family="terminal",
            tags=("agentic", "harbor", "terminal", "repo2rlenv"),
            notes=(
                "25 repository-repair environments generated by Repo2RLEnv's owned CLI-Gym recipe, each "
                "delivered with its learner sandbox, reference solution and deterministic verifier."
            ),
            recipe_name="fineenvs-repo2rlenv-cli-gym",
            version=REPO2RLENV_VERSION,
            convert=convert_repo2rlenv_package,
            license_receipt=cli_gym_license_receipt(),
        ),
        _recipe(
            dataset="repo2rlenv-code-instruct",
            repo=CODE_INSTRUCT,
            revision=CODE_INSTRUCT_REVISION,
            upstream_name="Repo2RLEnv code-instruct",
            family="swe-repo",
            tags=("agentic", "harbor", "code", "repo2rlenv"),
            notes=(
                "100 feature-implementation environments mined from merged commits in five permissively "
                "licensed Python repositories, graded by the task's own pytest suite."
            ),
            recipe_name="fineenvs-repo2rlenv-code-instruct",
            version=REPO2RLENV_VERSION,
            convert=convert_repo2rlenv_package,
            license_receipt=repo2rlenv_license_receipt(
                source_identifier(SourceOrigin.FINEENVS, "repo2rlenv-code-instruct", None, None),
                CODE_INSTRUCT,
                CODE_INSTRUCT_REVISION,
                CODE_INSTRUCT_README_SHA256,
            ),
        ),
        _recipe(
            dataset="repo2rlenv-commit-runtime",
            repo=COMMIT_RUNTIME,
            revision=COMMIT_RUNTIME_REVISION,
            upstream_name="Repo2RLEnv commit-runtime",
            family="swe-repo",
            tags=("agentic", "harbor", "code", "repo2rlenv"),
            notes=(
                "100 runtime-defect environments mined from merged commits in 22 permissively licensed "
                "Python and Go repositories, graded by fail-to-pass and pass-to-pass test execution. Each "
                "task's Compose anti-contamination host pins are written to /etc/hosts by its setup step, and "
                "the Go packages that name a toolchain path their base image never creates build with the "
                "image's Go and the toolchain their go.mod requests."
            ),
            recipe_name="fineenvs-repo2rlenv-commit-runtime",
            version=REPO2RLENV_VERSION,
            convert=convert_repo2rlenv_package,
            license_receipt=repo2rlenv_license_receipt(
                source_identifier(SourceOrigin.FINEENVS, "repo2rlenv-commit-runtime", None, None),
                COMMIT_RUNTIME,
                COMMIT_RUNTIME_REVISION,
                COMMIT_RUNTIME_README_SHA256,
            ),
        ),
    ]
