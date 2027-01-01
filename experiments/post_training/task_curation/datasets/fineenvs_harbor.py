# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineEnvs' released Harbor task repositories, lowered with the Harbor importer.

``MiMo-V2.6-RL-harbor-{code,general,music,terminal,webdev}`` publish one complete Harbor package per
task under ``tasks/``: a digest-pinned base image, the agent instruction, the release's one-time setup
and its own verifier. Each package is staged as an archive by ``HarborRepoSource`` and lowered with the
Harbor importer, keeping the pinned image, replaying the idempotent start healthcheck as the sandbox's
setup command and keeping the package's own tests as the grader. ``MiMo-V2.6-RL-harbor-general``
declares workplace MCP servers that only a Compose service group can serve, so the importer rejects
every one of its packages as an unsupported Harbor feature and the stage records the source as all rows
rejected. ``fineproof-envs-train`` grades proofs with an external rubric judge whose key lives on the
host; its verifier reads host-valued ``JUDGE_*`` variables that a stage wave cannot supply, so its
packages are deferred rather than graded without their own judge. Every receipt pins the source's card,
its LICENSE and the vendored MIT license it bundles.

The Repo2RLEnv releases ship one package directory per task too: each builds a Python or Go repository
in its Dockerfile and grades a patch with pytest or a fail-to-pass/pass-to-pass suite. commit-runtime
also ships an anti-contamination egress guard as a Compose ``extra_hosts`` list that blackholes the
hosts serving the repository's published fix and hidden tests. The importer models neither Compose host
pins nor sidecars, so the guard's host pins become an environment setup step written into
``/etc/hosts`` and a Compose file that declares anything else defers the task.
"""

import re
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory

import tomlkit
import yaml
from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import (
    LICENSE_REGISTRY_ISSUE,
    LICENSE_RESOLVER_VERSION,
    TASK_LICENSE_FILE_KIND,
    LicenseDecision,
    LicenseDecisionKind,
    LicenseEvidence,
    LicenseReceipt,
)
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import unsupported
from taskcompendium.importers.harbor.config import UnsupportedHarborFeature
from taskcompendium.importers.harbor.package import JobSettings
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.harbor_cohorts import (
    REGISTRY_HOSTS,
    convert_package,
    convert_package_with_shared_bases,
    host_verifier_variables,
    lower_directory,
    migrate_healthcheck_setup,
    package_config,
)
from experiments.post_training.task_curation.harbor_packages import extract_package, package_rows
from experiments.post_training.task_curation.pipeline import Converter, CurationRecipe, HarborRepoSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

VERSION = "2026.12.26.1"
"""The MiMo and fineproof releases' converter revision."""
REPO2RLENV_VERSION = "2026.12.26.3"
"""The Repo2RLEnv releases' converter revision, which carries their host-pin and toolchain lowering."""
RESOLVED_AT = "2026-12-26T06:00:00+00:00"
"""When the MiMo code, general and music receipts and fineproof's were resolved."""
LATER_RESOLVED_AT = "2026-12-26T12:00:00+00:00"
"""When the MiMo terminal and webdev receipts and the Repo2RLEnv receipts were resolved."""
TASKS_ROOT = "tasks"
COMPOSE_FILENAMES = ("docker-compose.yaml", "docker-compose.yml", "compose.yaml", "compose.yml")
GUARD_SETUP_TIMEOUT = 60.0
MISSING_GO_PATH = re.compile(r"export PATH=/usr/local/go\d+/bin:\$PATH")
GO_TOOLCHAIN_AUTO = "export GOTOOLCHAIN=auto && export PATH=$PATH:/usr/local/go/bin"

MIMO_CODE_DATASET = "MiMo-V2.6-RL-harbor-code"
MIMO_CODE_REVISION = "cf87dbe426ae26d15ca416ec599e549f65f84249"
MIMO_CODE_README_SHA256 = "a34cdcad21078578e5c23e8c5f0931a798ba7ddaa369916b4449ef16b78d1af7"
MIMO_GENERAL_DATASET = "MiMo-V2.6-RL-harbor-general"
MIMO_GENERAL_REVISION = "85c8884bb32b82d5a2f39bb1044bffd8d5d574f1"
MIMO_GENERAL_README_SHA256 = "32e4864a2b8c610c5e73e6448afddae52f494fca58eb141e9b797c3ee6bd95d3"
MIMO_MUSIC_DATASET = "MiMo-V2.6-RL-harbor-music"
MIMO_MUSIC_REVISION = "9873f056511ff67817d29abb8b788ce0780441c9"
MIMO_MUSIC_README_SHA256 = "f5c38c4f8dbb7bfa632f5c3b7a64c3a4309b270f2b6c613535fd0583dea30572"
MIMO_TERMINAL_DATASET = "MiMo-V2.6-RL-harbor-terminal"
MIMO_TERMINAL_REVISION = "b74a53f26a1c7a4070a32a2c96b0dc301dce9472"
MIMO_TERMINAL_README_SHA256 = "a49abe3e94674d6aa01e35fa8676340bce89fd18ec84bd890d62693e4089305c"
MIMO_WEBDEV_DATASET = "MiMo-V2.6-RL-harbor-webdev"
MIMO_WEBDEV_REVISION = "884ed0a8c1bdb0ce91498a1d7d8e39272385038f"
MIMO_WEBDEV_README_SHA256 = "674e0ad103c8e2b5146f6a19733184bc7a60c185683622bc4ec891b3e4b34486"
MIMO_LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
MIMO_AGENT_LICENSE_SHA256 = "32bd919b8f54478499e6a57281bdf6136be6fe4e4e8ded0a66307470dc49d076"
APACHE_LICENSE_QUOTE = "Apache License Version 2.0"
MIMO_AGENT_LICENSE_QUOTE = "MIT License"
FINEPROOF_DATASET = "fineproof-envs-train"
FINEPROOF_REVISION = "c441807017d67c8121b1f1e0dc7a6be8d2e09964"
FINEPROOF_README_SHA256 = "8dfbfb08f8bc91552ead7cbf1b89300debe0bcbd924e99c696c8d64a0bc0a56f"
FINEPROOF_LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
CLI_GYM_DATASET = "repo2rlenv-cli-gym"
CLI_GYM_REVISION = "bf3c054aef9ac2cf0b73df1c278cd2af0fb63a99"
CLI_GYM_LICENSES_SHA256 = "a43c6507cce60210beebd71923219ea346732fe736c02e3897f6a846974f07e1"
CODE_INSTRUCT_DATASET = "repo2rlenv-code-instruct"
CODE_INSTRUCT_REVISION = "76763ee6066461a63705ed6ba9caec55b2c759cd"
CODE_INSTRUCT_README_SHA256 = "dc6596735f30579bdaeb61996e483e1a51675927961e8213970400f3699c8caf"
COMMIT_RUNTIME_DATASET = "repo2rlenv-commit-runtime"
COMMIT_RUNTIME_REVISION = "24cba17e662625326d006b420ab6fa50f35c4bad"
COMMIT_RUNTIME_README_SHA256 = "f60dcf43e0da2cef0f408b270614aee40bb12c47d9e4f4dfed15918404edfd20"
TASKSMITH_DATASET = "HF_ML_Tasksmith"
TASKSMITH_REVISION = "3c63c8b059d734fe74f932101f44dd0b16e7ee26"
TASKSMITH_README_SHA256 = "45a80d2789a58dc399471338610dd8c0f748067fe06ed9fa7aae1e509909db1d"
TASKSMITH_LICENSES_SHA256 = "95b7298faecec8bbf95697eeac6c1975ee0405c757800c55a0580704e8d1aa00"
TASKSMITH_VERSION = "2027.01.01.1"
TASKSMITH_LICENSE_SHA256S = (
    (
        "1bf614b1fdc40fbd344aa58d00d17d5fd0d252ea333a05be018a38959c8b2998",
        "tasks/tasksmith-03a6a091b12f/environment/source/LICENSE",
    ),
    (
        "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
        "tasks/tasksmith-0d2d1e298e86/environment/source/LICENSE",
    ),
    (
        "77fd4710def9ec3c0f6225800e0235f15a425abd4a8b03559127fcd782612049",
        "tasks/tasksmith-333d8be2d5aa/environment/source/LICENSE",
    ),
    (
        "f9e2070c247517b1ddf65f7b11b393484a18da91a958fd18a97bd0f241c3125c",
        "tasks/tasksmith-7bc616ce49d7/environment/source/LICENSE",
    ),
)


def repository(dataset: str) -> str:
    """The FineEnvs Hugging Face repository that ships one release."""
    return f"FineEnvs/{dataset}"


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


def _card_receipt(
    dataset: str,
    revision: str,
    *,
    resolved_at: str,
    filename: str,
    sha256: str,
    license_ids: list[str],
    quoted_lines: list[str],
    unidentified_third_party_terms: bool = False,
) -> LicenseReceipt:
    repo = repository(dataset)
    return LicenseReceipt(
        source_id=source_identifier(SourceOrigin.FINEENVS, dataset, None, None),
        dataset_id=repo,
        revision=revision,
        resolved_at=resolved_at,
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
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def mimo_license_receipt(dataset: str, revision: str, readme_sha256: str) -> LicenseReceipt:
    """The dataset card's Apache-2.0 license and the MIT files vendored from Xiaomi's harness."""
    repo = repository(dataset)
    return LicenseReceipt(
        source_id=source_identifier(SourceOrigin.FINEENVS, dataset, None, None),
        dataset_id=repo,
        revision=revision,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            _readme_license(repo, revision, readme_sha256, "license: apache-2.0"),
            _license_file(repo, revision, "LICENSE", MIMO_LICENSE_SHA256, "apache-2.0", APACHE_LICENSE_QUOTE),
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


def apache_card_receipt(dataset: str, revision: str, readme_sha256: str) -> LicenseReceipt:
    """An Apache-2.0 release card over content whose upstream sources are permissively licensed."""
    return _card_receipt(
        dataset,
        revision,
        resolved_at=LATER_RESOLVED_AT,
        filename="README.md",
        sha256=readme_sha256,
        license_ids=["apache-2.0"],
        quoted_lines=["license: apache-2.0"],
    )


def fineproof_license_receipt() -> LicenseReceipt:
    """The dataset card's Apache-2.0 license and its Apache-2.0 LICENSE at the pin."""
    return LicenseReceipt(
        source_id=source_identifier(SourceOrigin.FINEENVS, FINEPROOF_DATASET, None, None),
        dataset_id=repository(FINEPROOF_DATASET),
        revision=FINEPROOF_REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            _readme_license(
                repository(FINEPROOF_DATASET),
                FINEPROOF_REVISION,
                FINEPROOF_README_SHA256,
                "license: apache-2.0",
            ),
            _license_file(
                repository(FINEPROOF_DATASET),
                FINEPROOF_REVISION,
                "LICENSE",
                FINEPROOF_LICENSE_SHA256,
                "apache-2.0",
                APACHE_LICENSE_QUOTE,
            ),
        ],
        bundled_third_party=False,
        model_generated_outputs=True,
    )


def cli_gym_license_receipt() -> LicenseReceipt:
    """The CLI-Gym card's ``other`` license, whose LICENSES.md keeps each source's own terms."""
    return _card_receipt(
        CLI_GYM_DATASET,
        CLI_GYM_REVISION,
        resolved_at=LATER_RESOLVED_AT,
        filename="LICENSES.md",
        sha256=CLI_GYM_LICENSES_SHA256,
        license_ids=["other"],
        quoted_lines=[
            "This is a mixed-source research collection. Repository files and attributed source "
            "material retain their original licenses; this release does not relicense them."
        ],
        unidentified_third_party_terms=True,
    )


def tasksmith_license_receipt() -> LicenseReceipt:
    """The mixed-source card, its 100/100 Apache-2.0 per-item LICENSE files, and the per-item ruling.

    The card declares ``other`` (mixed-source). Every one of the 50 tasks bundles an Apache-2.0
    LICENSE in both its learner and verifier source trees (100 files, four distinct SHA-256
    digests), so the repaired ingest-time provenance is Apache-2.0 under the 2026-12-29
    per-item attribution ruling.
    """
    source_id = source_identifier(SourceOrigin.FINEENVS, TASKSMITH_DATASET, None, None)
    repo = repository(TASKSMITH_DATASET)
    base = f"https://huggingface.co/datasets/{repo}/blob/{TASKSMITH_REVISION}"
    evidence = [
        LicenseEvidence(
            url=f"{base}/README.md",
            kind="readme_license",
            sha256=TASKSMITH_README_SHA256,
            license_ids=["other"],
            quoted_lines=["license: other"],
        ),
        LicenseEvidence(
            url=f"{base}/LICENSES.md",
            kind="license_notice",
            sha256=TASKSMITH_LICENSES_SHA256,
            license_ids=["other"],
            quoted_lines=[
                "This is a mixed-source research collection. Repository files and attributed source material "
                "retain their original licenses; this release does not relicense them."
            ],
        ),
    ]
    for sha256, path in TASKSMITH_LICENSE_SHA256S:
        evidence.append(
            LicenseEvidence(
                url=f"{base}/{path}",
                kind=TASK_LICENSE_FILE_KIND,
                sha256=sha256,
                license_ids=["apache-2.0"],
                quoted_lines=["Apache License", "Version 2.0, January 2004"],
            )
        )
    decision = LicenseDecision(
        kind=LicenseDecisionKind.EXCEPTION,
        approved=True,
        who="atlas-rulings: davinci-dev-mixed-per-item-20261229",
        when="2026-12-29T00:00:00+00:00",
        source_id=source_id,
        dataset_id=repo,
        revision=TASKSMITH_REVISION,
        scope=["train"],
        rationale=(
            "Mixed-source card repaired per item at ingest: all 50 tasks ship Apache-2.0 LICENSE files "
            "(100 files, 4 distinct SHA-256 digests) and derive from the Apache-2.0 Hugging Face "
            "library repositories (transformers, trl, peft, diffusers, accelerate)."
        ),
        evidence_urls=[f"{base}/LICENSES.md", f"{base}/{TASKSMITH_LICENSE_SHA256S[0][1]}"],
        issue_url=LICENSE_REGISTRY_ISSUE,
    )
    return LicenseReceipt(
        source_id=source_id,
        dataset_id=repo,
        revision=TASKSMITH_REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=evidence,
        bundled_third_party=True,
        model_generated_outputs=False,
        decisions=[decision],
    )


def convert_mimo(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one MiMo package with its one-time setup healthcheck replayed as the sandbox setup."""
    with TemporaryDirectory(prefix="mimo-package-") as root:
        directory = Path(root) / str(row.data["name"])
        extract_package(row.data["archive"], directory)
        setup_timeout = migrate_healthcheck_setup(directory)
        return lower_directory(directory, row, JobSettings(setup_timeout=setup_timeout))


def convert_fineproof(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one proof package unless its verifier needs a host judge credential this stage cannot supply."""
    variables = host_verifier_variables(package_config(row.data["archive"]))
    if variables:
        return unsupported(
            "verifier_host_credential",
            f"{row.data['name']}: the verifier reads {', '.join(variables)} from the host that starts the "
            "trial, and no stage wave supplies a rubric-judge credential",
        )
    return convert_package(row, _context)


def _egress_guard_host_pins(directory: Path) -> list[str] | None:
    """Remove a Repo2RLEnv anti-contamination Compose guard and return its ``/etc/hosts`` lines.

    The guard declares ``services.main.extra_hosts`` only: every listed name resolves to ``0.0.0.0``
    so an agent cannot fetch the repository's published fix or hidden tests. The importer models
    neither host pins nor sidecars, so a file that declares any other service or setting defers the
    task rather than losing that behavior silently.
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
    pins: list[str] = []
    for entry in main.get("extra_hosts") or ():
        host, separator, address = str(entry).partition(":")
        if not separator or not host or not address:
            raise UnsupportedHarborFeature("compose_extra_hosts_without_an_address")
        pins.append(f"{address} {host}")
    compose.unlink()
    return pins or None


def _write_host_pins(directory: Path, pins: list[str]) -> float:
    """Append the guard's host pins to ``/etc/hosts`` from the environment setup step, as Compose does.

    Returns the setup timeout the caller passes to the importer's job settings.
    """
    path = directory / "task.toml"
    config = tomlkit.parse(path.read_text(encoding="utf-8"))
    if "environment" not in config:
        config["environment"] = tomlkit.table()
    environment = config["environment"]
    if "setup" in environment:
        raise UnsupportedHarborFeature("compose_host_pins_on_a_package_with_its_own_setup")
    entries = " ".join(shlex.quote(pin) for pin in pins)
    environment["setup"] = tomlkit.table()
    environment["setup"]["command"] = f"printf '%s\\n' {entries} >> /etc/hosts"
    environment["setup"]["timeout_sec"] = GUARD_SETUP_TIMEOUT
    path.write_text(tomlkit.dumps(config), encoding="utf-8")
    return GUARD_SETUP_TIMEOUT


def _repair_go_toolchain(directory: Path) -> None:
    """Point a Go build step at the image's Go and at the toolchain version ``go.mod`` requires.

    Some packages prefix the build with ``export PATH=/usr/local/goNNN/bin:$PATH``, a directory their
    base image never creates, which leaves Go at the image's older version and fails on the module's
    version requirement. ``GOTOOLCHAIN=auto`` fetches the requested version, as sibling packages do.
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
        with TemporaryDirectory(prefix="repo2rlenv-package-") as root:
            directory = Path(root) / str(row.data["name"])
            extract_package(row.data["archive"], directory)
            pins = _egress_guard_host_pins(directory)
            setup_timeout = _write_host_pins(directory, pins) if pins else None
            _repair_go_toolchain(directory)
            return lower_directory(directory, row, JobSettings(setup_timeout=setup_timeout))
    except UnsupportedHarborFeature as error:
        return ImportRejection(kind=ImportFailureKind.UNSUPPORTED, reason="harbor_feature", detail=error.reason)


def _source(
    *,
    dataset: str,
    revision: str,
    upstream_name: str,
    family: str,
    tags: tuple[str, ...],
    notes: str,
    recipe_name: str,
    version: str,
    convert: Converter,
    license_receipt: LicenseReceipt,
) -> RlDataSource[CurationRecipe]:
    """One FineEnvs release, staged from its pinned repository's task directory."""
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.FINEENVS,
            upstream_dataset=dataset,
            upstream_name=upstream_name,
            upstream_url=huggingface_dataset_url(repository(dataset), revision),
            family=family,
            task_format=TaskFormat.HARBOR,
            build_path="Harbor package directories staged from the pinned repository",
            tags=tags,
            license_receipt=license_receipt,
            notes=notes,
        ),
        config=CurationRecipe(
            name=recipe_name,
            version=version,
            source=HarborRepoSource(repository(dataset), revision, read=package_rows, root=TASKS_ROOT),
            convert=convert,
            intended_use=IntendedUse.TRAIN,
            web_hosts=REGISTRY_HOSTS,
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        _source(
            dataset=MIMO_CODE_DATASET,
            revision=MIMO_CODE_REVISION,
            upstream_name=MIMO_CODE_DATASET,
            family="code-swe",
            tags=("agentic", "harbor", "code", "swe", "license:apache-2.0"),
            notes=(
                "2,698 repository-issue tasks from the Code domain of Xiaomi's MiMo-V2.6-RL, each lowered from "
                "the release's Harbor package: the digest-pinned repository image, the agent instruction, the "
                "harness setup replayed as the sandbox setup command, and the hidden test patch the task's own test "
                "command applies for a deterministic 1/0 reward. The reference agent's answer-leak blocklist "
                "stays part of the package's setup."
            ),
            recipe_name="fineenvs-mimo-code",
            version=VERSION,
            convert=convert_mimo,
            license_receipt=mimo_license_receipt(MIMO_CODE_DATASET, MIMO_CODE_REVISION, MIMO_CODE_README_SHA256),
        ),
        _source(
            dataset=MIMO_GENERAL_DATASET,
            revision=MIMO_GENERAL_REVISION,
            upstream_name=MIMO_GENERAL_DATASET,
            family="workplace-mcp",
            tags=("agentic", "harbor", "tool-use", "mcp", "enterprise", "license:apache-2.0"),
            notes=(
                "925 simulated-workplace tasks from the General domain of Xiaomi's MiMo-V2.6-RL. Every package "
                "declares local MCP servers in [environment.mcp_servers]; the Harbor importer serves MCP only "
                "through a Compose sidecar group, and these packages ship no Compose file, so every row is "
                "deferred as an unsupported Harbor feature."
            ),
            recipe_name="fineenvs-mimo-general",
            version=VERSION,
            convert=convert_mimo,
            license_receipt=mimo_license_receipt(
                MIMO_GENERAL_DATASET, MIMO_GENERAL_REVISION, MIMO_GENERAL_README_SHA256
            ),
        ),
        _source(
            dataset=MIMO_MUSIC_DATASET,
            revision=MIMO_MUSIC_REVISION,
            upstream_name=MIMO_MUSIC_DATASET,
            family="music",
            tags=("agentic", "harbor", "music", "abc-notation", "license:apache-2.0"),
            notes=(
                "1,000 ABC-notation composition tasks from the Music domain of Xiaomi's MiMo-V2.6-RL, each "
                "lowered from the release's Harbor package: the digest-pinned Python image, the brief, the "
                "harness setup replayed as the sandbox setup command, and Xiaomi's deterministic feature "
                "scorer with its validity gate as the grader."
            ),
            recipe_name="fineenvs-mimo-music",
            version=VERSION,
            convert=convert_mimo,
            license_receipt=mimo_license_receipt(MIMO_MUSIC_DATASET, MIMO_MUSIC_REVISION, MIMO_MUSIC_README_SHA256),
        ),
        _source(
            dataset=MIMO_TERMINAL_DATASET,
            revision=MIMO_TERMINAL_REVISION,
            upstream_name="MiMo-V2.6-RL Terminal (Harbor)",
            family="terminal",
            tags=("agentic", "harbor", "terminal"),
            notes=(
                "The 64 terminal-domain environments Xiaomi's MiMo-V2.6 trained on, shipped as Harbor "
                "tasks whose own pytest suite and anti-hack guard grade each attempt."
            ),
            recipe_name="fineenvs-mimo-harbor-terminal",
            version=VERSION,
            convert=convert_mimo,
            license_receipt=apache_card_receipt(
                MIMO_TERMINAL_DATASET, MIMO_TERMINAL_REVISION, MIMO_TERMINAL_README_SHA256
            ),
        ),
        _source(
            dataset=MIMO_WEBDEV_DATASET,
            revision=MIMO_WEBDEV_REVISION,
            upstream_name="MiMo-V2.6-RL Webdev (Harbor)",
            family="web-dev",
            tags=("agentic", "harbor", "webdev", "llm-judge", "vision"),
            notes=(
                "The 2,093 webdev environments Xiaomi's MiMo-V2.6 trained on, shipped as Harbor tasks. "
                "The task's verifier renders the delivered site and scores it with a fixed vision judge."
            ),
            recipe_name="fineenvs-mimo-harbor-webdev",
            version=VERSION,
            convert=convert_mimo,
            license_receipt=apache_card_receipt(MIMO_WEBDEV_DATASET, MIMO_WEBDEV_REVISION, MIMO_WEBDEV_README_SHA256),
        ),
        _source(
            dataset=FINEPROOF_DATASET,
            revision=FINEPROOF_REVISION,
            upstream_name=FINEPROOF_DATASET,
            family="olympiad-proof",
            tags=("agentic", "harbor", "math", "proof", "license:apache-2.0"),
            notes=(
                "5,073 olympiad proof tasks from lm-provers/FineProofs-RL, each a Harbor package with the "
                "problem, a sympy sandbox and the release's reference proof. Its verifier grades the proof "
                "0-7 with an external rubric judge whose JUDGE_API_KEY is read from the host, so every "
                "package is deferred as verifier_host_credential rather than graded without its own judge."
            ),
            recipe_name="fineenvs-fineproof-train",
            version=VERSION,
            convert=convert_fineproof,
            license_receipt=fineproof_license_receipt(),
        ),
        _source(
            dataset=CLI_GYM_DATASET,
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
        _source(
            dataset=CODE_INSTRUCT_DATASET,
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
            license_receipt=apache_card_receipt(
                CODE_INSTRUCT_DATASET, CODE_INSTRUCT_REVISION, CODE_INSTRUCT_README_SHA256
            ),
        ),
        _source(
            dataset=COMMIT_RUNTIME_DATASET,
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
            license_receipt=apache_card_receipt(
                COMMIT_RUNTIME_DATASET, COMMIT_RUNTIME_REVISION, COMMIT_RUNTIME_README_SHA256
            ),
        ),
        _source(
            dataset=TASKSMITH_DATASET,
            revision=TASKSMITH_REVISION,
            upstream_name="FineEnvs HF ML Tasksmith",
            family="swe-repo",
            tags=("agentic", "harbor", "code", "rlvr", "tasksmith"),
            notes=(
                "50 PR-derived Harbor tasks from Hugging Face's Accelerate, Diffusers, PEFT, Transformers "
                "and TRL repositories, each with its instruction, learner and separate verifier Dockerfile, "
                "reference solution and deterministic test-execution grader. 39 tasks request CPU only, 6 "
                "request one GPU and 5 request two GPUs. The card declares mixed-source 'other'; every task "
                "bundles an Apache-2.0 LICENSE (100 files), recorded as the repaired per-item provenance."
            ),
            recipe_name="fineenvs-hf-ml-tasksmith",
            version=TASKSMITH_VERSION,
            convert=convert_package_with_shared_bases,
            license_receipt=tasksmith_license_receipt(),
        ),
    ]
