# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Physical-Engineering's Last Exam (PLE) dev split as a private evaluation benchmark.

The pinned release is Google's 29-task public development set (``split: dev``) of the 85-task PLE
benchmark. Each task is a self-contained Harbor package under ``tasks/<task_id>/``: a digest-pinned
or Dockerfile-built engineering workstation with drawings, specifications, spreadsheets and solver
tools; an instruction that asks for engineering deliverables; and the release's own verifier.
Twelve packages ship a ``tests/Dockerfile`` and grade in a separate verifier container built from
it. The other seventeen set ``[metadata].verifier_image = "task"``: their verifier is built from the
task's own image plus ``tests/``, which neither Harbor nor the importer builds, and the release's
card directs those to the kit's ``eval/run.py``.

The card declares ``cc-by-4.0`` and gates access with terms that only evaluation permits: running
models or agents at inference time is allowed, the data may not train, fine-tune or distill any
model, and it may not be redistributed or publicly reposted. The declaration therefore states
``IntendedUse.EVAL`` and ``DataRestriction.PRIVATE_ALWAYS``: no task text, deliverable, workspace
file or verifier of this source is ever published, and the Atlas shows only counts, statuses,
hashes and receipts. The gate's checkbox lines are carried verbatim on the license receipt beside
the card's license metadata and license section.

Nine packages convert here: the ``checks`` tasks that ship their own verifier image and need no
external judge. Three more ``checks-judge`` packages build their verifier image but read
``JUDGE_BASE_URL``, ``JUDGE_API_KEY`` and ``JUDGE_MODEL`` from the host that starts the trial, and a
stage wave supplies no judge endpoint: they defer as ``verifier_host_credential`` rather than grade
every attempt zero. The seventeen ``verifier_image = "task"`` packages defer as ``harbor_feature``,
naming that blocker and, where they declare it, the MCP servers only a Compose sidecar group serves.
No package ships a ``solution/``, so no oracle exists. An empty submission is the only control this
release admits; each convertible package's verifier image is built in-region from its
``tests/Dockerfile`` and pinned by digest in the private ``cr.hf.co/open-athena/ple-verifiers``
repository, so a Daytona sandbox grades it without a per-task Docker build.
"""

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import unsupported
from taskcompendium.importers.harbor.config import HarborTaskConfig
from taskcompendium.models import GraderMachine, ScriptGrader, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.harbor_cohorts import (
    REGISTRY_HOSTS,
    convert_package_with_shared_bases,
    host_verifier_variables,
    package_config,
    package_member_paths,
)
from experiments.post_training.task_curation.harbor_packages import package_rows
from experiments.post_training.task_curation.pipeline import CurationRecipe, HarborRepoSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "physical-engineerings-last-exam"
REPO = f"google/{DATASET}"
REVISION = "a10b6d1b56534e2b029615b9df903e13d0a20ad7"
RELEASE = "0.4.8"
"""The release's own ``release.json`` version."""
TASK_COUNT = 29
"""The dev split's task count, read from the pinned ``task_cards.parquet``."""
README_SHA256 = "8547b0eb14eb70737b044f51d188db7a6780ee2b1efdc987c29c92c768ab2882"
TASK_CARDS_SHA256 = "93475eb0197cb12816915f308c2eb0a68ce01d3b46e054cd09300a5ea9ba6ebe"
CARD_URL = f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md"
VERSION = "2027.01.01.1"
RESOLVED_AT = "2026-12-28T16:03:00+00:00"
RESOURCE_BUDGET_BYTES = 128 * 1024 * 1024
"""The converted workspaces' setup payload budget.

A PLE task ships a whole project tree as its build context, so the overlay archive carries it inline:
the largest converted workspace is 78 MB, which is about 105 MB base64-encoded, and the catalog default
of 1 MB would defer every task.
"""
TASKS_ROOT = "tasks"
TESTS_DOCKERFILE = "tests/Dockerfile"
VERIFIER_IMAGES: dict[str, str] = {
    "cooling-water-flush-plan": (
        "cr.hf.co/open-athena/ple-verifiers@sha256:" "078ce82bd9d6bbd33c0c5c6d97f0e7a5c8fa5839be59ee8caebee4193ca8ec18"
    ),
    "data-hall-device-takeoff": (
        "cr.hf.co/open-athena/ple-verifiers@sha256:" "e568197fd4e61040d3ff8877d8bcbf88c9e507a8d69041bfef0ae4c6eb7b12e1"
    ),
    "division-26-specifications": (
        "cr.hf.co/open-athena/ple-verifiers@sha256:" "c13c63aad145ab2dfbc05686a69efc2ae6f6d90fc37332573aaf5cb9cf865cf1"
    ),
    "frame-extension-method": (
        "cr.hf.co/open-athena/ple-verifiers@sha256:" "31970fe53c70c829e0e3947244895ca653b290ea8fd8415c7503b71a72b70ed8"
    ),
    "heat-rejection-life-cycle-cost": (
        "cr.hf.co/open-athena/ple-verifiers@sha256:" "312008b17dd8d8c1abeb54210191b765f173f1831ef21f9c6e9e20b7d00db99e"
    ),
    "mv-conveyance-study": (
        "cr.hf.co/open-athena/ple-verifiers@sha256:" "b3d5490f8b5c8a4a669bce5ffba2cc15d8a1f1ae0d5bb77351010ddbfbb2b1ab"
    ),
    "roof-deck-design": (
        "cr.hf.co/open-athena/ple-verifiers@sha256:" "1a0d19dc2e332a2427568d32c04a8b49ff38f95f5de3d8c742d45d20e3d71b93"
    ),
    "seismic-diaphragm-shear": (
        "cr.hf.co/open-athena/ple-verifiers@sha256:" "cda5edc9dc769a2527608042162af545987b5207cf5323861b190a80e3fb7863"
    ),
    "wind-diaphragm-shear": (
        "cr.hf.co/open-athena/ple-verifiers@sha256:" "bb0d1cb8d02d4f6ba3338770c075f0f513db63384e18f3014e81888dbeba89e6"
    ),
}
"""Digest-pinned private HF registry images built from each package's tests/Dockerfile."""
EVAL_ONLY_TERMS_KIND = "readme_eval_only_terms"
LICENSE_SECTION_KIND = "readme_license_section"

CARD_LICENSE_QUOTE = "license: cc-by-4.0"
LICENSE_SECTION_QUOTE = (
    "The dev tasks are released under the [Creative Commons Attribution 4.0 International (CC BY 4.0)]"
    "(https://creativecommons.org/licenses/by/4.0/) license."
)
EVAL_ONLY_TERMS_QUOTES = (
    "  I will NOT use this data (in whole or part) to train, fine-tune, or distill any model: checkbox",
    "  I will NOT redistribute or publicly repost this data: checkbox",
)

NOTES = (
    f"The 29-task public development set (split: dev, release {RELEASE}) of Google's 85-task "
    "Physical-Engineering's Last Exam, one Harbor package per task under tasks/: civil, electrical, "
    "mechanical and structural engineering work, each asking for the deliverables a licensed engineer "
    "would produce and graded on a 0-1 reward by the release's own verifier (12 checks, 14 rubric, "
    "3 checks-judge). Nine checks tasks convert: their tests/Dockerfile is the separate verifier Harbor "
    "runs, built in-region and pinned by digest in private cr.hf.co/open-athena/ple-verifiers, and "
    "their workspace is replayed as a digest-pinned base plus one setup overlay. Three "
    "checks-judge tasks defer as verifier_host_credential because their verifier reads the judge "
    "endpoint from the host. The seventeen tasks with verifier_image = 'task' defer as harbor_feature: "
    "their verifier is built from the task's own image plus tests/, which the importer's "
    "separate-verifier path cannot build, and twelve of them also declare MCP servers that only a "
    "Compose sidecar group serves. No package ships a solution/, so no oracle exists. The card gates "
    "the release to inference-time evaluation only and forbids training, fine-tuning, distillation, "
    f"redistribution and public reposting, so the source is private-always and evaluation-only. The "
    f"pinned task_cards.parquet holds {TASK_COUNT} rows and has SHA-256 {TASK_CARDS_SHA256}."
)


def license_receipt() -> LicenseReceipt:
    """The card's CC-BY-4.0 metadata and license section, and its eval-only gate terms verbatim."""
    return LicenseReceipt(
        source_id=source_identifier(SourceOrigin.GOOGLE, DATASET, None, None),
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=CARD_URL,
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["cc-by-4.0"],
                quoted_lines=[CARD_LICENSE_QUOTE],
            ),
            LicenseEvidence(
                url=CARD_URL,
                kind=LICENSE_SECTION_KIND,
                sha256=README_SHA256,
                license_ids=["cc-by-4.0"],
                quoted_lines=[LICENSE_SECTION_QUOTE],
            ),
            # The card's gate governs use, not the license: it permits inference-time evaluation and
            # forbids training and republication. It is recorded here so the receipt carries the terms
            # the source's EVAL use and PRIVATE_ALWAYS tier rest on.
            LicenseEvidence(
                url=CARD_URL,
                kind=EVAL_ONLY_TERMS_KIND,
                sha256=README_SHA256,
                license_ids=[],
                quoted_lines=list(EVAL_ONLY_TERMS_QUOTES),
            ),
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _verifier_built_from_task(config: HarborTaskConfig, files: set[str]) -> bool:
    """Whether the package grades in an image built from the task's own image plus ``tests/``."""
    if config.metadata.get("verifier_image") != "task":
        return False
    declared = config.verifier_environment.docker_image
    return declared is None and TESTS_DOCKERFILE not in files


def _deferral(name: str, config: HarborTaskConfig, files: frozenset[str]) -> ImportRejection | None:
    """The rejection that keeps a package from lowering here, or None when it lowers faithfully.

    A shape the importer cannot reproduce at all is a Harbor feature; a package that only needs a
    judge endpoint is a host credential. Both are deferrals: the release ships no oracle, so a shape
    this pipeline cannot grade is not a source defect.
    """
    structural: list[str] = []
    if _verifier_built_from_task(config, files):
        structural.append(
            "the verifier is built from the task's own image plus tests/, which Harbor does not build "
            "and the importer's separate-verifier path cannot reproduce"
        )
    if config.environment.mcp_servers:
        structural.append("the package declares MCP servers that only a Compose sidecar group serves")
    if structural:
        return unsupported("harbor_feature", f"{name}: {'; '.join(structural)}")
    variables = host_verifier_variables(config)
    if variables:
        return unsupported(
            "verifier_host_credential",
            f"{name}: the verifier reads {', '.join(variables)} from the host that starts the trial, "
            "and no stage wave supplies a judge endpoint",
        )
    return None


def _pin_verifier_image(task: TaskSpec, package_name: str) -> TaskSpec:
    """Replace a package's verifier Docker build context with its pinned private HF image."""
    image = VERIFIER_IMAGES.get(package_name)
    if image is None:
        return task
    grader = task.grader
    if not isinstance(grader, ScriptGrader) or not isinstance(grader.placement, GraderMachine):
        raise ValueError(f"{package_name}: expected a separate verifier to pin to {image}")
    environment = grader.placement.environment
    if environment.docker_build is None:
        raise ValueError(f"{package_name}: verifier has no build context to replace with {image}")
    pinned = environment.model_copy(update={"docker_image": image, "docker_build": None})
    placement = grader.placement.model_copy(update={"environment": pinned})
    return task.model_copy(update={"grader": grader.model_copy(update={"placement": placement})})


def convert_ple_package(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one PLE package, deferring the shapes this pipeline cannot grade faithfully."""
    payload = row.data["archive"]
    deferral = _deferral(row.data["name"], package_config(payload), package_member_paths(payload))
    if deferral is not None:
        return deferral
    converted = convert_package_with_shared_bases(row, context)
    if isinstance(converted, TaskSpec):
        return _pin_verifier_image(converted, row.data["name"])
    return converted


def source() -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            origin=SourceOrigin.GOOGLE,
            upstream_dataset=DATASET,
            upstream_name="Physical-Engineering's Last Exam (dev)",
            build_path="Harbor package directories staged from the pinned repository",
            data_restriction=DataRestriction.PRIVATE_ALWAYS,
            family="engineering-project",
            task_format=TaskFormat.HARBOR,
            upstream_url=huggingface_dataset_url(REPO, REVISION),
            license_receipt=license_receipt(),
            tags=(
                "eval",
                "agentic",
                "harbor",
                "benchmark",
                "engineering",
                "civil-engineering",
                "electrical-engineering",
                "mechanical-engineering",
                "structural-engineering",
                "license:cc-by-4.0",
            ),
            notes=NOTES,
        ),
        config=CurationRecipe(
            name=DATASET,
            version=VERSION,
            source=HarborRepoSource(REPO, REVISION, read=package_rows, root=TASKS_ROOT),
            convert=convert_ple_package,
            intended_use=IntendedUse.EVAL,
            resource_budget_bytes=RESOURCE_BUDGET_BYTES,
            web_hosts=REGISTRY_HOSTS,
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [source()]
