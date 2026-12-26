# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineEnvs Repo2RLEnv releases of Harbor task directories generated from real repositories.

Each release pins one Hugging Face repository whose ``tasks/`` directory holds a complete
Harbor package per task: its instruction, environment build context, solution and verifier.
``HarborRepoSource`` stages each directory as a reproducible package archive, and
``convert_package_with_shared_bases`` lowers the package's Dockerfile onto a digest-pinned
shared base plus a per-task setup overlay. Repo2RLEnv writes every environment as a rebuilt
``python:*`` base image with per-task ``RUN`` steps, so the cohort's many Dockerfiles
collapse onto the few base images they build from.

Three releases publish ``license: apache-2.0``. ``repo2rlenv-dataarc`` and
``repo2rlenv-endless-terminals`` publish ``license: other`` over a mixed-source
``LICENSES.md`` that keeps every upstream source's terms; their receipts quote that
document, so Atlas's ``license_check`` decides whether the release is admissible.
"""

from dataclasses import dataclass

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.datasets.harbor_cohorts import (
    REGISTRY_HOSTS,
    convert_package_with_shared_bases,
)
from experiments.post_training.task_curation.harbor_packages import package_rows
from experiments.post_training.task_curation.pipeline import CurationRecipe, HarborRepoSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

VERSION = "2026.12.26.1"
RESOLVED_AT = "2026-12-26T11:00:00+00:00"
TASKS_ROOT = "tasks"
"""The repository directory that holds one Harbor package per task."""


@dataclass(frozen=True)
class Repo2RlEnvRelease:
    """One pinned Repo2RLEnv release, its task count and its licence evidence."""

    dataset: str
    revision: str
    task_count: int
    family: str
    tags: tuple[str, ...]
    license_document: str
    license_document_sha256: str
    license_kind: str
    license_ids: tuple[str, ...]
    license_quote: str
    bundled_third_party: bool

    @property
    def source_dataset(self) -> str:
        """The upstream dataset name without its owner, which is the origin's contribution to the source ID."""
        return self.dataset.removeprefix("FineEnvs/")


RELEASES = (
    Repo2RlEnvRelease(
        dataset="FineEnvs/repo2rlenv-cve-patches",
        revision="39996817822319a5d8b3b722ade222ad467c0157",
        task_count=19,
        family="swe-repo",
        tags=("agentic", "harbor", "swe", "security"),
        license_document="README.md",
        license_document_sha256="6d7e2d9b74585155a6f2f7ba26d95beece3cf6fae17aa81a523bb5829731df8e",
        license_kind="readme_license",
        license_ids=("apache-2.0",),
        license_quote="license: apache-2.0",
        bundled_third_party=False,
    ),
    Repo2RlEnvRelease(
        dataset="FineEnvs/repo2rlenv-dataarc",
        revision="95d6fbab778088e22208c9b9e502a38395aee534",
        task_count=100,
        family="terminal",
        tags=("agentic", "harbor", "terminal"),
        license_document="LICENSES.md",
        license_document_sha256="b27bf57467926e6ea5a33d852bd662b6427343b3bbe3d0b6a9508b0c86dfd907",
        license_kind="licence_file",
        license_ids=("other",),
        license_quote="This is a mixed-source research collection.",
        bundled_third_party=True,
    ),
    Repo2RlEnvRelease(
        dataset="FineEnvs/repo2rlenv-endless-terminals",
        revision="20b2745de290cef18f88085bc25751cec6555b68",
        task_count=100,
        family="terminal",
        tags=("agentic", "harbor", "terminal"),
        license_document="LICENSES.md",
        license_document_sha256="778f4b25435318b904a4f8e11fe781c75f2592b9fbb282bd736690af9a76df97",
        license_kind="licence_file",
        license_ids=("other",),
        license_quote="This is a mixed-source research collection.",
        bundled_third_party=True,
    ),
    Repo2RlEnvRelease(
        dataset="FineEnvs/repo2rlenv-equivalence-tests",
        revision="507e71b806c4533159a70bec05f92a430389e744",
        task_count=100,
        family="swe-repo",
        tags=("agentic", "harbor", "swe"),
        license_document="README.md",
        license_document_sha256="537db2a29a57b095591df437f844fc1fffec99331fa33a2f22bf9bb213291a94",
        license_kind="readme_license",
        license_ids=("apache-2.0",),
        license_quote="license: apache-2.0",
        bundled_third_party=False,
    ),
    Repo2RlEnvRelease(
        dataset="FineEnvs/repo2rlenv-pr-diff",
        revision="b458cc64c28afb03a9c453108c8f279467c766cb",
        task_count=181,
        family="swe-repo",
        tags=("agentic", "harbor", "swe"),
        license_document="README.md",
        license_document_sha256="9d31d538d1c6f1d3f224b93f276af3a9cc4bc8d56918690d9f014253dbadecf9",
        license_kind="readme_license",
        license_ids=("apache-2.0",),
        license_quote="license: apache-2.0",
        bundled_third_party=False,
    ),
)
"""Every Repo2RLEnv release in this intake batch, pinned at its full upstream commit."""


def license_receipt(release: Repo2RlEnvRelease) -> LicenseReceipt:
    """The release's own licence document at the pinned commit."""
    return LicenseReceipt(
        source_id=source_identifier(SourceOrigin.FINEENVS, release.source_dataset, None, None),
        dataset_id=release.dataset,
        revision=release.revision,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=(
                    f"https://huggingface.co/datasets/{release.dataset}/blob/"
                    f"{release.revision}/{release.license_document}"
                ),
                kind=release.license_kind,
                sha256=release.license_document_sha256,
                license_ids=list(release.license_ids),
                quoted_lines=[release.license_quote],
                unidentified_third_party_terms=release.bundled_third_party,
            )
        ],
        bundled_third_party=release.bundled_third_party,
        model_generated_outputs=False,
    )


def _release(release: Repo2RlEnvRelease) -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.FINEENVS,
            upstream_dataset=release.source_dataset,
            upstream_name=release.dataset,
            upstream_url=huggingface_dataset_url(release.dataset, release.revision),
            family=release.family,
            task_format=TaskFormat.HARBOR,
            build_path="Harbor packages staged from the release's task directories and lowered onto shared pinned bases",
            tags=release.tags,
            license_receipt=license_receipt(release),
            notes=(
                f"The release's {release.task_count} Repo2RLEnv Harbor tasks at the pin, each staged from its "
                "own task directory and lowered with Harbor's instruction, environment, tests and solution. "
                "Each environment's Dockerfile is replayed as a digest-pinned shared base plus a per-task setup "
                "overlay, so tasks that rebuild the same base share one sandbox image."
            ),
        ),
        config=CurationRecipe(
            name=release.dataset.removeprefix("FineEnvs/"),
            version=VERSION,
            source=HarborRepoSource(release.dataset, release.revision, read=package_rows, root=TASKS_ROOT),
            convert=convert_package_with_shared_bases,
            intended_use=IntendedUse.TRAIN,
            web_hosts=REGISTRY_HOSTS,
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [_release(release) for release in RELEASES]
