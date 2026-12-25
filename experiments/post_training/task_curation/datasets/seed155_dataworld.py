# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired #155 DataWorld training slice on its pinned canonical TaskSpec release."""

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

UPSTREAM_REPO = "Zhanli-Li/DataWorld-Train-2k-part1"
UPSTREAM_REVISION = "aa827e1ef2406e6fc761bde263a7da083ccd2e42"
UPSTREAM_README_SHA256 = "1a07f0b253c8cbf0fc128311fd84d9f774f3485742edc7cb16ad16e8b4a96f74"
REPO = "open-athena/seed155-zhanli-li-dataworld-train-2k-part1-repair-2fb25f65"
REVISION = "0de8ed06c5e6d1563253881c26f79b089685648d"
ROWS = 589
DATASET = "DataWorld-Train-2k-part1"
SOURCE_ID = source_identifier(SourceOrigin.ZHANLI_LI, DATASET, None, None)
VERSION = "2026.12.25.1"
REPAIR_COMMIT = "2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9"


def license_receipt() -> LicenseReceipt:
    """The upstream Apache-2.0 card at its pinned revision."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2026-12-25T12:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{UPSTREAM_REPO}/blob/{UPSTREAM_REVISION}/README.md",
                kind="readme_license",
                sha256=UPSTREAM_README_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["license: apache-2.0"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [
        RlDataSource(
            pipeline=import_canonical_prebuilt,
            config=PrebuiltCohort(
                name="seed155-dataworld-train-2k-part1",
                version=VERSION,
                repo=REPO,
                revision=REVISION,
                expected_rows=ROWS,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.ZHANLI_LI,
                upstream_dataset=DATASET,
                upstream_name="Zhanli-Li/DataWorld-Train-2k-part1",
                build_path="Pinned repaired seed-rollout TaskSpec release",
                family="data-analysis",
                tags=("agentic", "multi-turn", "data-analysis", "license:apache-2.0"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                upstream_url=huggingface_dataset_url(UPSTREAM_REPO, UPSTREAM_REVISION),
                license_receipt=license_receipt(),
                notes=(
                    "589 repaired #155 agentic TaskSpecs from the DataWorld part-1 training slice, pinned to "
                    f"{UPSTREAM_REPO}@{UPSTREAM_REVISION} and published privately at {REPO}@{REVISION}. "
                    f"Repair commit {REPAIR_COMMIT}."
                ),
            ),
        )
    ]
