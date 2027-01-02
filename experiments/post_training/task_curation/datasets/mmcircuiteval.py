# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""charlie314159/MMCircuitEval: multimodal circuit-focused QA benchmark (license missing).

The pinned Hugging Face release has four parquet splits (general 604, spec 205, frontend 1,227,
backend 835 rows; 3,614 QA pairs across rows and 2,871 rows in all). Its dataset card declares no
license field, the repository carries no LICENSE file, and the accompanying GitHub repository
``cure-lab/MMCircuitEval`` has no license file either. The README says the questions are curated
from textbooks, technical question banks, datasheets and real-world documentation, so the
third-party terms are unidentified. Under the license-doubt rulings the source is excluded as
``license-missing`` at Stage 1; no settled atlas ruling names it.
"""

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.source import (
    EXCLUDED_TAG,
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    SourceReference,
)

REPO = "charlie314159/MMCircuitEval"
REVISION = "44a663da0ca6d9f4b23ba7969eeda3f89cdccb58"
SOURCE_ID = source_identifier(SourceOrigin.CHARLIE314159, "MMCircuitEval", None, None)
README_SHA256 = "8a44ef99e1ec13b9ef654508f920d52ff600f42d129e589ea0de9553f6b8a3f1"
RESOLVED_AT = "2027-01-02T13:20:00+00:00"


def license_receipt() -> LicenseReceipt:
    """The pinned card has no license declaration; the missing receipt records that absence."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["missing"],
                quoted_lines=["dataset_info:"],
            )
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def source() -> RlDataSource:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.CHARLIE314159,
            upstream_dataset="MMCircuitEval",
            upstream_name="MMCircuitEval",
            upstream_url=huggingface_dataset_url(REPO, REVISION),
            family="circuit-qa",
            build_path="Pinned upstream license review",
            tags=("eval", "single-turn", "multimodal", "circuit", "qa", "benchmark", EXCLUDED_TAG, "license:missing"),
            license_receipt=license_receipt(),
            intended_use=IntendedUse.EVAL,
            dataset=SourceReference(REPO, REVISION, huggingface_dataset_url(REPO, REVISION)),
            notes=(
                "Multimodal circuit-focused QA benchmark (four splits: general 604, spec 205, frontend 1,227, "
                "backend 835 rows; 3,614 QA pairs). The pinned card declares no license and neither the HF "
                "repository nor cure-lab/MMCircuitEval ships a LICENSE; the questions come from textbooks, "
                "question banks, datasheets and documentation with unidentified third-party terms. No atlas "
                "ruling names it; excluded as license-missing at Stage 1 under the license-doubt rulings."
            ),
        )
    )


def sources() -> list[RlDataSource]:
    return [source()]
