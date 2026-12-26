# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sources excluded at Stage 1 for non-commercial or undeclared upstream licenses.

Each declaration pins the upstream dataset revision and quotes a line the pinned dataset card
carries. Stage 1 license_check emits the authoritative Excluded receipt for every source:
restricted licenses are license-ban and missing licenses are license-missing. All seven carry
EXCLUDED_TAG so none can be selected.

A card that declares no license has no license line to quote, so those two receipts quote the
card's metadata opener and state the absence in ``notes``; the receipt's README SHA-256 pins the
whole card, which is where a reader confirms no license declaration.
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

RESOLVED_AT = "2026-12-25T12:00:00+00:00"


def _excluded_dataset(
    *,
    origin,
    upstream_dataset,
    upstream_name,
    family,
    tags,
    notes,
    revision,
    readme_sha256,
    license_ids,
    license_line,
    intended_use,
):
    source_id = source_identifier(origin, upstream_dataset, None, None)
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=origin,
            upstream_dataset=upstream_dataset,
            upstream_name=upstream_name,
            build_path="Pinned upstream license review",
            intended_use=intended_use,
            family=family,
            tags=(*tags, EXCLUDED_TAG),
            notes=notes,
            dataset=SourceReference(upstream_name, revision, huggingface_dataset_url(upstream_name, revision)),
            license_receipt=LicenseReceipt(
                source_id=source_id,
                dataset_id=upstream_name,
                revision=revision,
                resolved_at=RESOLVED_AT,
                resolver_version=LICENSE_RESOLVER_VERSION,
                evidence=[
                    LicenseEvidence(
                        url=f"https://huggingface.co/datasets/{upstream_name}/blob/{revision}/README.md",
                        kind="readme_license",
                        sha256=readme_sha256,
                        license_ids=list(license_ids),
                        quoted_lines=[license_line],
                    )
                ],
                bundled_third_party=False,
                model_generated_outputs=False,
            ),
        )
    )


def sources() -> list[RlDataSource]:
    return [
        _excluded_dataset(
            origin=SourceOrigin.RICDOMOLM,
            upstream_dataset="deepseek-synthetic",
            upstream_name="ricdomolm/deepseek-synthetic",
            family="agentic-sft",
            tags=("sft", "agentic", "reasoning"),
            notes=(
                "Pinned upstream dataset card declares cc-by-nc-4.0 (non-commercial). "
                "Stage 1 license_check bans the source as Excluded license-ban."
            ),
            revision="68135eb233746d430197a9cc2da295a4e4409857",
            readme_sha256="9affa802a9bf60bd040e81d653e1e40dc27c17bafb797f1f114ae9dc40325baa",
            license_ids=("cc-by-nc-4.0",),
            license_line="license: cc-by-nc-4.0",
            intended_use=IntendedUse.TRAIN,
        ),
        _excluded_dataset(
            origin=SourceOrigin.ALIBABA_NLP,
            upstream_dataset="Open-DeepResearch",
            upstream_name="Alibaba-NLP/Open-DeepResearch",
            family="deep-research",
            tags=("agentic", "multi-turn", "deep-research"),
            notes=(
                "Pinned upstream dataset card declares cc-by-nc-4.0 (non-commercial). "
                "Stage 1 license_check bans the source as Excluded license-ban."
            ),
            revision="cb092ea6cfcfdfb4804cdcacb649c682a7d99959",
            readme_sha256="97f67ad8dec35ce0fd0c3ab22d907a61d76661fa6daea4709cebc85a0c3f2feb",
            license_ids=("cc-by-nc-4.0",),
            license_line="license: cc-by-nc-4.0",
            intended_use=IntendedUse.TRAIN,
        ),
        _excluded_dataset(
            origin=SourceOrigin.CYBERAGENT,
            upstream_dataset="AdTEC",
            upstream_name="cyberagent/AdTEC",
            family="advertising-evaluation",
            tags=("eval", "benchmark", "advertising"),
            notes=(
                "Pinned upstream dataset card declares cc-by-nc-sa-4.0 (non-commercial, share-alike). "
                "Stage 1 license_check bans the source as Excluded license-ban."
            ),
            revision="f8d1c64a369eba2093d783e2b6f530bb3951f6f2",
            readme_sha256="beeca5889211bda7012086ea611fd0520249cb2892b43b6a565f0954c3227ca1",
            license_ids=("cc-by-nc-sa-4.0",),
            license_line="license: cc-by-nc-sa-4.0",
            intended_use=IntendedUse.EVAL,
        ),
        _excluded_dataset(
            origin=SourceOrigin.FACEBOOK,
            upstream_dataset="AdvancedIF",
            upstream_name="facebook/AdvancedIF",
            family="instruction-following",
            tags=("eval", "benchmark", "instruction-following"),
            notes=(
                "Pinned upstream dataset card declares cc-by-nc-4.0 (non-commercial). "
                "Stage 1 license_check bans the source as Excluded license-ban."
            ),
            revision="e20cba9b94b59c027dfab00b29244e8bc42e4ab4",
            readme_sha256="84488d8f947aecd6a23a48fb86c1d6e005a401093b0ae15d7a549fc68c3d5d66",
            license_ids=("cc-by-nc-4.0",),
            license_line="license: cc-by-nc-4.0",
            intended_use=IntendedUse.EVAL,
        ),
        _excluded_dataset(
            origin=SourceOrigin.OPENSTELLARTEAM,
            upstream_dataset="Chinese-SimpleQA",
            upstream_name="OpenStellarTeam/Chinese-SimpleQA",
            family="qa-short-answer",
            tags=("eval", "benchmark", "qa-short-answer"),
            notes=(
                "Pinned upstream dataset card declares cc-by-nc-sa-4.0 (non-commercial, share-alike). "
                "Stage 1 license_check bans the source as Excluded license-ban."
            ),
            revision="336305fc5f1da8184e3f70aff4473408418383a0",
            readme_sha256="9820abd6444f004062d6d991871c91ade9f5d0370f04e56439ac91031df7a2d7",
            license_ids=("cc-by-nc-sa-4.0",),
            license_line="license: cc-by-nc-sa-4.0",
            intended_use=IntendedUse.EVAL,
        ),
        _excluded_dataset(
            origin=SourceOrigin.ARTILLERYWU,
            upstream_dataset="DeepResearch-9K",
            upstream_name="artillerywu/DeepResearch-9K",
            family="deep-research",
            tags=("agentic", "multi-turn", "deep-research"),
            notes=(
                "Pinned upstream dataset card declares no license. "
                "Stage 1 license_check excludes the source as Excluded license-missing."
            ),
            revision="9eaf02da8608b91dc9440503ce10889160c14347",
            readme_sha256="0e3099eb83af66d2b59fdc52e2360a56dffd922397dd4d49e5ef19e302efab22",
            license_ids=(),
            # The card carries no metadata block, so its top line is the quote; the SHA-256 pins the whole card.
            license_line="#### Data Splits",
            intended_use=IntendedUse.TRAIN,
        ),
        _excluded_dataset(
            origin=SourceOrigin.RICDOMOLM,
            upstream_dataset="caselawqa-8k",
            upstream_name="ricdomolm/caselawqa-8k",
            family="legal-qa",
            tags=("single-turn", "qa", "legal"),
            notes=(
                "Pinned upstream dataset card declares no license. "
                "Stage 1 license_check excludes the source as Excluded license-missing."
            ),
            revision="2cf6113b00220ef83343de87e46479a4c2214522",
            readme_sha256="899c8dc96c5f3956a7a67bf6b1b430af4a9483923846e85ab07e3d0c44e206d5",
            license_ids=(),
            # The card's metadata block opens here and declares no license; the SHA-256 pins the whole card.
            license_line="dataset_info:",
            intended_use=IntendedUse.TRAIN,
        ),
    ]
