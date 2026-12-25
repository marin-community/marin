# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""#155 sources whose custom or mixed upstream license terms keep them out of selection."""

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
    TaskFormat,
)

RESOLVED_AT = "2026-12-25T12:00:00+00:00"


def _excluded_source(
    *,
    origin: SourceOrigin,
    dataset: str,
    upstream_name: str,
    revision: str,
    family: str,
    tags: tuple[str, ...],
    evidence: tuple[LicenseEvidence, ...],
    notes: str,
) -> RlDataSource:
    source_id = source_identifier(origin, dataset, None, None)
    receipt = LicenseReceipt(
        source_id=source_id,
        dataset_id=upstream_name,
        revision=revision,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=list(evidence),
        bundled_third_party=True,
        model_generated_outputs=False,
    )
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=origin,
            upstream_dataset=dataset,
            upstream_name=upstream_name,
            build_path="Pinned upstream license review",
            intended_use=IntendedUse.TRAIN,
            family=family,
            tags=(*tags, EXCLUDED_TAG),
            notes=notes,
            dataset=SourceReference(upstream_name, revision, huggingface_dataset_url(upstream_name, revision)),
            license_receipt=receipt,
            task_format=TaskFormat.HARBOR,
        )
    )


def sources() -> list[RlDataSource]:
    return [
        _excluded_source(
            origin=SourceOrigin.WEBUNIVERSE_NSL,
            dataset="WebUniverse-Env",
            upstream_name="WebUniverse-NSL/WebUniverse-Env",
            revision="73fb5c769e43d91720a913828f655e6d95fa553f",
            family="web-development",
            tags=("agentic", "multi-turn", "web-development"),
            evidence=(
                LicenseEvidence(
                    url=(
                        "https://huggingface.co/datasets/WebUniverse-NSL/WebUniverse-Env/blob/"
                        "73fb5c769e43d91720a913828f655e6d95fa553f/README.md"
                    ),
                    kind="readme_license",
                    sha256="a24b2b4737c1ee0afc3367dc4a8e27abf3ad930244cac1aec97d6052b3f28d26",
                    license_ids=["other"],
                    quoted_lines=["license: other", "license_name: webuniverse-env-license"],
                ),
                LicenseEvidence(
                    url=(
                        "https://huggingface.co/datasets/WebUniverse-NSL/WebUniverse-Env/blob/"
                        "73fb5c769e43d91720a913828f655e6d95fa553f/LICENSE"
                    ),
                    kind="license_file",
                    sha256="f5547c8a33a4437136cac2d1b179de458b6cac70c20be3d3eb87021d9d7bf115",
                    license_ids=["other"],
                    quoted_lines=[
                        "This grant excludes third-party website content, images, and source code.",
                        "OpenAI-generated material is subject to the applicable service terms",
                    ],
                    unidentified_third_party_terms=True,
                ),
            ),
            notes=(
                "Custom WebUniverse-Env License: CC BY 4.0 covers only the contributors' selection, task "
                "statements, metadata and reference solutions; third-party website content, images and code "
                "retain their own terms and model-generated material stays under model service terms. "
                "Stage 1 license_check cannot establish a clean dataset-level grant; doubt is treated as "
                "excluded."
            ),
        ),
        _excluded_source(
            origin=SourceOrigin.HARNESS_HUB,
            dataset="automation-adapter-envs",
            upstream_name="harness-hub/automation-adapter-envs",
            revision="7e3c1fefe791bc43901d93fbd4a11d6d39d851b5",
            family="knowledge-work",
            tags=("agentic", "multi-turn", "knowledge-work", "automation"),
            evidence=(
                LicenseEvidence(
                    url=(
                        "https://huggingface.co/datasets/harness-hub/automation-adapter-envs/blob/"
                        "7e3c1fefe791bc43901d93fbd4a11d6d39d851b5/README.md"
                    ),
                    kind="readme_license",
                    sha256="88f8ccd90d50f98f7019dc27c1b2591a335c76b6df7807ef3786d1a75894a82a",
                    license_ids=["other"],
                    quoted_lines=["license: other", "license_name: mixed-per-task"],
                ),
                LicenseEvidence(
                    url=(
                        "https://huggingface.co/datasets/harness-hub/automation-adapter-envs/blob/"
                        "7e3c1fefe791bc43901d93fbd4a11d6d39d851b5/LICENSES.md"
                    ),
                    kind="license_file",
                    sha256="d4836787a3c68f208033aacfc457202471b666e4ff1550605eeb5d16f92bee22",
                    license_ids=["other"],
                    quoted_lines=[
                        "Most tasks adapt an upstream dataset or public records.",
                        "Company filings and other documents inside a task remain the property of their publishers.",
                    ],
                    unidentified_third_party_terms=True,
                ),
            ),
            notes=(
                "Dataset card declares other / mixed-per-task terms. LICENSES.md names multiple per-row "
                "licenses and reserves publisher rights in embedded company filings and documents. The #155 "
                "repair published a 210-row private canonical subset, but the upstream dataset as a whole "
                "has no single dataset-level grant; Stage 1 license_check is run honestly at the upstream "
                "pin and doubt is treated as excluded."
            ),
        ),
    ]
