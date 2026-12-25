# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build revision-bound license receipts from pinned dataset-card READMEs."""

from collections.abc import Sequence

from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt

HUGGINGFACE_DATASETS_URL = "https://huggingface.co/datasets"


def huggingface_readme_url(repo: str, revision: str) -> str:
    """The immutable blob URL of one dataset card's README at a revision."""
    return f"{HUGGINGFACE_DATASETS_URL}/{repo}/blob/{revision}/README.md"


def readme_evidence(
    url: str,
    *,
    readme_sha256: str,
    license_ids: Sequence[str],
    readme_quotes: Sequence[str],
) -> LicenseEvidence:
    """One pinned README as license evidence, quoting the lines the card carries."""
    return LicenseEvidence(
        url=url,
        kind="readme_license",
        sha256=readme_sha256,
        license_ids=list(license_ids),
        quoted_lines=list(readme_quotes),
    )


def readme_license_receipt(
    source_id: str,
    dataset_id: str,
    revision: str,
    *,
    resolved_at: str,
    readme_sha256: str,
    license_ids: Sequence[str],
    readme_quote: str,
    readme_url: str | None = None,
) -> LicenseReceipt:
    """A receipt whose identity is the source's pin and whose primary evidence is a pinned README.

    ``readme_quote`` is one line the pinned card carries, such as its license line, and the
    SHA-256 pins the whole card. ``readme_url`` names the card and defaults to the Hugging Face
    card of ``dataset_id`` at ``revision``; a source pinned by URL and digest passes the upstream
    card's URL, so the receipt identity stays the pin ``require_license`` compares.
    """
    url = huggingface_readme_url(dataset_id, revision) if readme_url is None else readme_url
    return LicenseReceipt(
        source_id=source_id,
        dataset_id=dataset_id,
        revision=revision,
        resolved_at=resolved_at,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            readme_evidence(
                url,
                readme_sha256=readme_sha256,
                license_ids=license_ids,
                readme_quotes=(readme_quote,),
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )
