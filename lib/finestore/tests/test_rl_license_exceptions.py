# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A registry ban may carry the provenance of a source-scoped reversal."""

from finestore.rl.licenses import LicenseBan, LicenseBanException, LicenseClass


def ban(**changes) -> LicenseBan:
    return LicenseBan(
        source_id="Marin:math",
        upstream_id="math",
        upstream_revision="a" * 40,
        classification=LicenseClass.RESTRICTED,
        license_ids=["cc-by-nc-4.0"],
        reason="Non-commercial only",
        evidence_urls=["https://example.com/license"],
        decided_at="2026-12-01",
        decision_by="coordinator",
        issue_url="https://github.com/marin-community/marin/issues/11497",
        **changes,
    )


def test_a_ban_without_an_exception_keeps_its_standing():
    assert ban().exception is None


def test_a_ban_exception_records_its_pin_use_and_ruling():
    exception = LicenseBanException(
        upstream_revision="b" * 40,
        use="train",
        receipt_sha256="c" * 64,
        rationale="The pinned subset is permissively licensed.",
        evidence_urls=["https://github.com/marin-community/marin/issues/2"],
        decided_at="2026-12-02",
        decision_by="coordinator",
    )
    parsed = ban(exception=exception.model_dump(mode="json"))
    assert parsed.exception is not None
    assert parsed.exception.use == "train"
    assert parsed.exception.upstream_revision == "b" * 40
