# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Served lifecycle rows fall back instead of taking the site down on legacy drift."""

from infra.marina.apps.rl_data_catalog.server.lifecycle import served_lifecycle_row


def test_legacy_note_claim_is_served_without_strict_evidence():
    """A pre-migration load recorded free-text note evidence; serving keeps it readable."""
    row = {
        "id": "Marin:legacy",
        "display_name": "Marin · legacy",
        "status": "Excluded",
        "stage": None,
        "owner": None,
        "exclusion_claims": [
            {"reason": "archive-integrity-failed", "evidence": {"kind": "note", "message": "legacy note"}}
        ],
        "pending_claims": [],
        "consumer_findings": [],
        "intended_use": None,
        "data_restriction": "open",
        "content_withheld": False,
        "method_tags": [],
        "replacement_source_id": None,
        "notes": "",
    }

    served = served_lifecycle_row(row)

    assert served["status"] == "Excluded"
    assert served["exclusion_claims"][0]["evidence"]["message"] == "legacy note"


def test_forward_compatible_extra_fields_do_not_raise():
    row = {
        "id": "Marin:future",
        "display_name": "Marin · future",
        "status": "Available",
        "stage": None,
        "owner": None,
        "exclusion_claims": [],
        "pending_claims": [],
        "consumer_findings": [],
        "intended_use": "train",
        "data_restriction": "open",
        "content_withheld": False,
        "method_tags": ["RL"],
        "replacement_source_id": None,
        "notes": "",
        "a_field_a_newer_load_added": 1,
    }

    served = served_lifecycle_row(row)

    assert served["status"] == "Available"
    assert "a_field_a_newer_load_added" not in served
