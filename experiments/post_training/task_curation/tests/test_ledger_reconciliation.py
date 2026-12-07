# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The retirement-ledger reconciliation command's fail-closed contract.

A repair landing that retires a source's manual exclusion claim supersedes the
ledger's ``retired_admission_check`` row; the reconciliation re-stages the
ledger without that row, cites the repair admission, and lands the pointer
re-pin through atlas-push. The tests cover the authorization gate (a row with
no landed repair admission is refused, a foreign disposition is refused) and
the staged update's exact shape.
"""

import hashlib
import json
from pathlib import Path

import pytest

from experiments.post_training.task_curation import ledger_reconciliation_command as command
from experiments.post_training.task_curation import registry


@pytest.fixture
def ledger_checkout(tmp_path, monkeypatch) -> Path:
    checkout = tmp_path / "checkout"
    pointer = checkout / command.LEDGER_RELPATH
    pointer.parent.mkdir(parents=True)
    ledger = tmp_path / "ledger.json"
    ledger.write_text(
        json.dumps(
            {
                "entries": [
                    {"id": "Fixture:repaired", "disposition": "retired_admission_check"},
                    {"id": "Fixture:unadmitted", "disposition": "retired_admission_check"},
                    {"id": "Fixture:foreign", "disposition": "retired_receipt_binding"},
                ]
            }
        )
    )
    reference = {
        "repo": "fixture/registry",
        "revision": "f" * 40,
        "path": "ledger.json",
        "sha256": hashlib.sha256(ledger.read_bytes()).hexdigest(),
    }
    pointer.write_text(json.dumps(reference))

    def download(**kwargs):
        assert kwargs == {
            "repo_id": reference["repo"],
            "repo_type": "dataset",
            "revision": reference["revision"],
            "filename": reference["path"],
        }
        return str(ledger)

    monkeypatch.setattr(registry, "hf_hub_download", download)
    return checkout


def test_reconciliation_refuses_a_row_with_no_repair_admission(ledger_checkout):
    """A ledger row no claim retirement cites cannot leave the retired set."""
    with pytest.raises(ValueError, match="No landed repair admission cites these rows"):
        command.reconcile_ledger(
            ledger_checkout,
            ("Fixture:unadmitted",),
            repo="fixture/registry",
            parent_revision="0" * 40,
        )


def test_reconciliation_refuses_a_foreign_disposition(ledger_checkout):
    """Only retired_admission_check rows reconcile; receipt-binding rows do not."""
    with pytest.raises(ValueError, match="Only retired_admission_check rows reconcile"):
        command.reconcile_ledger(
            ledger_checkout,
            ("Fixture:foreign",),
            repo="fixture/registry",
            parent_revision="0" * 40,
        )


def test_reconciliation_refuses_an_unknown_row(ledger_checkout):
    with pytest.raises(ValueError, match="carries no rows"):
        command.reconcile_ledger(
            ledger_checkout,
            ("Test:Not-In-The-Ledger",),
            repo="fixture/registry",
            parent_revision="0" * 40,
        )


def test_reconciliation_stages_the_repaired_rows_out(ledger_checkout):
    """The staged update drops exactly the repair-admitted rows and cites their admissions."""
    repaired = "Fixture:repaired"
    checkout = ledger_checkout
    records = checkout / command.RECORD_DIRECTORY
    records.mkdir(parents=True)
    admission = {
        "repo": "fixture/registry",
        "revision": "a" * 40,
        "path": f"registry-objects/{'a' * 64}.json",
        "sha256": "a" * 64,
    }
    (records / "retirement.json").write_text(
        json.dumps(
            {
                "kind": "atlas-repair-claim-retirement-v1",
                "source_id": repaired,
                "repair_admission": admission,
            }
        )
    )
    result = command.reconcile_ledger(
        checkout,
        (repaired,),
        repo="fixture/registry",
        parent_revision="f" * 40,
    )
    assert result["staged"]["dropped"] == {repaired: registry.RegistryReference.model_validate(admission)}
    assert [entry["id"] for entry in result["remaining"]] == ["Fixture:unadmitted", "Fixture:foreign"]
    # a row among the requested that carries no repair admission is refused,
    # not silently dropped
    (records / "retirement.json").unlink()
    with pytest.raises(ValueError, match="No landed repair admission cites these rows"):
        command.reconcile_ledger(
            checkout,
            (repaired,),
            repo="fixture/registry",
            parent_revision="f" * 40,
        )
