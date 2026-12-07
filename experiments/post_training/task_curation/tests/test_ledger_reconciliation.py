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

import json
from pathlib import Path

import pytest

from experiments.post_training.task_curation import ledger_reconciliation_command as command

CHECKOUT = Path(__file__).resolve().parents[4]
LEDGER = CHECKOUT / "experiments/post_training/task_curation/retired-inventory-only.json"
RECORDS = CHECKOUT / "experiments/post_training/task_curation/datasets/claim_retirements"


def test_reconciliation_refuses_a_row_with_no_repair_admission():
    """A ledger row no claim retirement cites cannot leave the retired set."""
    with pytest.raises(ValueError, match="No landed repair admission cites these rows"):
        command.reconcile_ledger(
            CHECKOUT,
            ("Anthropic:hh_rlhf/harmless-base",),
            repo="open-athena/marin-rl-data-atlas-registry",
            parent_revision="0" * 40,
        )


def test_reconciliation_refuses_a_foreign_disposition():
    """Only retired_admission_check rows reconcile; the swe-rebench receipt-binding row does not."""
    with pytest.raises(ValueError, match="Only retired_admission_check rows reconcile"):
        command.reconcile_ledger(
            CHECKOUT,
            ("TaskTrove:laion__exp_rpt_scaffold-v3",),
            repo="open-athena/marin-rl-data-atlas-registry",
            parent_revision="0" * 40,
        )


def test_reconciliation_refuses_an_unknown_row():
    with pytest.raises(ValueError, match="carries no rows"):
        command.reconcile_ledger(
            CHECKOUT,
            ("Test:Not-In-The-Ledger",),
            repo="open-athena/marin-rl-data-atlas-registry",
            parent_revision="0" * 40,
        )


def test_reconciliation_stages_the_repaired_rows_out(tmp_path, monkeypatch):
    """The staged update drops exactly the repair-admitted rows and cites their admissions."""
    hs3_multi = "Nemotron:nemotron_ultra_mopd/hs3_multi"
    checkout = tmp_path / "checkout"
    (checkout / "experiments/post_training/task_curation").mkdir(parents=True)
    (checkout / command.LEDGER_RELPATH).write_text(
        json.dumps({"repo": "fixture", "revision": "f" * 40, "path": "ledger.json", "sha256": "0" * 64})
    )
    ledger = {
        "entries": [
            {"id": hs3_multi, "disposition": "retired_admission_check"},
            {"id": "Anthropic:hh_rlhf/harmless-base", "disposition": "retired_admission_check"},
        ]
    }
    monkeypatch.setattr(
        command,
        "read_registry_document",
        lambda _pointer: ledger,
    )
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
                "source_id": hs3_multi,
                "repair_admission": admission,
            }
        )
    )
    result = command.reconcile_ledger(
        checkout,
        (hs3_multi,),
        repo="fixture/registry",
        parent_revision="f" * 40,
    )
    assert set(result["staged"]["dropped"]) == {hs3_multi}
    assert [entry["id"] for entry in result["remaining"]] == ["Anthropic:hh_rlhf/harmless-base"]
    # a row among the requested that carries no repair admission is refused,
    # not silently dropped
    (records / "retirement.json").unlink()
    with pytest.raises(ValueError, match="No landed repair admission cites these rows"):
        command.reconcile_ledger(
            checkout,
            (hs3_multi,),
            repo="fixture/registry",
            parent_revision="f" * 40,
        )
