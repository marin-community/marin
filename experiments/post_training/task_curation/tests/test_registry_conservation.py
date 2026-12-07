# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The release-audit conservation check: baseline entries survive into the cut."""

import json
import subprocess
from pathlib import Path

import pytest

from experiments.post_training.task_curation import registry_conservation as conservation


@pytest.fixture
def fake_git_history(tmp_path, monkeypatch):
    """A checkout whose committed pointers resolve through a fake reference layer."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=checkout, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=checkout, check=True)

    def read_documents(pointer: object) -> dict[str, dict[str, str]]:
        staged = json.loads(Path(pointer).read_text())
        return {"doc": staged}

    monkeypatch.setattr(conservation, "load_referenced_json", read_documents)
    return {"checkout": checkout}


def commit_pointer(history, pointer: str, entries: dict[str, str], *, message: str) -> None:
    target = history["checkout"] / pointer
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(entries, sort_keys=True) + "\n")
    subprocess.run(["git", "add", str(target)], cwd=history["checkout"], check=True)
    subprocess.run(["git", "commit", "-q", "-m", message], cwd=history["checkout"], check=True)


def revision(history) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=history["checkout"], capture_output=True, text=True
    ).stdout.strip()


def test_an_added_entry_conerves(fake_git_history):
    history = fake_git_history
    pointer = "experiments/post_training/task_curation/source_duplicate_acknowledgements.json"
    commit_pointer(history, pointer, {"k1": "v1"}, message="baseline")
    baseline = revision(history)
    commit_pointer(history, pointer, {"k1": "v1", "k2": "v2"}, message="cut adds k2")
    findings = conservation.conservation_findings(history["checkout"], baseline, removals={})
    assert findings == []


def test_a_dropped_entry_fails_without_a_declared_removal(fake_git_history):
    history = fake_git_history
    pointer = "experiments/post_training/task_curation/source_duplicate_acknowledgements.json"
    commit_pointer(history, pointer, {"k1": "v1", "k2": "v2"}, message="baseline")
    baseline = revision(history)
    commit_pointer(history, pointer, {"k1": "v1"}, message="cut drops k2")
    findings = conservation.conservation_findings(history["checkout"], baseline, removals={})
    assert len(findings) == 1
    assert "k2" in findings[0]
    assert "missing from the cut without a declared removal" in findings[0]


def test_a_declared_removal_passes(fake_git_history):
    history = fake_git_history
    pointer = "experiments/post_training/task_curation/source_duplicate_acknowledgements.json"
    commit_pointer(history, pointer, {"k1": "v1", "k2": "v2"}, message="baseline")
    baseline = revision(history)
    commit_pointer(history, pointer, {"k1": "v1"}, message="cut removes k2")
    findings = conservation.conservation_findings(history["checkout"], baseline, removals={pointer: {"k2"}})
    assert findings == []


def test_a_declared_removal_that_removes_nothing_fails(fake_git_history):
    """A removal naming a key the cut still carries is a misdeclared manifest."""
    history = fake_git_history
    pointer = "experiments/post_training/task_curation/source_duplicate_acknowledgements.json"
    commit_pointer(history, pointer, {"k1": "v1", "k2": "v2"}, message="baseline")
    baseline = revision(history)
    commit_pointer(history, pointer, {"k1": "v1x", "k2": "v2x"}, message="cut rebinds values only")
    findings = conservation.conservation_findings(history["checkout"], baseline, removals={pointer: {"k2"}})
    assert len(findings) == 1
    assert "the cut still carries" in findings[0]


def test_the_incident_shape_fails_end_to_end(fake_git_history):
    """A wholesale publish that replaces the document with only its own rows is caught."""
    history = fake_git_history
    pointer = "experiments/post_training/task_curation/source_duplicate_acknowledgements.json"
    commit_pointer(history, pointer, {f"k{i}": "v" for i in range(1022)}, message="baseline")
    baseline = revision(history)
    # The incident: a publish staging only its own three rows replaces the whole file.
    commit_pointer(history, pointer, {"a": "1", "b": "2", "c": "3"}, message="wholesale publish")
    findings = conservation.conservation_findings(history["checkout"], baseline, removals={})
    assert len(findings) == 1
    assert "1022 baseline key(s) missing from the cut without a declared removal" in findings[0]


def test_a_pointer_created_after_the_baseline_conserves_from_its_creation(fake_git_history):
    """A newer pointer's conservation starts at its creation commit, not the baseline."""
    history = fake_git_history
    pointer = "experiments/post_training/task_curation/datasets/license_receipts/index.json"
    first = "experiments/post_training/task_curation/source_duplicate_acknowledgements.json"
    commit_pointer(history, first, {"k1": "v1"}, message="baseline carries only the old pointer")
    baseline = revision(history)
    commit_pointer(history, pointer, {"r1": "v1"}, message="create the receipts pointer")
    commit_pointer(history, pointer, {"r1": "v1", "r2": "v2"}, message="cut adds a receipt")
    findings = conservation.conservation_findings(history["checkout"], baseline, removals={})
    assert findings == []


def test_read_removals_rejects_an_unknown_pointer():
    with pytest.raises(ValueError, match="unknown registry pointers"):
        conservation.read_removals_from_text('{"not/a/pointer.json": ["k"]}')


def test_entry_keys_rejects_a_non_keyed_document():
    with pytest.raises(ValueError, match="not a keyed map"):
        conservation.entry_keys({"part.json": ["a", "b"]})
