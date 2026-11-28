# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The registry pointer gate refuses a pointer whose pinned bytes moved."""


from experiments.post_training.task_curation import pointer_gate


def test_a_matching_pointer_passes(monkeypatch, tmp_path):
    pointer = tmp_path / "pointer.json"
    pointer.write_text("{}\n")
    monkeypatch.setattr(pointer_gate, "read_referenced_documents", lambda _path: {"doc.json": b"bytes"})
    assert pointer_gate.verify([pointer]) == 0


def test_a_mismatched_pointer_fails(monkeypatch, tmp_path, capsys):
    pointer = tmp_path / "pointer.json"
    pointer.write_text("{}\n")
    monkeypatch.setattr(
        pointer_gate,
        "read_referenced_documents",
        lambda _path: (_ for _ in ()).throw(ValueError("Referenced dataset bytes changed")),
    )
    assert pointer_gate.verify([pointer]) == 1
    assert "bytes changed" in capsys.readouterr().err


def test_one_failure_fails_the_whole_gate(monkeypatch, tmp_path):
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text("{}\n")
    bad.write_text("{}\n")
    monkeypatch.setattr(pointer_gate, "read_referenced_documents", lambda path: {"d": b"x"} if path == good else 1 / 0)
    assert pointer_gate.verify([good, bad]) == 1
