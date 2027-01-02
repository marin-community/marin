# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for the P1 Lean and math sources (openai-math, Lean Arena, Nemotron Lean v4.34.1, FormalVerse)."""

import gzip
import io
import json
import tarfile
import tempfile
from pathlib import Path

from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.calibforge_fixtures import write_tar_gz
from experiments.post_training.task_curation.datasets.lean import (
    formalverse,
    lean_arena,
    nemotron_lean_v4,
    openai_math,
    statement_source,
)
from experiments.post_training.task_curation.datasets.lean.lean_grade import Contract
from experiments.post_training.task_curation.datasets.lean.proofs import LEAN_PROOF_CONTROLS
from experiments.post_training.task_curation.sources import all_sources
from experiments.post_training.task_curation.tests.conversion import fixture_context


def _row(data: dict, dataset: str = "fixture") -> RawRow:
    return RawRow(
        "row-0",
        Source(dataset=dataset, revision="0" * 40, row="0", importer_revision="1"),
        data,
    )


def _package(files: dict[str, str]) -> bytes:
    def fill(archive: tarfile.TarFile) -> None:
        for name, text in sorted(files.items()):
            raw = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))

    return write_tar_gz(fill)


def _contract(task: TaskSpec) -> dict:
    config = next(item for item in task.resources.verifier if item.path == "config.json")
    return json.loads(resource_bytes(config))


OPENAI_CHALLENGE = """import Mathlib

namespace Demo

/-- A demo theorem. -/
theorem demo (n : Nat) : n + 0 = n := by
  sorry

end Demo
"""

OPENAI_TASK_TOML = """[task]
name = "openai-math/demo"
description = "Prove Demo in Lean 4."

[metadata]
challenge = "Demo"
theorems = ["Demo.demo"]
definition_holes = []
"""


def test_openai_math_converts_single_target_challenge():
    row = _row(
        {
            "name": "demo",
            "archive": _package(
                {
                    "task.toml": OPENAI_TASK_TOML,
                    "tests/Challenge.lean": OPENAI_CHALLENGE,
                    "tests/task.json": "{}",
                }
            ),
        }
    )
    task = openai_math.convert(row, fixture_context(openai_math.source().config))
    assert isinstance(task, TaskSpec)
    frozen = _contract(task)
    assert frozen["target"] == "Demo.demo"
    assert frozen["statement"].endswith(":=")
    assert "Prove Demo in Lean 4." in task.context.events[0].content
    assert task.labels["target"] == "Demo.demo"
    negative = LEAN_PROOF_CONTROLS.negative(task)
    assert negative is not None


def test_openai_math_rejects_multi_target_and_definition_holes():
    toml = OPENAI_TASK_TOML.replace('theorems = ["Demo.demo"]', 'theorems = ["Demo.demo", "Demo.other"]')
    row = _row(
        {
            "name": "demo",
            "archive": _package(
                {
                    "task.toml": toml,
                    "tests/Challenge.lean": OPENAI_CHALLENGE,
                    "tests/task.json": "{}",
                }
            ),
        }
    )
    result = openai_math.convert(row, fixture_context(openai_math.source().config))
    assert isinstance(result, ImportRejection)
    assert result.reason == "multiple_targets"

    holes = _row(
        {
            "name": "demo",
            "archive": _package(
                {
                    "task.toml": OPENAI_TASK_TOML.replace("definition_holes = []", 'definition_holes = ["f"]'),
                    "tests/Challenge.lean": OPENAI_CHALLENGE,
                    "tests/task.json": "{}",
                }
            ),
        }
    )
    result = openai_math.convert(holes, fixture_context(openai_math.source().config))
    assert isinstance(result, ImportRejection)
    assert result.reason == "definition_holes"


def test_lean_arena_read_splits_multiple_theorems_and_converts_one_target():
    row = {
        "id": "arena-demo",
        "env": "demo-env",
        "family": "demo",
        "difficulty": 1,
        "msc": "05",
        "path": "tasks/demo-env/arena-demo",
        "seed": 0,
        "kind": "prove",
        "instruction": "Prove both theorems.",
        "start_file": (
            "import Mathlib\n\n"
            "theorem first (n : Nat) : n + 0 = n := by\n  sorry\n\n"
            "theorem second (n : Nat) : 0 + n = n := by\n  sorry\n"
        ),
    }
    define = {**row, "id": "arena-define", "kind": "define", "start_file": "import Mathlib\n\ndef f : Nat := sorry\n"}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "train.jsonl"
        path.write_text("\n".join(json.dumps(item) for item in (row, define)) + "\n")
        rows = list(lean_arena.read_lean_arena_rows(path, fixture_context(lean_arena.source().config)))
    assert [item.get("target_name") for item in rows] == ["first", "second", None]
    context = fixture_context(lean_arena.source().config)
    for split in rows[:2]:
        task = lean_arena.convert(_row(split), context)
        assert isinstance(task, TaskSpec)
        assert _contract(task)["statement"].endswith(":=")
        assert "Prove both theorems." in task.context.events[0].content
    rejected = lean_arena.convert(_row(rows[2]), context)
    assert isinstance(rejected, ImportRejection)
    assert rejected.reason == "unsupported_definition"


FORMALVERSE_ROW = {
    "id": "fv-demo",
    "informal_statement": "Show that 150 - (80 + 60 - 15) = 25.",
    "formal_statement": (
        "import Mathlib.Tactic\n\n"
        "theorem my_favorite_theorem : (150 : Nat) - ((80 : Nat) + (60 : Nat) - (15 : Nat)) = 25 := by sorry"
    ),
    "source": "NuminaMath",
    "topic_label": "Arithmetic",
    "model": "gpt-oss-120b",
}


def test_formalverse_freezes_statement_and_keeps_informal_context():
    task = formalverse.convert(_row(FORMALVERSE_ROW), fixture_context(formalverse.source().config))
    assert isinstance(task, TaskSpec)
    frozen = _contract(task)
    assert frozen["target"] == "my_favorite_theorem"
    assert frozen["prefix"] == "import Mathlib"
    assert "150 - (80 + 60 - 15) = 25" in task.context.events[0].content
    assert task.labels["example_id"] == "fv-demo"
    assert task.tags and "kernel-replay" in task.tags


def test_formalverse_modernizes_legacy_mathlib_imports_and_binders():
    legacy = (
        "import Mathlib.Data.Nat.Basic\n"
        "import Mathlib.Algebra.BigOperators.Basic\n\n"
        "open BigOperators\n\n"
        "theorem my_favorite_theorem : (∑ i in range 4, i) = 6 := by sorry\n"
    )
    modern = formalverse.modernize_formal_statement(legacy)
    assert modern.count("import Mathlib\n") == 1
    assert "import Mathlib." not in modern
    assert "open scoped BigOperators" in modern
    assert "∑ i ∈ range 4" in modern


STATEMENT_LEAN = (
    "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n"
    "open Nat\n\ntheorem problem_42 : (1 : Nat) + 1 = 2 := by\n  sorry\n"
)
STATEMENT_ROW = {"uuid": "uuid-1", "name": "problem_42", "source": "aops", "lean": STATEMENT_LEAN}
PROOF_LEAN = (
    "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n"
    "open Nat\n\ntheorem problem_42 : (1 : Nat) + 1 = 2 := by\n"
    "  have h : (1 : Nat) = 1 := rfl\n  simp [h]\n"
)
PROOF_ROW = {
    "uuid": "uuid-1",
    "name": "problem_42",
    "source": "aops",
    "nemotron_turn": "first",
    "verified_by": "as_is",
    "statement_ported": False,
    "axioms": ["Classical.choice", "Quot.sound", "propext"],
    "lean": PROOF_LEAN,
}


def test_nemotron_statements_allows_aesop_import_and_freezes_statement():
    context = fixture_context(nemotron_lean_v4._source("statements").config)
    task = nemotron_lean_v4.convert_statement(_row(STATEMENT_ROW), context)
    assert isinstance(task, TaskSpec)
    frozen = _contract(task)
    assert frozen["target"] == "problem_42"
    assert "import Aesop" in frozen["prefix"]
    assert frozen["statement"].endswith(":=")


def test_nemotron_proofs_freeze_statement_and_submit_golden_proof():
    context = fixture_context(nemotron_lean_v4._source("proofs").config)
    task = nemotron_lean_v4.convert_proof(_row(PROOF_ROW), context)
    assert isinstance(task, TaskSpec)
    frozen = _contract(task)
    assert frozen["target"] == "problem_42"
    assert frozen["statement"].endswith(":=")
    assert "simp [h]" not in frozen["statement"]
    golden = nemotron_lean_v4.golden_proof(task)
    assert golden is not None
    assert "simp [h]" in golden.event.content
    negative = nemotron_lean_v4.PROOF_CONTROLS.negative(task)
    assert negative is not None


def test_nemotron_read_proof_rows_keeps_one_proof_per_theorem_name(tmp_path):
    path = tmp_path / "proofs.jsonl.gz"
    with gzip.open(path, "wb") as stream:
        stream.write((json.dumps(PROOF_ROW) + "\n").encode())
        stream.write((json.dumps({**PROOF_ROW, "uuid": "uuid-2", "verified_by": "mechanical"}) + "\n").encode())
    rows = list(nemotron_lean_v4.read_proof_rows(path, fixture_context(nemotron_lean_v4._source("proofs").config)))
    assert len(rows) == 1
    assert rows[0]["uuid"] == "uuid-1"


def test_statement_source_handles_namespaces_and_reports_multiple_theorems():
    source = "import Mathlib\n\nnamespace Alpha\n\ntheorem a (n : Nat) : n = n := by\n  sorry\n\nend Alpha\n"
    contract = statement_source.freeze_statement(source)
    assert isinstance(contract, Contract)
    assert contract.target == "Alpha.a"
    two = source.replace("end Alpha", "theorem b : True := by\n  sorry\n\nend Alpha")
    rejected = statement_source.freeze_statement(two)
    assert isinstance(rejected, ImportRejection)
    assert rejected.reason == "multiple_theorems"


def test_all_p1c_sources_are_registered_and_pass_the_license_gate():
    sources = all_sources()
    for source in (
        openai_math.source(),
        lean_arena.source(),
        *nemotron_lean_v4.sources(),
        formalverse.source(),
    ):
        assert source.info.id in sources
        sources[source.info.id].require_license()
        assert "rlvr" in source.info.tags
