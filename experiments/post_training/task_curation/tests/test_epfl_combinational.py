# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import struct
from pathlib import Path

import pytest

from experiments.post_training.task_curation.datasets.chip_sim.epfl_combinational import (
    epfl_combinational_grade as grade,
)
from experiments.post_training.task_curation.datasets.chip_sim.epfl_combinational import records
from experiments.post_training.task_curation.sources import all_sources, runnable_sources


def _aiger(header: str, outputs: tuple[int, ...], ands: tuple[tuple[int, int], ...]) -> bytes:
    body = b"".join(struct.pack(">I", literal) for literal in (*outputs, *[lit for gate in ands for lit in gate]))
    return f"{header}\n".encode() + body


TWO_INPUT_AND = _aiger("aig 3 2 0 1 1", (6,), ((2, 4),))
CHAIN = _aiger("aig 5 3 0 1 2", (10,), ((2, 4), (8, 6)))


ASCII_CHAIN = b"aig 5 3 0 1 2\n10\n4 2 4\n5 8 6\n"
# Standard binary AIGER delta encoding for the same 2-level chain:
# gate 0 (lhs=8) has fan-ins (4, 2) -> delta0=4, delta1=2;
# gate 1 (lhs=10) has fan-ins (8, 6) -> delta0=2, delta1=2.
MIXED_CHAIN = b"aig 5 3 0 1 2\n10\n" + bytes((4, 2, 2, 2))


def _tree(tmp_path: Path) -> Path:
    arithmetic = tmp_path / "arithmetic"
    arithmetic.mkdir(parents=True)
    (arithmetic / "tiny.aig").write_bytes(TWO_INPUT_AND)
    (arithmetic / "chain.aig").write_bytes(CHAIN)
    (arithmetic / "ascii.aig").write_bytes(ASCII_CHAIN)
    (arithmetic / "mixed.aig").write_bytes(MIXED_CHAIN)
    (tmp_path / "random_control").mkdir()
    return tmp_path


def test_the_aiger_reader_recovers_the_structural_label():
    assert records.summary(TWO_INPUT_AND) == records.Summary(inputs=2, outputs=1, ands=1, depth=1)
    assert records.summary(CHAIN) == records.Summary(inputs=3, outputs=1, ands=2, depth=2)
    assert records.summary(ASCII_CHAIN) == records.Summary(inputs=3, outputs=1, ands=2, depth=2)
    assert records.summary(MIXED_CHAIN) == records.Summary(inputs=3, outputs=1, ands=2, depth=2)
    assert records.summary(CHAIN).label == "3 inputs, 1 outputs, 2 AND gates"


def test_a_netlist_that_is_not_an_aiger_file_is_refused():
    with pytest.raises(ValueError, match="not an AIGER netlist"):
        records.summary(b"foo 3 2 0 1 1\n")


def test_each_circuit_becomes_a_size_row_and_a_depth_row_unless_the_depth_is_trivial(tmp_path):
    rows = records.read_records(_tree(tmp_path))
    assert [row["id"] for row in rows] == [
        "arithmetic:ascii:size",
        "arithmetic:ascii:depth",
        "arithmetic:chain:size",
        "arithmetic:chain:depth",
        "arithmetic:mixed:size",
        "arithmetic:mixed:depth",
        "arithmetic:tiny:size",
    ]
    chain = next(row for row in rows if row["id"] == "arithmetic:chain:size")
    assert chain["netlist"] == CHAIN
    assert "3 inputs, 1 outputs" in chain["prompt"]
    assert "strictly reduce the LUT-6 count" in chain["prompt"]
    assert "2 AND gates" in chain["prompt"]


def test_the_submission_must_be_a_bare_command_sequence():
    assert grade.script("```abc\nbalance\nrewrite\n```") == "balance; rewrite"
    assert grade.script("```text\nbalance; rewrite -z\n```") == "balance; rewrite -z"
    assert grade.script("```text\nread_aiger initial.aig\nbalance\n```") is None
    assert grade.script("```text\n&balance\n```") is None
    assert grade.script("") is None
    assert grade.script("```text\n// nothing\n```") is None


def test_abc_output_parsing_reads_the_mapped_statistics_and_the_equivalence_verdict():
    output = "chain : i/o = 3/1 lat = 0 nd = 2 edge = 8 aig = 2 lev = 2\n"
    assert grade.statistics(output) == (2, 2)
    assert grade.statistics("no statistics here") is None
    assert grade.equivalent("Networks are equivalent after sweeping.")
    assert not grade.equivalent("Networks are NOT EQUIVALENT")


def test_the_source_is_runnable_for_training_under_its_license_policy():
    source = all_sources()["lsils:benchmarks/epfl-combinational"]
    assert source.name in runnable_sources()
    assert source.intended_use.value == "train"
    source.require_license()
