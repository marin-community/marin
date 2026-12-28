# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from experiments.post_training.task_curation.datasets.chip_sim.openabc_d import openabc_d_grade as grade
from experiments.post_training.task_curation.datasets.chip_sim.openabc_d import records
from experiments.post_training.task_curation.sources import all_sources

BENCH = """\
# a small combinational design
.inputs a b c
.outputs g1
g0 = AND(a, b)
g1 = NOT(g0)
"""
CHAIN = """\
.inputs a b c
.outputs g3
g0 = AND(a, b)
g1 = OR(g0, c)
g2 = NAND(g1, a)
g3 = BUFF(g2)
"""


def _tree(tmp_path: Path) -> Path:
    directory = tmp_path / records.BENCH_DIRECTORY
    directory.mkdir(parents=True)
    (directory / "tiny_orig.bench").write_text(BENCH)
    (directory / "chain_orig.bench").write_text(CHAIN)
    (directory / "huge_orig.bench").write_bytes(b"# " + b"x" * records.NETLIST_LIMIT_BYTES)
    return tmp_path


def test_the_bench_reader_recovers_the_structural_label():
    assert records.summary(BENCH) == records.Summary(inputs=3, outputs=1, gates=2, depth=2)
    assert records.summary(CHAIN) == records.Summary(inputs=3, outputs=1, gates=4, depth=4)


def test_a_cyclic_or_unassigned_bench_gate_is_refused():
    with pytest.raises(ValueError, match="unassigned or cyclic"):
        records.summary(".inputs a\n.outputs g0\ng0 = AND(g0, a)\n")


def test_netlists_over_the_resource_limit_are_left_to_the_release_archive(tmp_path):
    rows = records.read_records(_tree(tmp_path))
    assert [row["id"] for row in rows] == [
        "chain:size",
        "chain:depth",
        "tiny:size",
        "tiny:depth",
    ]
    assert all(row["name"] != "huge" for row in rows)
    assert rows[0]["gates"] == 4
    assert "logic depth 4" in rows[0]["prompt"]
    assert "logic depth 2" in rows[3]["prompt"]
    assert rows[0]["netlist"] == CHAIN.encode()


def test_the_submission_must_be_a_bare_command_sequence():
    assert grade.script("```abc\nbalance\nrewrite -z\n```") == "balance; rewrite -z"
    assert grade.script("```text\nread_bench initial.bench\nbalance\n```") is None
    assert grade.script("```text\nwrite_aiger out.aig\n```") is None
    assert grade.script("no commands at all.") is None


def test_abc_output_parsing_reads_the_mapped_statistics_and_the_equivalence_verdict():
    assert grade.statistics("top : i/o = 3/1 nd = 9 lev = 4\n") == (9, 4)
    assert grade.statistics("") is None
    assert grade.equivalent("Networks are equivalent after sweeping.")
    assert not grade.equivalent("Networks are NOT EQUIVALENT")


def test_the_source_is_registered_for_training_with_its_release_terms():
    source = all_sources()["NYU-MLDA:OpenABC/initial-netlists"]
    assert source.name == "openabc-d-initial-netlists"
    assert source.intended_use.value == "train"
    receipt = source.info.license_receipt
    assert receipt is not None
    assert {license_id for evidence in receipt.evidence for license_id in evidence.license_ids} == {
        "bsd-3-clause",
        "cc-by-4.0",
    }
    assert "license:cc-by-4.0" in source.info.tags
    source.require_license()
