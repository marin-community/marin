# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The chip-design and scientific-simulator candidate queue in ``CANDIDATES.md``.

The page is the ingest queue, so the suite checks the properties a worker relies on before it
declares a source: each row's verdict is what the shared license policy derives from its ids, a
training row is never a benchmark, a banned row records why, and every environment key resolves.
"""

import re
from pathlib import Path

import pytest
from finestore.rl.licenses import LicenseVerdict, license_verdict

from experiments.post_training.task_curation.datasets.environments import CHIP_SIM_ENVIRONMENTS

CANDIDATES = Path(__file__).resolve().parents[1] / "CANDIDATES.md"
REGISTERED = ("SiliconGym-Data", "rtl-single-rl-pool", "CodeV-R1", "VeriThoughts", "VeriMM")
TIER_PRIORITY = ("a", "b", "f", "g", "c", "d", "e")
DISPOSITIONS = ("train", "decontamination", "banned")
REQUIRED_DECONTAMINATION = ("cvdp", "verilog-eval", "rtllm")


def _table_block() -> list[str]:
    text = CANDIDATES.read_text()
    assert "## Candidates" in text
    block = text.split("## Candidates", 1)[1].split("\n## ", 1)[0]
    return [line for line in block.splitlines() if line.startswith("| ")]


def _rows() -> list[dict[str, str]]:
    lines = _table_block()
    header = [cell.strip() for cell in lines[0].strip("|").split("|")]
    rows = []
    for line in lines[2:]:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        assert len(cells) == len(header), f"{line} has {len(cells)} cells, not {len(header)}"
        rows.append(dict(zip(header, cells, strict=True)))
    return rows


def test_every_row_states_the_licenses_its_verdict_follows():
    for row in _rows():
        ids = tuple(row["data license"].split())
        assert ids, row["source"]
        assert row["verdict"] == license_verdict(ids).value, row["source"]


def test_only_permissive_rows_are_training_rows():
    for row in _rows():
        assert row["disposition"] in DISPOSITIONS, row["source"]
        if row["disposition"] == "train":
            assert license_verdict(tuple(row["data license"].split())) is LicenseVerdict.ALLOWED, row["source"]


def test_a_banned_row_records_a_reason_and_runs_nowhere():
    for row in _rows():
        if row["disposition"] != "banned":
            continue
        assert row["verdict"] != LicenseVerdict.ALLOWED.value, row["source"]
        assert row["reason"], row["source"]
        assert row["environment"] == "-", row["source"]


def test_the_eval_benchmarks_are_decontamination_only():
    rows = {row["source"]: row for row in _rows()}
    for source in REQUIRED_DECONTAMINATION:
        row = rows[source]
        assert row["disposition"] == "decontamination", source
        assert license_verdict(tuple(row["data license"].split())) is LicenseVerdict.ALLOWED, source
        assert row["environment"] in CHIP_SIM_ENVIRONMENTS, source


def test_the_queue_orders_rows_by_priority_and_covers_every_fast_tier():
    tiers = [row["tier"] for row in _rows()]
    assert set(tiers) <= set(TIER_PRIORITY)
    assert [TIER_PRIORITY.index(tier) for tier in tiers] == sorted(TIER_PRIORITY.index(tier) for tier in tiers)
    training_tiers = {row["tier"] for row in _rows() if row["disposition"] == "train"}
    assert training_tiers >= {"a", "b", "f", "g"}


def test_every_usable_row_pins_an_immutable_revision():
    for row in _rows():
        if row["disposition"] == "banned":
            continue
        assert re.search(r"@[0-9a-f]{40}\b|v\d+\.\d+\.\d+(\.\d+)?\b", row["upstream pin"]), row["source"]


def test_every_queued_environment_key_resolves():
    for row in _rows():
        if row["disposition"] == "banned":
            continue
        assert row["environment"] in CHIP_SIM_ENVIRONMENTS, row["source"]


def test_the_queue_does_not_restate_the_registered_chip_sources():
    sources = {row["source"] for row in _rows()}
    assert not sources & set(REGISTERED)


@pytest.mark.parametrize("source", [row["source"] for row in _rows()])
def test_a_source_appears_once(source):
    assert [row["source"] for row in _rows()].count(source) == 1
