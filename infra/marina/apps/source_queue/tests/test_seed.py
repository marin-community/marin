# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The #12649 snapshot and the committed seed rows agree, source by source."""

import json
from collections import Counter

import pytest

from infra.marina.apps.source_queue import seed
from infra.marina.apps.source_queue.server import seed_data


def test_parity_every_source_row_in_the_issue_is_queued():
    parsed = seed.parse_source_tables(seed.SNAPSHOT.read_text())
    expected = {(source.origin, source.origin_label) for source in parsed}
    queued = {(row["origin"], row["origin_label"]) for row in seed_data.SOURCES}
    assert expected == queued


def test_parity_covers_the_body_and_every_comment_with_sources():
    parsed = seed.parse_source_tables(seed.SNAPSHOT.read_text())
    origins = Counter(source.origin for source in parsed)
    assert set(origins) == {"body", "2026-12-15T17:29:22Z", "2026-12-17T21:05:24Z", "2026-12-18T16:23:03Z"}
    assert origins["body"] > 250
    assert origins["2026-12-15T17:29:22Z"] == 138


def test_every_queued_source_has_a_stable_unique_key():
    keys = [row["key"] for row in seed_data.SOURCES]
    assert len(keys) == len(set(keys))
    assert all(row["name"] for row in seed_data.SOURCES)
    assert all(row["kind"] in {"rl", "sft"} for row in seed_data.SOURCES)
    assert all(row["state"] in {"not_started", "in_progress", "blocked", "ingested", "rejected"} for row in seed_data.SOURCES)


def test_both_queues_are_populated():
    kinds = Counter(row["kind"] for row in seed_data.SOURCES)
    assert kinds["rl"] > 400
    assert kinds["sft"] > 40


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("BixBench, BiomniBench-DA, lab-bench", ["BixBench", "BiomniBench-DA", "lab-bench"]),
        ("CLI-Gym / CLI-Universe", ["CLI-Gym / CLI-Universe"]),
        ("FWeindel TermiGen / SETA / TMax", ["FWeindel TermiGen", "SETA", "TMax"]),
        ("Interactive-runtime sets (agenttuning, mind2web, …)", ["Interactive-runtime sets (agenttuning, mind2web, …)"]),
        (
            "mlfoundations/Click-100k (GUI click grounding: description, reward; RL)",
            ["mlfoundations/Click-100k (GUI click grounding: description, reward; RL)"],
        ),
    ],
)
def test_grouped_rows_split_only_where_the_issue_names_separate_datasets(label, expected):
    assert seed.split_members(label)[0] == expected


def test_grouped_row_keeps_its_shared_description():
    members, tail = seed.split_members(
        "FineEnvs repo2rlenv apache family: pr-diff, pr-runtime (repo-derived SWE envs; RL)"
    )
    assert members == [
        "FineEnvs repo2rlenv apache family: pr-diff",
        "FineEnvs repo2rlenv apache family: pr-runtime",
    ]
    assert tail == "repo-derived SWE envs; RL"


def test_sections_map_to_queue_states():
    rows = {row["name"]: row for row in seed_data.SOURCES}
    assert rows["ASDiv:asdiv"]["state"] == "rejected"
    assert rows["ASDiv:asdiv"]["category"] == "Terminal closures"
    assert rows["pafitis:hardmath"]["state"] == "in_progress"
    assert rows["pafitis:hardmath"]["category"] == "Lexical remediation required"
    assert rows["SETA"]["state"] == "blocked"
    assert rows["SETA"]["category"] == "Not yet ingested / Blocked"


def test_issue_priorities_are_preserved_before_any_approved_priority_is_loaded():
    rows = {row["name"]: row for row in seed_data.SOURCES}
    assert rows["CLI-Gym / CLI-Universe"]["issue_priority"] == "P1"
    assert rows["BixBench"]["issue_priority"] == "P1"
    assert rows["nvidia/Nemotron-SFT-BBQ-v1 (social-bias questions, 6,000 synthetic conversations; SFT)"][
        "issue_priority"
    ] is None
    assert all("priority" not in row for row in seed_data.SOURCES)


def test_available_sources_are_checked_off_by_the_atlas_reconciliation():
    atlas = json.loads(seed.ATLAS_STATUS.read_text())
    available = {record["id"] for record in atlas["sources"]}
    reconciled = [
        row for row in seed_data.SOURCES if row["atlas_source_id"] and row["atlas_source_id"] in available
    ]
    assert reconciled
    assert all(row["state"] == "ingested" for row in reconciled)
    assert all(row["ingested_by"] == "atlas-reconcile" for row in reconciled)
    assert all(row["atlas_status"] == "Available" for row in reconciled)


def test_sft_sources_are_not_prioritized():
    sft = [row for row in seed_data.SOURCES if row["kind"] == "sft"]
    assert all(row["issue_priority"] in {None, "P1", "P2", "P3"} for row in seed_data.SOURCES)
    assert all("priority" not in row for row in sft)
