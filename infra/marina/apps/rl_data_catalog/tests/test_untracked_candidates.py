# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The untracked-candidate diff excludes every source an Atlas row names."""

import json
from dataclasses import dataclass
from uuid import uuid4

from fastapi.testclient import TestClient
from marina.db import UrlDatabase, engine_for
from sqlalchemy import Engine, text

from infra.marina.apps.rl_data_catalog.migrate import apply_migrations
from infra.marina.apps.rl_data_catalog.server.app import create_api
from infra.marina.apps.rl_data_catalog.untracked_candidates import (
    INPUT_CANDIDATES,
    INPUT_QUEUE,
    INPUT_ROLLOUTS,
    CandidateUse,
    build_candidate_report,
)

ATLAS_RECORDS = (
    {"id": "CyberAgent:adtec", "display_name": "CyberAgent · adtec"},
    {"id": "TaskTrove:laion__toolscale-v4", "display_name": "TaskTrove · toolscale-v4"},
    {"id": "TaskTrove:laion__other-v4", "display_name": "TaskTrove · other-v4"},
    {"id": "TaskTrove:smartie-calibforge-rebuilt-v1", "display_name": "TaskTrove · calibforge-rebuilt-v1"},
)

QUEUE_ROWS = (
    {
        "key": "CyberAgent:adtec",
        "name": "cyberagent/AdTEC",
        "kind": "rl",
        "category": "security",
        "state": "not_started",
    },
    {
        "key": "candidate:new-agent",
        "name": "new-agent/bench (agentic)",
        "url": "https://huggingface.co/datasets/new-agent/bench",
        "kind": "rl",
        "category": "agentic",
        "state": "not_started",
    },
)

POOL_SOURCES = (
    {
        "slug": "calibforge",
        "label": "Calibforge",
        "repo": "open-athena/calibforge-v4-rebuilt-taskcompendium-20261209",
        "agentic": True,
        "license": "cc-by-4.0",
    },
    {
        "slug": "new_rollout_source",
        "label": "New rollout source",
        "repo": "new-rollout/source",
        "agentic": False,
        "license": "apache-2.0",
    },
)

CANDIDATES_MARKDOWN = """
| Dataset | Link | Status | Priority |
|---|---|---|---|
| Admitted aggregate components | https://huggingface.co/datasets/open-athena/components | Admitted | P1 |
| New-Agent-Bench | https://huggingface.co/datasets/new-agent/bench | Queued for SFT | P1 |
| Untracked binary | https://huggingface.co/datasets/new-agent/binary | Queued | P2 |
"""


def report():
    return build_candidate_report(
        atlas_records=ATLAS_RECORDS,
        queue_rows=QUEUE_ROWS,
        pool_sources=POOL_SOURCES,
        candidates_markdown=CANDIDATES_MARKDOWN,
    )


def test_atlas_row_in_any_status_is_not_a_candidate() -> None:
    result = report()
    queue = next(item for item in result.inputs if item.input == INPUT_QUEUE)
    assert (queue.rows, queue.already_in_atlas, queue.candidates) == (2, 1, 1)
    assert all(candidate.name != "cyberagent/AdTEC" for candidate in result.candidates)


def test_reviewed_pool_mapping_is_not_a_candidate() -> None:
    result = report()
    pool = next(item for item in result.inputs if item.input == INPUT_ROLLOUTS)
    assert pool.already_in_atlas == 1
    assert [candidate.name for candidate in result.candidates if candidate.name == "Calibforge"] == []


def test_hub_repo_without_a_named_declaration_stays_a_candidate() -> None:
    result = build_candidate_report(
        atlas_records=ATLAS_RECORDS,
        queue_rows=(),
        pool_sources=(
            {
                "slug": "tasktrove_unknown",
                "label": "TaskTrove:laion__unknown-v4",
                "repo": "open-thoughts/TaskTrove",
                "agentic": False,
                "license": "apache-2.0",
            },
        ),
        candidates_markdown="",
    )
    assert [candidate.name for candidate in result.candidates] == ["TaskTrove:laion__unknown-v4"]


def test_one_source_from_two_inputs_is_one_candidate_with_both_provenance() -> None:
    result = report()
    bench = [
        candidate
        for candidate in result.candidates
        if candidate.candidate_id.startswith("uc-") and candidate.name.lower().startswith("new-agent/bench")
    ]
    assert len(bench) == 1
    candidate = bench[0]
    assert {item.input for item in candidate.provenance} == {INPUT_QUEUE, INPUT_CANDIDATES}
    assert candidate.proposed_use is CandidateUse.RL_SFT
    assert candidate.origin_url == "https://huggingface.co/datasets/new-agent/bench"


def test_collection_rows_are_skipped_and_reported() -> None:
    result = report()
    assert "Admitted aggregate components" in result.skipped_rows
    assert [candidate.name for candidate in result.candidates if candidate.name == "Admitted aggregate components"] == []


def test_bare_path_segment_does_not_identify_a_source() -> None:
    result = build_candidate_report(
        atlas_records=(*ATLAS_RECORDS, {"id": "Nvidia:Nemotron-RL-litmus-bench-v0.2/train"}),
        queue_rows=(),
        pool_sources=(),
        candidates_markdown=(
            "| Dataset | Link | Status |\n|---|---|---|\n"
            "| Harbor:RenaissanceLabsEU/practice/train "
            "| https://huggingface.co/datasets/RenaissanceLabsEU/practice | Queued |\n"
        ),
    )
    assert [candidate.name for candidate in result.candidates] == ["Harbor:RenaissanceLabsEU/practice/train"]


def test_distinctive_trailing_name_matches_its_declaration() -> None:
    result = build_candidate_report(
        atlas_records=(*ATLAS_RECORDS, {"id": "PrimeIntellect:PrimeIntellect/Scale-SWE-Verified"}),
        queue_rows=(),
        pool_sources=(),
        candidates_markdown=(
            "| Dataset | Link | Status |\n|---|---|---|\n"
            "| Scale-SWE-Verified "
            "| https://huggingface.co/datasets/PrimeIntellect/Scale-SWE-Verified | Queued |\n"
        ),
    )
    assert result.candidates == ()
    assert [count.already_in_atlas for count in result.inputs if count.input == INPUT_CANDIDATES] == [1]


def test_untracked_candidate_route_serves_only_the_newest_snapshot(database_url: str) -> None:
    app = f"untracked_route_{uuid4().hex[:8]}"
    engine = engine_for(UrlDatabase(url=database_url), app)
    with engine.begin() as connection:
        apply_migrations(connection)
        connection.execute(
            text(
                "INSERT INTO atlas_v2_untracked_candidate_loads "
                "(load_id, atlas_load_id, atlas_main_commit, summary) "
                "VALUES ('old', 'atlas-old', 'a', :summary)"
            ),
            {"summary": json.dumps({"inputs": []})},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_v2_untracked_candidate_loads "
                "(load_id, atlas_load_id, atlas_main_commit, summary) "
                "VALUES ('new', 'atlas-new', 'b', :summary)"
            ),
            {
                "summary": json.dumps(
                    {"inputs": [{"input": INPUT_QUEUE, "rows": 2, "already_in_atlas": 1, "candidates": 1}]}
                )
            },
        )
        connection.execute(
            text(
                "INSERT INTO atlas_v2_untracked_candidates "
                "(candidate_id, name, source_key, origin_url, proposed_use, rationale, provenance, seed_load_id) "
                "VALUES ('uc-old', 'Old', 'old', NULL, 'RL', 'old', :provenance, 'old')"
            ),
            {"provenance": json.dumps([{"input": INPUT_QUEUE, "detail": "old"}])},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_v2_untracked_candidates "
                "(candidate_id, name, source_key, origin_url, proposed_use, rationale, provenance, seed_load_id) "
                "VALUES ('uc-new', 'New', 'new', NULL, 'SFT', 'new', :provenance, 'new')"
            ),
            {"provenance": json.dumps([{"input": INPUT_CANDIDATES, "detail": "queued"}])},
        )

    @dataclass(frozen=True)
    class Services:
        engine_: Engine

        def engine(self) -> Engine:
            return self.engine_

    response = TestClient(create_api(Services(engine))).get("/untracked-candidates")
    assert response.status_code == 200
    payload = response.json()
    assert [row["candidate_id"] for row in payload["candidates"]] == ["uc-new"]
    assert payload["inputs"] == [{"input": INPUT_QUEUE, "rows": 2, "already_in_atlas": 1, "candidates": 1}]
    assert payload["declaration"]["steps"], "the page shows the declaration step Atlas requires"
    assert response.json()["load"]["atlas_load_id"] == "atlas-new"
