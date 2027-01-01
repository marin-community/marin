# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The untracked-candidate diff excludes every source an Atlas row names."""

import json
from dataclasses import dataclass
from typing import cast
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from marina.db import UrlDatabase, engine_for
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError, ProgrammingError

from infra.marina.apps.rl_data_catalog.migrate import apply_migrations
from infra.marina.apps.rl_data_catalog.seed_untracked_candidates import (
    apply_commands,
    candidate_table,
    require_priorities,
)
from infra.marina.apps.rl_data_catalog.server.app import create_api
from infra.marina.apps.rl_data_catalog.untracked_candidates import (
    INPUT_CANDIDATES,
    INPUT_QUEUE,
    INPUT_ROLLOUTS,
    CandidateInput,
    CandidatePriority,
    ProposedUse,
    Provenance,
    UntrackedCandidate,
    atlas_identities,
    build_candidate_report,
    report_payload,
    validate_candidate,
    validate_candidates,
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
    assert candidate.proposed_use is ProposedUse.RL_SFT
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


def test_origin_main_declarations_and_live_pending_or_excluded_rows_filter_candidates() -> None:
    result = build_candidate_report(
        atlas_records=(
            {
                "source_id": "OrgA:Declared",
                "upstream_dataset": "declared",
                "upstream_url": "https://huggingface.co/datasets/orga/declared",
                "dataset_id": "orga/declared",
            },
            {
                "id": "OrgB:PendingSrc",
                "status": "Pending",
                "dataset_id": "https://huggingface.co/datasets/orgb/pending",
            },
            {
                "id": "OrgC:ExcludedSrc",
                "status": "Excluded",
                "dataset_id": "orgc/excluded",
            },
            {
                "source_id": "OrgD:UrlOnly",
                "upstream_url": "https://huggingface.co/datasets/orgd/url-only",
            },
            {
                "source_id": "OrgE:DatasetName",
                "upstream_dataset": "dataset-name",
            },
        ),
        queue_rows=(
            {
                "key": "candidate:declared-by-dataset",
                "name": "Declared Dataset",
                "url": "https://huggingface.co/datasets/orga/declared",
                "kind": "rl",
                "category": "queued",
                "state": "not_started",
                "priority": "P1",
            },
            {
                "key": "candidate:url-row",
                "name": "URL Row",
                "url": "https://huggingface.co/datasets/orgd/url-only",
                "kind": "rl",
                "category": "queued",
                "state": "not_started",
                "priority": "P1",
            },
            {
                "key": "candidate:dataset-name",
                "name": "Dataset Name",
                "url": "https://huggingface.co/datasets/orge/elsewhere",
                "kind": "rl",
                "category": "queued",
                "state": "not_started",
                "priority": "P1",
            },
            {
                "key": "candidate:pending-row",
                "name": "Pending Source",
                "url": "https://huggingface.co/datasets/orgb/pending",
                "kind": "rl",
                "category": "queued",
                "state": "not_started",
                "priority": "P1",
            },
            {
                "key": "candidate:excluded-row",
                "name": "Excluded Source",
                "url": "https://huggingface.co/datasets/orgc/excluded",
                "kind": "rl",
                "category": "queued",
                "state": "not_started",
                "priority": "P1",
            },
            {
                "key": "candidate:still-untracked",
                "name": "Still Untracked",
                "url": "https://huggingface.co/datasets/orgd/untracked",
                "kind": "rl",
                "category": "queued",
                "state": "not_started",
                "priority": "P2",
            },
        ),
        pool_sources=(),
        candidates_markdown="",
    )
    assert [candidate.name for candidate in result.candidates] == ["Still Untracked"]
    queue = next(item for item in result.inputs if item.input == INPUT_QUEUE)
    assert (queue.rows, queue.already_in_atlas, queue.candidates) == (6, 5, 1)


def test_unprioritized_candidates_fail_closed_and_print_rows(capsys) -> None:
    result = build_candidate_report(
        atlas_records=(),
        queue_rows=(
            {
                "key": "candidate:needs-priority",
                "name": "Needs Priority",
                "url": "https://huggingface.co/datasets/example/needs-priority",
                "kind": "rl",
                "category": "queued",
                "state": "not_started",
            },
        ),
        pool_sources=(),
        candidates_markdown="",
    )
    with pytest.raises(ValueError, match="lack an explicit P0-P3 priority"):
        require_priorities(result.candidates)
    printed = capsys.readouterr().out
    assert result.candidates[0].candidate_id in printed
    assert "Needs Priority" in printed
    assert "https://huggingface.co/datasets/example/needs-priority" in printed
    assert "queued \\u00b7 not_started" in printed


def test_markdown_priority_is_seeded_with_the_candidate() -> None:
    result = build_candidate_report(
        atlas_records=(),
        queue_rows=(),
        pool_sources=(),
        candidates_markdown=(
            "| Dataset | Link | Status | Priority |\n|---|---|---|---|\n"
            "| Markdown Dataset | https://huggingface.co/datasets/example/markdown | Queued | P2 |\n"
        ),
    )
    assert [candidate.priority for candidate in result.candidates] == [CandidatePriority.P2]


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


def _candidate(
    name: str,
    *,
    source_key: str = "candidate:test",
    origin_url: str | None = "https://huggingface.co/datasets/example/test",
    priority: CandidatePriority | None = None,
) -> UntrackedCandidate:
    return UntrackedCandidate(
        candidate_id="uc-0000000000000000",
        name=name,
        source_key=source_key,
        origin_url=origin_url,
        proposed_use=ProposedUse.RL,
        rationale="Rationale.",
        provenance=(Provenance(CandidateInput.QUEUE, "queued"),),
        priority=priority,
    )


def _apply(tmp_path, *, served: str | None) -> list[str]:
    return apply_commands(
        app_id="app-id",
        load_id="load-new",
        summary={"atlas_load_id": "atlas-1", "atlas_main_commit": "abc", "summary": {"inputs": []}},
        parquet_path=tmp_path / "candidates.parquet",
        origin="https://public.applets.marina.oa.dev",
        served_load_id=served,
    )


def test_apply_commands_stage_rows_before_the_load_switches(tmp_path) -> None:
    commands = _apply(tmp_path, served="load-old")
    assert [command.split()[4] for command in commands] == [
        "sql",
        "table",
        "sql",
        "sql",
        "sql",
    ]
    assert "DELETE FROM atlas_v2_untracked_candidates WHERE seed_load_id =" in commands[0]
    assert "INSERT INTO atlas_v2_untracked_candidate_loads" in commands[2]
    assert "FROM atlas_v2_untracked_candidates WHERE seed_load_id <>" in commands[3]


def test_apply_commands_keep_served_rows_when_the_snapshot_is_unchanged(tmp_path) -> None:
    commands = _apply(tmp_path, served="load-new")
    assert not any("table load" in command for command in commands)
    assert not any("DELETE FROM atlas_v2_untracked_candidates WHERE seed_load_id =" in command for command in commands)
    assert "INSERT INTO atlas_v2_untracked_candidate_loads" in commands[0]


def test_candidate_snapshot_key_admits_a_staged_snapshot(database_url: str) -> None:
    app = f"candidate_staging_{uuid4().hex[:8]}"
    engine = engine_for(UrlDatabase(url=database_url), app)
    provenance = json.dumps([{"input": INPUT_QUEUE, "detail": "queued"}])
    with engine.begin() as connection:
        apply_migrations(connection)
        for load_id, candidate_id in (("old", "uc-shared"), ("old", "uc-dropped"), ("new", "uc-shared")):
            connection.execute(
                text(
                    "INSERT INTO atlas_v2_untracked_candidates "
                    "(candidate_id, name, source_key, origin_url, proposed_use, rationale, provenance, seed_load_id) "
                    "VALUES (:candidate_id, 'Shared', 'shared', NULL, 'RL', 'why', :provenance, :load_id)"
                ),
                {"candidate_id": candidate_id, "provenance": provenance, "load_id": load_id},
            )
        for load_id in ("old", "new"):
            connection.execute(
                text(
                    "INSERT INTO atlas_v2_untracked_candidate_loads "
                    "(load_id, atlas_load_id, atlas_main_commit, summary) "
                    "VALUES (:load_id, 'atlas', 'abc', :summary)"
                ),
                {"load_id": load_id, "summary": json.dumps({"inputs": []})},
            )

    @dataclass(frozen=True)
    class Services:
        engine_: Engine

        def engine(self) -> Engine:
            return self.engine_

    payload = TestClient(create_api(Services(engine))).get("/untracked-candidates").json()
    assert payload["load"]["load_id"] == "new"
    assert [row["candidate_id"] for row in payload["candidates"]] == ["uc-shared"]


def test_validator_rejects_non_dataset_rows() -> None:
    identities = atlas_identities(ATLAS_RECORDS)
    with pytest.raises(ValueError, match="GitHub issue"):
        validate_candidate(
            _candidate(
                "AlgoTune",
                origin_url="https://github.com/marin-community/marin/issues/7147",
            ),
            identities,
        )
    with pytest.raises(ValueError, match="not a dataset"):
        validate_candidate(
            _candidate("HAL harness", origin_url="https://github.com/princeton-pli/hal-harness"),
            identities,
        )
    with pytest.raises(ValueError, match="does not name one dataset repository"):
        validate_candidate(_candidate("TerminalTraj", origin_url="https://huggingface.co/m-a-p"), identities)
    with pytest.raises(ValueError, match="no origin URL"):
        validate_candidate(_candidate("No URL", origin_url=None), identities)


def test_validator_rejects_multi_dataset_rows() -> None:
    identities = atlas_identities(ATLAS_RECORDS)
    with pytest.raises(ValueError, match="multiple datasets"):
        validate_candidate(_candidate("One, Two", origin_url="https://huggingface.co/datasets/x/one"), identities)
    with pytest.raises(ValueError, match="multiple datasets"):
        validate_candidate(_candidate("One / Two", origin_url="https://huggingface.co/datasets/x/one"), identities)


def test_validator_rejects_atlas_overlaps() -> None:
    identities = atlas_identities(ATLAS_RECORDS)
    with pytest.raises(ValueError, match="overlaps Atlas"):
        validate_candidate(
            _candidate(
                "CyberAgent:adtec",
                source_key="CyberAgent:adtec",
                origin_url="https://huggingface.co/datasets/cyberagent/AdTEC",
            ),
            identities,
        )
    with pytest.raises(ValueError, match="overlaps Atlas"):
        validate_candidates(
            [
                _candidate(
                    "adtec",
                    source_key="candidate:adtec",
                    origin_url="https://huggingface.co/datasets/example/adtec",
                )
            ],
            identities,
        )


def test_build_expands_fineenvs_lists_and_drops_non_dataset_rows() -> None:
    result = build_candidate_report(
        atlas_records=ATLAS_RECORDS,
        queue_rows=(
            {
                "key": "candidate:issue",
                "name": "Issue row",
                "url": "https://github.com/marin-community/marin/issues/1",
                "kind": "rl",
                "category": "note",
                "state": "not_started",
                "priority": "P1",
            },
            {
                "key": "candidate:multi",
                "name": "One, Two",
                "url": "https://huggingface.co/datasets/x/one",
                "kind": "rl",
                "category": "note",
                "state": "not_started",
                "priority": "P2",
            },
            {
                "key": "candidate:fineenvs-repo2rlenv-repackages",
                "name": "FineEnvs repo2rlenv repackages: r2e-gym, scaler",
                "url": "https://huggingface.co/datasets/FineEnvs/repo2rlenv-swe-smith",
                "kind": "rl",
                "category": "queued",
                "state": "not_started",
                "priority": "P1",
            },
        ),
        pool_sources=(),
        candidates_markdown="",
    )
    assert [candidate.name for candidate in result.candidates] == [
        "FineEnvs/repo2rlenv-r2e-gym",
        "FineEnvs/repo2rlenv-scaler",
    ]
    assert {candidate.origin_url for candidate in result.candidates} == {
        "https://huggingface.co/datasets/FineEnvs/repo2rlenv-r2e-gym",
        "https://huggingface.co/datasets/FineEnvs/repo2rlenv-scaler",
    }
    assert all(candidate.priority is CandidatePriority.P1 for candidate in result.candidates)
    assert {"Issue row", "One, Two"} <= set(result.skipped_rows)


def test_candidate_enums_reject_arbitrary_strings() -> None:
    with pytest.raises(ValueError):
        ProposedUse("bogus")
    with pytest.raises(ValueError):
        CandidatePriority("P9")
    with pytest.raises(ValueError):
        CandidateInput("some random note")


def test_report_priority_is_seeded_and_table_carries_priority() -> None:
    result = build_candidate_report(
        atlas_records=ATLAS_RECORDS,
        queue_rows=(
            {
                "key": "candidate:human",
                "name": "Human Dataset",
                "url": "https://huggingface.co/datasets/example/human",
                "kind": "rl",
                "category": "queued",
                "state": "not_started",
                "priority": "P1",
            },
        ),
        pool_sources=(),
        candidates_markdown="",
    )
    payload = report_payload(result, atlas_load_id="load")
    candidate_rows = cast(list[dict[str, object]], payload["candidates"])
    assert candidate_rows[0]["priority"] == "P1"
    table = candidate_table(payload, "seed-load")
    assert table.column("priority").to_pylist() == ["P1"]


def _schema_engine(database_url: str) -> Engine:
    engine = engine_for(UrlDatabase(url=database_url), f"untracked_priority_{uuid4().hex[:8]}")
    with engine.begin() as connection:
        apply_migrations(connection)
    return engine


@dataclass(frozen=True)
class Services:
    engine_: Engine

    def engine(self) -> Engine:
        return self.engine_


def _insert_load(connection, load_id: str) -> None:
    connection.execute(
        text(
            "INSERT INTO atlas_v2_untracked_candidate_loads "
            "(load_id, atlas_load_id, atlas_main_commit, summary) "
            "VALUES (:load_id, 'atlas', 'sha', :summary)"
        ),
        {"load_id": load_id, "summary": json.dumps({"inputs": []})},
    )


def _insert_candidate(connection, candidate_id: str, load_id: str, *, priority: str | None = None) -> None:
    connection.execute(
        text(
            "INSERT INTO atlas_v2_untracked_candidates "
            "(candidate_id, name, source_key, origin_url, proposed_use, priority, rationale, provenance, seed_load_id) "
            "VALUES (:candidate_id, 'Alpha', 'alpha', 'https://huggingface.co/datasets/example/alpha', "
            "'RL', :priority, 'why', :provenance, :load_id)"
        ),
        {
            "candidate_id": candidate_id,
            "priority": priority,
            "provenance": json.dumps([{"input": "#12649 queue", "detail": "queued"}]),
            "load_id": load_id,
        },
    )


def test_m0011_checks_constrain_candidate_and_priority_columns(database_url: str) -> None:
    engine = _schema_engine(database_url)
    try:
        with engine.begin() as connection:
            _insert_load(connection, "load")
            _insert_candidate(connection, "uc-0000000000000001", "load", priority="P1")

        for bad_proposed_use in ("Bogus", "RL + weird"):
            with pytest.raises((IntegrityError, ProgrammingError)), engine.begin() as connection:
                connection.execute(
                    text(
                        "INSERT INTO atlas_v2_untracked_candidates (candidate_id, name, source_key, "
                        "origin_url, proposed_use, rationale, provenance, seed_load_id) "
                        "VALUES (:id, 'Bad', 'bad', 'https://huggingface.co/datasets/x/y', "
                        ":use, 'why', :provenance, 'load')"
                    ),
                    {
                        "id": f"uc-{uuid4().hex[:16]}",
                        "use": bad_proposed_use,
                        "provenance": json.dumps([{"input": "#12649 queue", "detail": "queued"}]),
                    },
                )
        with pytest.raises((IntegrityError, ProgrammingError)), engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_v2_untracked_candidates (candidate_id, name, source_key, "
                    "origin_url, proposed_use, priority, rationale, provenance, seed_load_id) "
                    "VALUES (:id, 'Bad', 'bad', 'https://huggingface.co/datasets/x/y', "
                    "'RL', 'P9', 'why', :provenance, 'load')"
                ),
                {
                    "id": f"uc-{uuid4().hex[:16]}",
                    "provenance": json.dumps([{"input": "#12649 queue", "detail": "queued"}]),
                },
            )
        with pytest.raises((IntegrityError, ProgrammingError)), engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_v2_untracked_candidates "
                    "(candidate_id, name, source_key, origin_url, proposed_use, rationale, provenance, seed_load_id) "
                    "VALUES (:id, 'Bad', 'bad', 'https://huggingface.co/datasets/x/y', 'RL', 'why', :provenance, 'load')"
                ),
                {
                    "id": f"uc-{uuid4().hex[:16]}",
                    "provenance": json.dumps([{"input": "agentslop", "detail": "x"}]),
                },
            )
        with pytest.raises((IntegrityError, ProgrammingError)), engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_v2_untracked_candidate_priorities (candidate_id, priority) " "VALUES (:id, 'P9')"
                ),
                {"id": f"uc-{uuid4().hex[:16]}"},
            )
        with engine.begin() as connection:
            connection.execute(
                text("INSERT INTO atlas_v2_untracked_candidate_priorities (candidate_id, priority) VALUES (:id, NULL)"),
                {"id": "uc-0000000000000001"},
            )
    finally:
        engine.dispose()


def test_priority_api_validates_and_persists_across_reseeds(database_url: str) -> None:
    engine = _schema_engine(database_url)
    candidate_id = "uc-0000000000000001"
    try:
        with engine.begin() as connection:
            _insert_load(connection, "load-a")
            _insert_candidate(connection, candidate_id, "load-a", priority="P2")
        client = TestClient(create_api(Services(engine)))

        initial = client.get("/untracked-candidates").json()["candidates"][0]
        assert initial["priority"] == "P2"

        saved = client.patch(f"/untracked-candidates/{candidate_id}/priority", json={"priority": "P0"})
        assert saved.status_code == 200
        assert saved.json() == {"candidate_id": candidate_id, "priority": "P0"}
        assert client.get("/untracked-candidates").json()["candidates"][0]["priority"] == "P0"

        invalid = client.patch(f"/untracked-candidates/{candidate_id}/priority", json={"priority": "P9"})
        assert invalid.status_code == 422
        missing = client.patch("/untracked-candidates/uc-missing/priority", json={"priority": "P1"})
        assert missing.status_code == 404

        with engine.begin() as connection:
            connection.execute(text("DELETE FROM atlas_v2_untracked_candidates WHERE seed_load_id = 'load-a'"))
            connection.execute(text("DELETE FROM atlas_v2_untracked_candidate_loads WHERE load_id = 'load-a'"))
            _insert_load(connection, "load-b")
            _insert_candidate(connection, candidate_id, "load-b", priority="P3")
        assert client.get("/untracked-candidates").json()["candidates"][0]["priority"] == "P0"

        cleared = client.patch(f"/untracked-candidates/{candidate_id}/priority", json={"priority": None})
        assert cleared.status_code == 200
        assert cleared.json()["priority"] is None
        assert client.get("/untracked-candidates").json()["candidates"][0]["priority"] is None
    finally:
        engine.dispose()


def test_untracked_candidates_automatically_hides_sources_added_to_atlas(database_url: str) -> None:
    engine = _schema_engine(database_url)
    try:
        with engine.begin() as connection:
            _insert_load(connection, "load-live")
            connection.execute(
                text(
                    "INSERT INTO atlas_v2_untracked_candidates "
                    "(candidate_id, name, source_key, origin_url, proposed_use, "
                    "priority, rationale, provenance, seed_load_id) "
                    "VALUES "
                    "('uc-0000000000000010', 'OrgA/BenchOne', 'orga:benchone', "
                    "'https://huggingface.co/datasets/OrgA/BenchOne', 'RL', 'P0', 'why', :prov, 'load-live'), "
                    "('uc-0000000000000011', 'OrgB/BenchTwo', 'orgb:benchtwo', "
                    "'https://huggingface.co/datasets/OrgB/BenchTwo', 'RL', 'P1', 'why', :prov, 'load-live'), "
                    "('uc-0000000000000012', 'OrgC/StillUntracked', 'orgc:stilluntracked', "
                    "'https://huggingface.co/datasets/OrgC/StillUntracked', 'RL', 'P2', 'why', :prov, 'load-live')"
                ),
                {"prov": json.dumps([{"input": "#155", "detail": "queued"}])},
            )
        client = TestClient(create_api(Services(engine)))

        before = [row["candidate_id"] for row in client.get("/untracked-candidates").json()["candidates"]]
        assert before == ["uc-0000000000000010", "uc-0000000000000011", "uc-0000000000000012"]

        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_v2_source_registry (source_id, status, upstream_json) "
                    "VALUES ('OrgA:BenchOne@fuzzed', 'Pending', CAST(:up AS JSONB))"
                ),
                {"up": json.dumps({"dataset_id": "OrgA/BenchOne"})},
            )
            connection.execute(
                text(
                    "INSERT INTO atlas_loads (load_id, catalog_root, snapshot_id, created_at) "
                    "VALUES ('atlas-load-1', 's3://bucket/root', 'snap-1', NOW())"
                ),
            )
            connection.execute(
                text(
                    "INSERT INTO atlas_current (name, load_id) VALUES ('latest', 'atlas-load-1') "
                    "ON CONFLICT (name) DO UPDATE SET load_id = EXCLUDED.load_id"
                )
            )
            connection.execute(
                text(
                    "INSERT INTO atlas_sources (load_id, id, declaration, latest_attempt_status, diagnostics) "
                    "VALUES ('atlas-load-1', 'OrgB:BenchTwo/train', "
                    "CAST(:decl AS JSONB), 'succeeded', CAST('{}' AS JSONB))"
                ),
                {"decl": json.dumps({})},
            )

        after = [row["candidate_id"] for row in client.get("/untracked-candidates").json()["candidates"]]
        assert after == ["uc-0000000000000012"]
        assert (
            client.patch("/untracked-candidates/uc-0000000000000010/priority", json={"priority": "P2"}).status_code
            == 404
        )
        assert (
            client.patch("/untracked-candidates/uc-0000000000000011/priority", json={"priority": "P2"}).status_code
            == 404
        )
        assert (
            client.patch("/untracked-candidates/uc-0000000000000012/priority", json={"priority": "P0"}).status_code
            == 200
        )
    finally:
        engine.dispose()
