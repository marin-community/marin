# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The evaldash local (Postgres-free) store and its API, exercised over generated fixtures.

These cover the ``MemoryRecordStore`` reads, the null-metric sample-reader fix, and the HTTP surface
a local dashboard serves with no database or cluster.
"""

import asyncio
from collections.abc import Iterator

import pytest
from evaldash import app as evaldash_app
from evaldash import fixtures, metrics, samples
from evaldash.catalog import CatalogFilters
from evalrecords.eval_measurements import measurement_from_record
from evalrecords.records import EvalRunRecord, RLAttemptRef, RunStatus, list_records, write_record
from marina.apps import RegisteredApi
from starlette.testclient import TestClient


@pytest.fixture
def store(tmp_path) -> evaldash_app.MemoryRecordStore:
    fixtures.build_fixtures(str(tmp_path))
    store = evaldash_app.MemoryRecordStore()
    store.refresh(list_records(str(tmp_path)))
    return store


@pytest.fixture
def registered_api(store) -> RegisteredApi:
    # No prefixes, so no background ingest: the store is already populated from fixtures, and this
    # keeps the test hermetic (it never scans the remote gs://+s3:// defaults).
    config = evaldash_app.EvaldashConfig.from_env({"EVALDASH_STORE": "local", "RECORDS_PREFIXES": " "})
    return evaldash_app.build_api(store, evaldash_app.NullClusterGateway(), config)


@pytest.fixture
def client(registered_api: RegisteredApi) -> Iterator[TestClient]:
    with TestClient(registered_api.app) as client:
        yield client


def _panel(store, **kwargs):
    return store.panel(metrics.panel_request(**kwargs), None, False)


def test_metadata_tracks_replaced_snapshots_and_keeps_returned_root_request_owned(tmp_path):
    store = evaldash_app.MemoryRecordStore()
    assert store.meta()["models"] == []
    fixtures.build_fixtures(str(tmp_path))
    records = list_records(str(tmp_path))
    store.refresh(records)
    metadata = store.meta()
    assert "snowball" in metadata["models"]
    metadata["current_user"] = "previous-viewer"
    metadata["store"] = "previous-response"
    fresh = store.meta()
    assert "current_user" not in fresh
    assert "store" not in fresh

    record = records[0].model_copy(
        update={
            "model": records[0].model.model_copy(update={"name": "replacement-model"}),
            "user": "replacement-user",
            "version": "replacement-cohort",
            "hardware": records[0].hardware.model_copy(update={"accelerator": "replacement-accelerator"}),
        }
    )
    store.refresh([record])
    replaced = store.meta()
    assert replaced["models"] == ["replacement-model"]
    assert replaced["run_facets"]["version"] == ["replacement-cohort"]
    assert replaced["facets"]["user"] == ["replacement-user"]
    assert replaced["facets"]["accelerator"] == ["replacement-accelerator"]
    assert metadata["models"] == fresh["models"]


def test_a_request_without_a_cohort_reads_the_newest_result_across_cohorts(client):
    assert client.get("/meta").json()["default_cohort"] == "all"
    for params in ({}, {"cohort": ""}, {"cohort": "all"}):
        request = client.get("/panel", params=params).json()["request"]
        assert (request["cohort"], request["cohort_version"]) == ("latest_valid", None)
    comparison = client.get("/compare", params={"models": "snowball,qwen3-8b"})
    assert comparison.status_code == 200


def test_comparison_models_api_lists_cohorts_and_keeps_archived_candidates(client, store):
    store.set_model_archived("qwen3-8b", True, None)
    payload = client.get("/comparison-models", params={"cohort": "2026.07.19", "benchmarks": "mmlu"}).json()

    assert payload["models"] == ["qwen3-8b"]
    assert payload["default_cohort"] == "all"
    assert "2026.07.19" in payload["versions"]
    assert "eval-policy-2026-09-24-verified" in payload["verified_cohorts"]


def test_model_catalog_paginates_recorded_activity_within_cohort(client, store, tmp_path):
    template = list_records(str(tmp_path))[0]
    records = [
        template.model_copy(
            update={
                "run_id": run_id,
                "created_at": f"2026-01-{day:02d}T00:00:00+00:00",
                "model": template.model.model_copy(update={"name": model}),
                "evaluation": template.evaluation.model_copy(update={"name": eval_name}),
                "version": version,
            }
        )
        for day, (run_id, model, eval_name, version) in enumerate(
            [
                ("older-alpha", "alpha", "mmlu", "v1"),
                ("newer-alpha", "alpha", "mmlu", "v1"),
                ("other-cohort", "alpha", "gsm8k", "v2"),
                ("newest-beta", "beta@aaaaaaaaaaaa", "drop", "v1"),
            ],
            1,
        )
    ]
    store.refresh(records)
    store.set_model_archived("beta", True, None)

    params = {"cohort": "v1", "limit": 1}
    page = client.get("/catalog/models", params=params).json()
    assert page["total"] == 1
    (alpha,) = page["rows"]
    assert (alpha["model"], alpha["run_count"], alpha["benchmark_count"]) == ("alpha", 2, 1)
    assert alpha["latest_run"]["run_id"] == "newer-alpha"

    params["include_archived"] = "1"
    page = client.get("/catalog/models", params=params).json()
    assert page["total"] == 2
    assert [(row["model"], row["archived"]) for row in page["rows"]] == [("beta@aaaaaaaaaaaa", True)]
    assert client.get("/catalog/models", params={**params, "offset": 1}).json()["rows"] == [alpha]

    (all_cohorts,) = client.get("/catalog/models", params={"q": " ALPHA "}).json()["rows"]
    assert (all_cohorts["run_count"], all_cohorts["benchmark_count"]) == (3, 2)
    assert all_cohorts["latest_run"]["run_id"] == "other-cohort"


def test_memory_store_panel_takes_each_benchmark_from_its_newest_run(store):
    panel = _panel(store)
    qwen = next(row for row in panel["rows"] if row["model"] == "qwen3-8b")
    # qwen3-8b has a 2026.07.19 and a 2026.07.21 launch; mmlu comes from the newer one.
    assert qwen["cells"]["mmlu"]["version"] == "2026.07.21"
    assert qwen["cells"]["mmlu"]["value"] == pytest.approx(0.719)


def test_running_step_does_not_publish_its_recorded_score(client, store, tmp_path):
    records = list_records(str(tmp_path))
    newest = max(
        (record for record in records if record.model.name == "qwen3-8b" and record.evaluation.name == "mmlu"),
        key=lambda record: record.created_at,
    )
    running = newest.model_copy(update={"step_status": "RUNNING"})
    assert measurement_from_record(running) is not None
    store.refresh([running if record.run_id == newest.run_id else record for record in records])

    qwen = next(row for row in _panel(store)["rows"] if row["model"] == "qwen3-8b")
    assert qwen["cells"]["mmlu"]["run_id"] != newest.run_id
    request = metrics.panel_request()
    assert all(point["run_id"] != newest.run_id for point in store.history("qwen3-8b", "mmlu", request))
    detail = store.model_detail("qwen3-8b", request)
    assert detail is not None
    assert all(point["run_id"] != newest.run_id for point in detail["history"]["mmlu"])
    (run,) = client.get("/catalog", params={"view": "runs", "q": newest.run_id, "status": "running"}).json()["rows"]
    assert run["run_id"] == newest.run_id
    assert run["status"] == "running"


def test_panel_reports_coverage_of_the_selected_benchmarks(store):
    rows = {row["model"]: row for row in _panel(store)["rows"]}
    # snowball ran every headline suite; llama3-8b only mmlu and aime. Coverage makes that visible, and no
    # cross-benchmark mean is offered to paper over the difference.
    assert rows["snowball"]["covered"] == 6
    assert rows["llama3-8b"]["covered"] == 2
    assert rows["snowball"]["aggregate"] is None


def test_panel_keeps_only_models_with_the_full_selection_when_asked(store):
    complete = _panel(store, benchmarks=("mmlu", "gsm8k-0shot"), completeness=metrics.Completeness.COMPLETE_PANEL)

    models = {row["model"] for row in complete["rows"]}
    assert "snowball" in models
    assert "llama3-8b" not in models


def test_agentic_cell_carries_its_coverage_and_a_wider_interval(store):
    """The aime fixture lost one of ten trials to a timeout: its interval covers the ungraded trial
    rather than assuming it would have gone either way."""
    row = next(row for row in _panel(store)["rows"] if row["model"] == "snowball")

    aime = row["cells"]["aime"]
    assert aime["interval_kind"] == "identified"
    assert aime["coverage"] == pytest.approx(0.9)
    assert aime["errors"] == {"AgentTimeoutError": 1}
    assert aime["high"] - aime["low"] >= 0.1


def test_launch_catalog_rolls_up_mixed_launch_status(client):
    groups = {group["group_id"]: group for group in client.get("/catalog").json()["rows"]}
    # tootsie-8b's launch has a success, an eval failure, and an infra failure -> mixed.
    assert groups["tootsie-8b-2026.07.20"]["status"] == "mixed"
    assert groups["snowball-2026.07.20"]["status"] == "succeeded"
    assert groups["snowball-2026.07.20"]["n_succeeded"] == 7


def test_launch_catalog_does_not_invent_evaluator_failure(client, store, tmp_path):
    record = list_records(str(tmp_path))[0]
    records = [
        record.model_copy(update={"run_id": status.value, "status": status})
        for status in [RunStatus.ARTIFACT_FAILED, RunStatus.INFRA_FAILED, RunStatus.FAILED]
    ]
    records[-1] = records[-1].model_copy(update={"user": "second-submitter", "created_at": "2026-11-24T00:00:00+00:00"})
    store.refresh(records[:2])
    assert client.get("/catalog").json()["rows"][0]["status"] == "mixed"
    store.refresh(records)
    assert client.get("/catalog").json()["rows"][0]["status"] == "failed"
    (launch,) = client.get("/catalog", params={"user": record.user, "status": "mixed"}).json()["rows"]
    assert launch["user_name"] == record.user
    assert launch["n_evals"] == 2


def test_legacy_run_listing_returns_filtered_array(client):
    rows = client.get(
        "/runs",
        params={"model": "tootsie-8b", "group": "tootsie-8b-2026.07.20", "status": "infra_failed", "limit": 1},
    ).json()
    assert [row["run_id"] for row in rows] == ["tootsie-8b-2026.07.20-aime"]


def test_ungraded_sample_does_not_count_as_incorrect_answer(store):
    # The snowball mmlu fixture includes one ungraded row (correct=None, no primary metric). It must
    # read back without a validation error and keep an empty metrics map rather than a null value.
    record = store.get_record("snowball-2026.07.20-mmlu")
    assert record is not None
    results_path = record["results_path"]
    page = samples.fetch_samples(results_path, "mmlu", offset=0, limit=50, correct="all")
    ungraded = [row for row in page.rows if row.correct is None]
    assert len(ungraded) == 1
    assert ungraded[0].metrics == {}

    # The ungraded row is its own bucket: it is excluded from both correct and incorrect, so the
    # three counts partition the graded rows and `ungraded` accounts for the rest.
    assert page.counts.model_dump() == {"all": 5, "correct": 3, "incorrect": 1, "ungraded": 1}

    only_ungraded = samples.fetch_samples(results_path, "mmlu", offset=0, limit=50, correct="ungraded")
    assert [row.doc_id for row in only_ungraded.rows] == [ungraded[0].doc_id]

    incorrect = samples.fetch_samples(results_path, "mmlu", offset=0, limit=50, correct="incorrect")
    assert all(row.correct is False for row in incorrect.rows)


def test_aime_fixture_orders_differently_by_score_and_by_lower_bound(client):
    """Guards the fixture property the local dashboard demonstrates: one column whose score order is
    not its lower-bound order. The panel sorts on the score and Compare ranks on the interval, and the
    SPA sort itself is not exercised here; the intervals come from the engine, not from the fixture.
    """
    rows = client.get("/panel", params={"cohort": "all"}).json()["rows"]
    cells = {row["model"]: row["cells"]["aime"] for row in rows if "aime" in row["cells"]}

    by_score = sorted(cells, key=lambda model: -cells[model]["value"])
    by_lower_bound = sorted(cells, key=lambda model: -cells[model]["low"])

    assert by_score == ["llama3-8b", "snowball", "qwen3-8b"]
    assert by_lower_bound == ["qwen3-8b", "llama3-8b", "snowball"]


def test_aime24_fixture_uses_item_level_uncertainty(client):
    rows = client.get("/panel", params={"cohort": "all"}).json()["rows"]
    cell = next(row for row in rows if row["model"] == "snowball")["cells"]["aime24"]

    assert cell["metric"] == "accuracy"  # the legacy alias for accuracy_avg
    assert "no_dispersion" not in cell["flags"]
    assert cell["repeat_aggregation"]["n_items"] == 30
    assert cell["repeat_aggregation"]["n_trials"] == 300
    assert cell["repeat_aggregation"]["stderr_basis"] == "item_bernoulli_n_minus_1"
    assert cell["low"] < cell["value"] < cell["high"]
    assert cell["high"] - cell["low"] > 0.2

    detail = client.get(f"/runs/{cell['run_id']}").json()["headline"]
    assert detail["repeat_aggregation"]["n_repeats"] == 10
    assert detail["low"] == pytest.approx(cell["low"])

    model = client.get("/models/snowball").json()
    history = model["history"]["aime24"]
    assert any(point["run_id"] == cell["run_id"] and point["low"] == pytest.approx(cell["low"]) for point in history)

    comparison = client.get(
        "/compare", params={"models": "snowball,tootsie-8b", "cohort": "2026.07.20", "benchmarks": "aime24"}
    ).json()
    compared = next(row for row in comparison["rows"] if row["benchmark"] == "aime24")
    assert compared["cells"]["snowball"]["repeat_aggregation"]["n_trials"] == 300
    assert (gap := next(iter(compared["differences"].values())))["high"] - gap["low"] > 0.2


def test_api_surface_over_fixtures(client):
    meta = client.get("/meta").json()
    assert meta["store"] == "memory"
    assert "snowball" in meta["models"]
    assert meta["verified_cohorts"] == ["eval-policy-2026-09-16-verified", "eval-policy-2026-09-24-verified"]

    panel = client.get("/panel", params={"cohort": "all"}).json()
    assert set(panel["benchmarks"]) >= {"mmlu", "arc-challenge", "gsm8k-0shot"}
    assert panel["request"]["min_coverage"] == pytest.approx(0.9)

    runs = client.get("/catalog", params={"view": "runs", "limit": 100}).json()["rows"]
    assert len(runs) == 21
    # Rows carry version (from the record jsonb) so the client can facet on it.
    assert any(row["version"] == "2026.07.20" for row in runs)
    assert {row["version"] for row in runs} >= {"2026.07.19", "2026.07.20", "2026.07.21"}

    detail = client.get("/runs/snowball-2026.07.20-mmlu").json()
    assert detail["status"] == "succeeded"
    assert detail["eval"]["name"] == "mmlu"
    # The detail endpoint attaches the rolled-up headline grade and the captured timing window.
    assert detail["headline"]["metric"] == "accuracy"
    assert detail["headline"]["value"] == pytest.approx(0.741)
    assert detail["timing"]["started_at"] and detail["timing"]["finished_at"]
    # The detail endpoint resolves the declared protocol metric for the run page's top table; the
    # harness's own metric spelling stays on the record for the folded raw table.
    assert detail["metric_rows"] == [
        {"task": "mmlu", "metric": "accuracy", "value": pytest.approx(0.741), "declared": True}
    ]
    # Serving params round-trip through the record and reach the detail response.
    assert detail["serving"]["tensor_parallel_size"] == 8
    assert detail["serving"]["extra"]["temperature"] == "0.0"

    tasks = client.get("/runs/snowball-2026.07.20-mmlu/samples/tasks").json()
    assert tasks["available"] is True

    samples_page = client.get("/runs/snowball-2026.07.20-mmlu/samples", params={"task": "mmlu"}).json()
    assert samples_page["total"] == 5
    assert samples_page["primary_metric"] == "acc,none"


def test_agent_operation_schema_requires_executable_inputs(registered_api: RegisteredApi):
    operations = {operation.name: operation for operation in asyncio.run(registered_api.mcp.list_tools())}

    assert operations["read_logs"].parameters["required"] == ["run_id", "role"]
    assert operations["read_samples"].parameters["required"] == ["run_id", "task"]
    assert operations["read_history"].parameters["required"] == ["model", "task"]


def test_run_detail_headline_is_null_for_a_failed_run(client):
    # The math500 run failed before producing metrics, so there is no grade to roll up; timing is
    # still present because the run had a wall-clock window before it failed.
    detail = client.get("/runs/tootsie-8b-2026.07.20-math500").json()
    assert detail["status"] == "failed"
    assert detail["headline"] is None
    assert detail["timing"]["finished_at"]


def test_unverified_policy_run_has_no_headline_in_detail_or_group(store, client):
    record = store.get_record("snowball-2026.07.20-mmlu")
    assert record is not None
    invalid = EvalRunRecord.model_validate(record).model_copy(update={"version": "eval-policy-2026-09-24-verified"})
    store.refresh([invalid])

    detail = client.get(f"/runs/{invalid.run_id}").json()
    assert detail["headline"] is None
    assert detail["policy_violations"]

    group = client.get("/groups").json()[0]
    assert group["evals"][0]["headline"] is None


@pytest.fixture
def comparison_client(client, store):
    records = [
        EvalRunRecord.model_validate(store.get_record(f"{model}-{version}-{benchmark}")).model_copy(
            update={"version": "2026.07.20"}
        )
        for model, version in (("snowball", "2026.07.20"), ("qwen3-8b", "2026.07.21"))
        for benchmark in ("mmlu", "arc-challenge")
    ]
    store.refresh(records)
    return client


def test_api_compare_reports_shared_benchmarks_and_their_difference_intervals(comparison_client):
    comparison = comparison_client.get("/compare", params={"models": "snowball,qwen3-8b", "cohort": "2026.07.20"}).json()

    assert set(comparison["shared"]) >= {"mmlu", "arc-challenge"}
    mmlu = next(row for row in comparison["rows"] if row["benchmark"] == "mmlu")
    assert mmlu["leader"] in ("snowball", "qwen3-8b")
    # The leader is not compared with itself; every other model gets an interval for its gap.
    assert set(mmlu["differences"]) == set(mmlu["cells"]) - {mmlu["leader"]}
    (gap,) = mmlu["differences"].values()
    assert gap["low"] <= gap["high"]


def test_api_compare_applies_the_selection_it_is_given(comparison_client):
    comparison = comparison_client.get(
        "/compare", params={"models": "snowball,qwen3-8b", "benchmarks": "mmlu", "cohort": "2026.07.20"}
    ).json()

    assert comparison["benchmarks"] == ["mmlu"]
    assert comparison["shared"] == ["mmlu"]


def test_api_compare_spans_cohorts_when_all_cohorts_are_selected(client):
    response = client.get("/compare", params={"models": "snowball,qwen3-8b", "cohort": "all"})

    assert response.status_code == 200
    comparison = response.json()
    assert comparison["shared"]
    versions = {cell["version"] for row in comparison["rows"] for cell in row["cells"].values()}
    assert versions >= {"2026.07.20", "2026.07.21"}

    panel = client.get("/panel", params={"cohort": "all"}).json()
    panel_cells = {row["model"]: row["cells"] for row in panel["rows"]}
    assert "mmlu" in comparison["shared"]
    mmlu = next(row for row in comparison["rows"] if row["benchmark"] == "mmlu")
    for model in ("snowball", "qwen3-8b"):
        assert mmlu["cells"][model]["run_id"] == panel_cells[model]["mmlu"]["run_id"]
    assert {cell["version"] for cell in mmlu["cells"].values()} == {"2026.07.20", "2026.07.21"}


def test_api_selects_unversioned_records_by_name(client):
    assert "unversioned" in client.get("/meta").json()["versions"]

    panel = client.get("/panel", params={"cohort": "unversioned"}).json()

    assert {row["model"] for row in panel["rows"]} == {"llama3-8b"}
    assert {cell["version"] for row in panel["rows"] for cell in row["cells"].values()} == {None}


def test_api_compare_rejects_a_request_it_cannot_answer(client):
    assert client.get("/compare", params={"models": "snowball"}).status_code == 400
    assert client.get("/compare", params={"models": "a,b,c,d,e"}).status_code == 400


def test_api_panel_rejects_an_unusable_query_rather_than_answering_a_different_one(client):
    """A typo'd aggregate policy and "no aggregate" are different questions, so the server does not
    silently substitute one for the other."""
    bad_policy = client.get("/panel", params={"aggregate": "mena"})
    assert bad_policy.status_code == 400
    assert "unknown aggregate policy" in bad_policy.json()["error"]

    assert client.get("/panel", params={"min_coverage": "ninety"}).status_code == 400
    assert client.get("/panel", params={"min_coverage": "90"}).status_code == 400
    assert client.get("/panel", params={"min_benchmark_coverage": "ninety"}).status_code == 400
    assert client.get("/panel", params={"min_benchmark_coverage": "90"}).status_code == 400


def test_api_agentic_artifact_is_run_local(client):
    rid = "snowball-2026.07.20-aime"
    page = client.get(f"/runs/{rid}/samples", params={"task": "aime"}).json()
    trajectory_uri = page["rows"][0]["trajectory_uri"]
    assert trajectory_uri
    artifact = client.get(f"/runs/{rid}/samples/artifact", params={"uri": trajectory_uri}).json()
    assert artifact["available"] is True
    assert artifact["media_type"] == "application/json"


def test_ingestor_surfaces_parse_failures(tmp_path):
    # The fixtures include one malformed record.json; an ingest pass keeps the good records and reports
    # the bad one on its prefix probe rather than dropping it silently -- what the Debug view shows.
    fixtures.build_fixtures(str(tmp_path))
    store = evaldash_app.MemoryRecordStore()
    ingestor = evaldash_app.Ingestor(store, (str(tmp_path),), interval=999)

    asyncio.run(ingestor.run_once())

    probe = ingestor.status()["prefixes"][0]
    assert probe["record_count"] == 21
    assert probe["error"] is None
    assert len(probe["parse_failures"]) == 1
    assert probe["parse_failures"][0]["path"].endswith("20260722-000000-legacy-mmlu-broken/record.json")
    assert "launch_host" in probe["parse_failures"][0]["error"]


def test_memory_store_deduplicates_migrated_runs_with_canonical_precedence(tmp_path):
    source = tmp_path / "source"
    fixtures.build_fixtures(str(source))
    record = list_records(str(source))[0]
    canonical = tmp_path / "canonical"
    legacy = tmp_path / "legacy"
    write_record(record.model_copy(update={"description": "canonical"}), str(canonical))
    write_record(record.model_copy(update={"description": "legacy"}), str(legacy))
    store = evaldash_app.MemoryRecordStore()
    store.refresh(list_records(str(canonical)) + list_records(str(legacy)))

    assert store.catalog_runs(CatalogFilters(), offset=0, limit=1).total == 1
    stored = store.get_record(record.run_id)
    assert stored is not None
    assert stored["description"] == "canonical"


def test_api_jobs_degrade_without_a_cluster(client):
    # The local NullClusterGateway reports every role unreachable rather than reaching Iris.
    jobs = client.get("/runs/snowball-2026.07.20-mmlu/jobs").json()
    assert jobs["roles"]
    assert all(role["reachable"] is False for role in jobs["roles"])


@pytest.mark.parametrize("view", ["runs", "launches"])
def test_catalog_filters_find_older_models_before_limiting(client, view):
    base = {"view": view, "limit": 1}
    newest = client.get("/catalog", params=base).json()["rows"]
    assert newest[0]["model_name"] != "snowball"
    rows = client.get(
        "/catalog",
        params={
            **base,
            "model": "snowball",
            "eval": "mmlu",
            "version": "2026.07.20",
            "status": "succeeded",
            "accelerator": "v6e-8",
        },
    ).json()["rows"]
    assert len(rows) == 1
    assert rows[0]["model_name"] == "snowball"
    assert rows[0]["version"] == "2026.07.20"
    assert client.get("/catalog", params={**base, "accelerator": "not-present"}).json()["rows"] == []
    assert client.get("/catalog", params={**base, "version": "not-present"}).json()["rows"] == []
    assert client.get("/catalog", params={**base, "eval": "not-present"}).json()["rows"] == []


def test_rl_checkpoint_scores_filter_by_native_run(client, store):
    native_id = "checkpoints/mochi-rl/learning-medium"
    reference = RLAttemptRef(run_id=native_id, attempt_id="attempt")
    record = EvalRunRecord.model_validate(store.get_record("snowball-2026.07.20-mmlu"))
    store.refresh(
        [
            record.model_copy(update={"rl_attempt": reference.model_copy(update={"step": 0})}),
            record.model_copy(update={"run_id": "legacy", "rl_attempt": reference}),
            record.model_copy(
                update={"run_id": "retry", "rl_attempt": RLAttemptRef(run_id=native_id, attempt_id="retry", step=0)}
            ),
            record.model_copy(
                update={"run_id": "other", "rl_attempt": reference.model_copy(update={"run_id": "other", "step": 0})}
            ),
        ]
    )
    params = {"rl_run": native_id, "status": "succeeded"}
    runs = {row["run_id"]: row for row in client.get("/runs", params=params).json()}
    assert set(runs) == {record.run_id, "legacy", "retry"}
    assert runs[record.run_id]["rl_step"] == 0 and runs["legacy"]["rl_step"] is None
    assert runs[record.run_id]["rl_attempt_id"] == reference.attempt_id
    headline = metrics.record_headline(record)
    assert headline is not None and runs[record.run_id]["score"] == headline["value"]
    [launch] = client.get("/groups", params=params).json()
    assert {member["run_id"] for member in launch["evals"]} == runs.keys()
    [selected] = client.get("/catalog", params=params | {"view": "runs", "rl_attempt": "attempt", "rl_step": 0}).json()[
        "rows"
    ]
    assert (selected["run_id"], selected["rl_attempt_id"], selected["rl_step"]) == (record.run_id, "attempt", 0)


def test_legacy_group_listing_preserves_siblings_and_rollup(client):
    rows = client.get("/groups", params={"model": "tootsie-8b", "eval": "mmlu", "status": "mixed"}).json()
    assert len(rows) == 1
    assert rows[0]["status"] == "mixed"
    assert rows[0]["n_evals"] == 7
    assert {member["status"] for member in rows[0]["evals"]} == {"succeeded", "failed", "infra_failed"}
    assert client.get("/groups", params={"model": "tootsie-8b", "eval": "mmlu", "status": "succeeded"}).json() == []


def test_run_filter_options_include_catalog_outside_recent_window(client):
    recent = client.get("/catalog", params={"view": "runs", "limit": 1}).json()["rows"]
    facets = client.get("/catalog/facets").json()["run_facets"]
    assert "snowball" in facets["model"]
    assert "snowball" != recent[0]["model_name"]
    all_runs = client.get("/catalog", params={"view": "runs", "limit": 1000}).json()["rows"]
    assert set(facets["eval"]) == {row["eval_name"] for row in all_runs}
    assert set(facets["version"]) == {row["version"] for row in all_runs if row["version"]}


@pytest.mark.parametrize(("view", "id_field"), [("launches", "group_id"), ("runs", "run_id")])
def test_catalog_searches_entire_snapshot_and_pages_ties(client, store, tmp_path, view, id_field):
    record = list_records(str(tmp_path))[0]
    matching = [
        record.model_copy(
            update={"run_id": f"run-{suffix}", "group_id": f"group-{suffix}", "description": "Straße checkpoint"}
        )
        for suffix in ("a", "b")
    ]
    newest = record.model_copy(
        update={"run_id": "run-c", "group_id": "group-c", "created_at": "2026-11-24T00:00:00+00:00"}
    )
    records = [*matching, newest]
    params = {"view": view, "q": "  STRASSE CHECKPOINT  ", "limit": 1}
    expected = [getattr(row, id_field) for row in reversed(matching)]
    for snapshot in (records, list(reversed(records))):
        store.refresh(snapshot)
        for offset, expected_id in enumerate(expected):
            page = client.get("/catalog", params={**params, "offset": offset}).json()
            assert page["total"] == 2
            assert [row[id_field] for row in page["rows"]] == [expected_id]
        assert client.get("/catalog", params={**params, "offset": 2}).json() == {"rows": [], "total": 2, "limit": 1}


def test_catalog_returns_mixed_launch_summary_and_paged_members(client):
    launch_id = "tootsie-8b-2026.07.20"
    page = client.get(
        "/catalog",
        params={"q": f"{launch_id}-MMLU", "model": "tootsie-8b", "eval": "mmlu", "status": "mixed", "limit": 1},
    ).json()
    assert page["total"] == 1
    (launch,) = page["rows"]
    assert launch["group_id"] == launch_id
    assert launch["status"] == "mixed"
    assert launch["n_evals"] == 7
    assert launch["n_succeeded"] == 5
    assert "evals" not in launch

    params = {"view": "runs", "q": launch_id, "group": launch_id, "limit": 1}
    member_page = client.get("/catalog", params={**params, "offset": 1}).json()
    assert member_page["total"] == 7
    assert [row["run_id"] for row in member_page["rows"]] == [f"{launch_id}-aime24"]

    members = client.get("/catalog", params={**params, "status": "infra_failed"}).json()
    assert members["total"] == 1
    assert [row["run_id"] for row in members["rows"]] == [f"{launch_id}-aime"]
    assert "mixed" in client.get("/catalog/facets").json()["run_facets"]["status"]
