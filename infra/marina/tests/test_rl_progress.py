# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import copy
import json
from pathlib import Path

import pytest
from marina.applets import package_applet

from infra.marina.tests.rl_progress_fixtures import APPLET_ID, grader_report, progress_record

pytestmark = pytest.mark.integration


def _projection(record: dict, *, main_control: bool = False) -> dict:
    projected = record.copy()
    projected["has_grader_report"] = projected.pop("grader_report", None) is not None
    projected["has_launch_config"] = projected.pop("launch_config", None) is not None
    projected["is_main_control"] = main_control
    return projected


def test_overview_lists_only_recorded_registered_presets(rl_progress_client):
    client, _ = rl_progress_client
    api = f"/a/{APPLET_ID}/api"
    record = progress_record() | {"artifact_uri": "s3://example/registered-preset", "is_control": True, "branch": "main"}
    for model, series in (
        ("snowball", "learning-medium"),
        ("qwen3-0.6b", "scratch/check"),
        ("snowball", "weaver/seeded"),
    ):
        attempt = record | {
            "run_id": f"{model}/{series}",
            "model": model,
            "series": series,
            "branch": "main" if series == "learning-medium" else "feature",
            "evals": [{"suite": "eval_lite", "metric": "family_mean", "step": 1, "value": 0.5}],
        }
        response = client.post(f"{api}/runs", json=attempt)
        assert response.status_code == 200, response.text
    listing = client.get(f"{api}/runs?tracker=true").json()
    assert len(listing["runs"]) == 3
    assert client.get(f"{api}/landing").json()["choices"] == listing["choices"] == [["snowball", "learning-medium"]]


def test_grader_report_survives_republication_and_is_served_by_attempt(rl_progress_client):
    client, request = rl_progress_client
    api = f"/a/{APPLET_ID}/api"
    record = progress_record()
    report = grader_report()
    assert client.post(f"{api}/runs", json=record | {"grader_report": report}).status_code == 200
    assert client.post(f"{api}/runs", json=record | {"attempt_id": "native-second"}).status_code == 200
    assert client.post(f"{api}/runs", json=record).status_code == 200
    first, second = client.get(f"{api}/runs").json()["runs"]
    assert first["has_grader_report"] is True and "grader_report" not in first
    assert second["has_grader_report"] is False
    query = {"run_id": record["run_id"], "attempt_id": record["attempt_id"]}
    assert client.get(f"{api}/graders", params=query).json() == {"label": record["label"], "report": report}
    assert client.get(f"{api}/graders", params=query | {"attempt_id": "missing"}).status_code == 404

    # PostgreSQL accepts numeric report values beyond Python's finite float range.
    # Listing runs must leave these reports in storage instead of decoding them.
    request(
        "http://localhost",
        "POST",
        f"/a/{APPLET_ID}/query",
        json_body={
            "sql": (
                "UPDATE rl_runs SET record = jsonb_set(record, '{grader_report}', '{\"value\": 1e400}'::jsonb) "
                "WHERE run_id = :run_id AND attempt_id = :attempt_id"
            ),
            "parameters": query,
        },
    )
    listing = client.get(f"{api}/runs").json()
    assert listing["skipped_records"] == []
    assert listing["runs"] == [first, second]


def test_progress_publication_updates_attempts_and_serves_valid_records(rl_progress_client):
    client, request = rl_progress_client
    query_path = f"/a/{APPLET_ID}/query"
    api_path = f"/a/{APPLET_ID}/api/runs"
    insert_sql = "INSERT INTO rl_runs (run_id, attempt_id, record) VALUES (:run_id, :attempt_id, CAST(:record AS jsonb))"

    def publish(record):
        response = client.post(api_path, json=record)
        assert response.status_code == 200, response.text
        return response.json()

    record = progress_record()
    sparse = {key: value for key, value in record.items() if value is not None}
    sparse.pop("failed_facts")
    running = record | {"status": "running", "completed_at": None, "elapsed_seconds": None, "gate_result": None}
    assert publish(running)["status"] == "running"
    assert publish(sparse) == record
    assert publish(running) == record
    main_publication = copy.deepcopy(
        {
            key: value
            for key, value in record.items()
            if key
            not in {
                "native_run_id",
                "preset_version",
                "is_control",
                "user",
                "branch",
                "dirty",
                "pr_number",
                "coordinator_iris_job_id",
                "elapsed_excluding_eval_seconds",
                "base_commit",
                "base_preset_version",
                "commit",
                "evaluation_data_identity",
                "launch_config",
                "settings",
            }
        }
    )
    for comparison in main_publication["gate_result"]["comparisons"]:
        comparison.pop("evaluation_score", None)
    assert publish(main_publication | {"evaldash_run_ids": None}) == main_publication
    allocation = {"num_nodes": 5, "gpus_per_node": 8, "gpu_variant": "H100"}
    failed = record | {
        "attempt_id": "native-second",
        "started_at": "2026-11-03T00:00:00+00:00",
        "completed_at": "2026-11-03T01:00:00+00:00",
        "status": "failed",
        "optimizer_steps": 0,
        "failed_facts": ["native_attempt"],
        "launch_config": {"iris": {"allocation": allocation}},
        "timing_scope": "checkpoint_lineage_native_jobs",
        "elapsed_seconds": 7200,
        "elapsed_excluding_eval_seconds": 1800,
    }
    assert publish(failed) == failed
    delayed = failed | {"status": "running", "completed_at": None, "elapsed_seconds": None, "failed_facts": []}
    assert publish(delayed) == failed
    changed = copy.deepcopy(record)
    changed.update(
        issue=456,
        label="corrected label",
        model="snowball",
        launch_config={
            "skyrl": {"trainer": {"max_steps": 25}},
            "iris": {"allocation": allocation},
        },
        elapsed_excluding_eval_seconds=1800,
        branch="main",
        dirty=False,
        is_control=True,
        preset_version="current",
        commit="abcdef1234",
        base_commit="abcdef1234567890abcdef1234567890abcdef12",
    )
    changed["gate_result"]["comparisons"][0]["run"] = 0.9
    assert publish(changed) == changed
    config_query = {"run_id": changed["run_id"], "attempt_id": changed["attempt_id"]}
    assert client.get(f"/a/{APPLET_ID}/api/configuration", params=config_query).json() == changed["launch_config"]
    legacy_link = changed | {"evaldash_run_ids": ["existing-evaluation"]}
    assert publish(legacy_link) == changed
    assert publish(changed | {"is_control": None})["is_control"] is True
    for omit_issue in (False, True):
        missing_issue = copy.deepcopy(changed)
        for field in ("issue", "gate", "gate_result", "model", "launch_config"):
            if omit_issue:
                missing_issue.pop(field)
            else:
                missing_issue[field] = None
        assert publish(missing_issue) == changed
    unknown = record | {
        "run_id": "test/unknown",
        "attempt_id": "unknown",
        "elapsed_seconds": None,
        "run_date": None,
        "started_at": None,
        "completed_at": None,
        "optimizer_steps": None,
        "evidence": ["Checkpoint lineage timing is unknown: a native time window is missing."],
    }
    legacy = {key: value for key, value in unknown.items() if key not in {"model", "issue", "evaluations"}}
    request(
        "http://localhost",
        "POST",
        query_path,
        json_body={
            "sql": insert_sql,
            "parameters": {
                "run_id": legacy["run_id"],
                "attempt_id": "unknown",
                "record": json.dumps(legacy | {"issue": "opted_out", "future_fact": "stored"}),
            },
        },
    )
    for run_id, invalid in (
        ("test/bad-status", record | {"run_id": "test/bad-status", "attempt_id": "bad", "status": "unknown"}),
        ("test/bad-start", record | {"run_id": "test/bad-start", "attempt_id": "bad", "started_at": "bad-date"}),
        ("test/wrong-sql-key", record | {"attempt_id": "bad"}),
        ("test/bad-shape", ["unexpected"]),
        ("test/bad-scalar", "unexpected"),
        ("test/bad-evaluations", record | {"run_id": "test/bad-evaluations", "attempt_id": "bad", "evaluations": {}}),
        (
            "test/bad-evaluation-items",
            record
            | {"run_id": "test/bad-evaluation-items", "attempt_id": "bad", "evaluations": [42, {"role": "slice"}]},
        ),
        (
            "test/bad-result",
            record | {"run_id": "test/bad-result", "attempt_id": "bad", "gate_result": {"comparisons": "invalid"}},
        ),
    ):
        request(
            "http://localhost",
            "POST",
            query_path,
            json_body={
                "sql": insert_sql,
                "parameters": {"run_id": run_id, "attempt_id": "bad", "record": json.dumps(invalid)},
            },
        )
    huge_extra = json.dumps(
        record | {"run_id": "test/huge-extra", "attempt_id": "bad", "engine": {"value": "large-number"}}
    ).replace('"large-number"', "1" + "0" * 400 + ".5")
    request(
        "http://localhost",
        "POST",
        query_path,
        json_body={
            "sql": insert_sql,
            "parameters": {"run_id": "test/huge-extra", "attempt_id": "bad", "record": huge_extra},
        },
    )
    huge_gate = copy.deepcopy(record)
    huge_gate.update(run_id="test/huge-gate", attempt_id="bad")
    huge_gate["gate_result"]["invariants"][0]["value"] = "large-number"
    request(
        "http://localhost",
        "POST",
        query_path,
        json_body={
            "sql": insert_sql,
            "parameters": {
                "run_id": "test/huge-gate",
                "attempt_id": "bad",
                "record": json.dumps(huge_gate).replace('"large-number"', "1" + "0" * 400 + ".5"),
            },
        },
    )
    payload = client.get(f"/a/{APPLET_ID}/api/runs").json()
    rows = {row["attempt_id"]: row for row in payload["runs"]}
    assert rows["native-first"] == _projection(changed, main_control=True)
    assert rows["native-second"] == _projection(failed)
    assert rows["unknown"] == _projection(legacy | {"issue": None, "future_fact": "stored"})
    assert len(rows) == 3
    rich = changed | {
        "commit": "a" * 40,
        "settings": ["trainer.max_steps=25"],
        "is_control": True,
        "diagnostics": {"inference_activity": {"idle_seconds": 30, "ready_seconds": 120}, "truncation": {"25": 0.1}},
        "evaluations": [
            {
                "metric": "eval_lite@25/family_mean",
                "role": "slice",
                "run": 0.7,
                "n_run": 1,
                "n_control": 0,
                "evaluation_score": {
                    "profile": "eval_lite",
                    "step": 25,
                    "statistic": "family_mean",
                    "final": True,
                    "comparability": "example-comparison",
                },
            }
        ],
    }
    rich["evaluations"].append(
        rich["evaluations"][0]
        | {
            "metric": "eval_lite@25/difficulty/hard/mean",
            "evaluation_score": rich["evaluations"][0]["evaluation_score"] | {"statistic": "difficulty/hard/mean"},
        }
    )
    normalized = publish(rich)
    assert normalized["result_step"] == 25
    assert normalized["evals"][0] == {
        "suite": "eval_lite",
        "benchmark": None,
        "metric": "family_mean",
        "step": 25,
        "value": 0.7,
        "n_scored": None,
        "n_expected": None,
        "truncated": 0.1,
        "comparability": "example-comparison",
        "record": None,
    }
    params = {"tracker": "true"}
    initial = client.get(api_path, params=params)
    initial_rows = {row["attempt_id"]: row for row in initial.json()["runs"]}
    assert initial_rows[rich["attempt_id"]]["compute"] == {
        "accelerator": "H100",
        "devices": 40,
        "reserved_gpu_hours": 40,
        "training_gpu_hours": 20,
    }
    assert initial_rows["unknown"]["compute"] is None
    assert initial_rows["native-second"]["compute"] == {
        "accelerator": "H100",
        "devices": 40,
        "reserved_gpu_hours": 40,
        "training_gpu_hours": None,
    }
    landing = client.get(api_path.replace("/runs", "/landing"), headers={"If-None-Match": initial.headers["etag"]})
    assert landing.status_code == 200 and landing.headers["etag"] != initial.headers["etag"]
    assert landing.json()["choices"] == initial.json()["choices"] == [["snowball", "learning-medium"]]
    assert landing.json()["runs"] == [initial_rows[rich["attempt_id"]]]
    comparison = client.get(
        api_path.replace("/runs", "/compare"),
        params={
            "left_run": rich["run_id"],
            "left_attempt": rich["attempt_id"],
            "right_run": failed["run_id"],
            "right_attempt": failed["attempt_id"],
        },
    )
    assert comparison.status_code == 200, comparison.text
    assert set(comparison.json()) == {"configuration_changes"}
    etag = initial.headers["etag"]
    hit = client.get(api_path, params=params, headers={"If-None-Match": f'"older", {etag}'})
    assert hit.status_code == 304 and hit.headers["etag"] == etag and hit.content == b""
    measured_compute = {
        "accelerator": "H100",
        "devices": 40,
        "reserved_gpu_hours": 40,
        "training_gpu_hours": 10,
        "step_gpu_hours": {"25": 10},
    }
    invalid_compute = measured_compute | {"step_gpu_hours": {"1": 10, "2": 9}}
    assert client.post(api_path, json=rich | {"compute": invalid_compute}).status_code == 422
    assert (
        publish(rich | {"label": "Tracker update", "compute": measured_compute, "diagnostics": {}})["label"]
        == "Tracker update"
    )
    updated = client.get(api_path, params=params, headers={"If-None-Match": etag})
    assert updated.status_code == 200 and updated.headers["etag"] != etag
    tracker = updated.json()
    assert {row["run_id"] for row in tracker["skipped_records"]} == {row["run_id"] for row in payload["skipped_records"]}
    projected = next(row for row in tracker["runs"] if row["attempt_id"] == rich["attempt_id"])
    assert projected["points"] == {
        "eval_lite/family_mean": [0.7, "example-comparison"],
        "inference_idle_share": [0.25, "vllm-ready-seconds"],
        "trainer_seconds": [72.0, '["current", "native_job_start_to_finish", 25]'],
    }
    assert projected["diagnostics"]["inference_activity"] == rich["diagnostics"]["inference_activity"]
    assert projected["label"] == "Tracker update"
    assert projected["compute"] == {key: value for key, value in measured_compute.items() if key != "step_gpu_hours"}
    assert projected["settings"] == rich["settings"] and projected["has_launch_config"]

    trend_url = api_path.replace("/runs", "/trend")
    trend = client.get(trend_url, params={"model": rich["model"], "preset": rich["series"]}).json()
    assert any(row[1] == rich["attempt_id"] for row in trend["trend"])
    assert trend["resources"]["weeks"]
    assert "failed_reserved_share" in trend["resources"]["summary"]
    assert client.get(trend_url, params={"model": "missing", "preset": "unknown"}).json() == {"trend": []}

    plain = client.get(api_path, params=params, headers={"Accept-Encoding": "identity"})
    zipped = client.get(api_path, params=params, headers={"Accept-Encoding": "gzip"})
    assert "content-encoding" not in plain.headers
    assert zipped.headers["content-encoding"] == "gzip" and zipped.content == plain.content
    assert zipped.headers["etag"] == plain.headers["etag"]

    def projected_count():
        result = request(
            "http://localhost",
            "POST",
            query_path,
            json_body={
                "sql": (
                    "SELECT count(*) AS projected FROM rl_runs "
                    "WHERE tracker_imported_at = imported_at AND tracker IS NOT NULL"
                )
            },
        )
        return result["rows"][0]["projected"]

    assert projected_count() == 2
    request(
        "http://localhost",
        "POST",
        query_path,
        json_body={"sql": "ALTER TABLE rl_runs DROP COLUMN tracker, DROP COLUMN tracker_imported_at"},
    )
    source = Path(__file__).parents[1] / "apps/rl_progress"
    release = client.post(f"/api/marina/applets/{APPLET_ID}", params={"base_version": 1}, content=package_applet(source))
    assert release.status_code == 201, release.text
    assert projected_count() == len(tracker["runs"]) + len(tracker["skipped_records"])
    migrated = client.get(api_path, params=params, headers={"If-None-Match": updated.headers["etag"]})
    assert migrated.status_code == 200 and migrated.headers["etag"] != updated.headers["etag"]
    assert migrated.json() == tracker
    attempt_path = f"/a/{APPLET_ID}/api/attempt"
    detail = client.get(attempt_path, params=config_query).json()
    assert detail["settings"] == rich["settings"]
    assert "evals" not in detail
    evals_path = f"/a/{APPLET_ID}/api/evals"
    stored_evals = [point | {"truncated": None} for point in normalized["evals"]]
    assert client.get(evals_path, params=config_query).json()["attempts"][0]["evals"] == stored_evals
    assert detail["compute"] == measured_compute
    assert client.get(attempt_path, params=config_query | {"attempt_id": "unknown"}).status_code == 404
    assert (
        client.get(attempt_path, params={"run_id": "test/bad-evaluation-items", "attempt_id": "bad"}).status_code == 422
    )
    for evaldash_ids in (None, ["existing-evaluation"]):
        previous_format = main_publication | {
            "preset_version": "same-version",
            "is_control": False,
            "evaldash_run_ids": evaldash_ids,
        }
        response = publish(previous_format)
        assert response["attempt_id"] == changed["attempt_id"]
        assert response["issue"] == changed["issue"] and response["status"] == rich["status"]
        assert "evals" not in response
        served = next(row for row in client.get(api_path).json()["runs"] if row["attempt_id"] == changed["attempt_id"])
        assert served["issue"] == changed["issue"]
        assert (served["commit"], served["settings"], served["is_control"]) == (rich["commit"], rich["settings"], True)
        assert client.get(evals_path, params=config_query).json()["attempts"][0]["evals"] == stored_evals
    unclassified = main_publication | {"attempt_id": "unclassified", "is_control": None}
    assert publish(unclassified | {"evaldash_run_ids": None})["is_control"] is None
    for index, parent in enumerate((None, {"attempt_id": "chain-0", "step": 10}, {"attempt_id": "chain-1", "step": 17})):
        publish(
            rich
            | {
                "run_id": f"test/chain-{index % 2}",
                "attempt_id": f"chain-{index}",
                "resumed_from": parent,
                "evals": [
                    normalized["evals"][0] | {"step": step, "value": None if step == 20 else 0.7} for step in (5, 10, 20)
                ],
            }
        )
    native_head = rich | {
        "run_id": "test/chain-0",
        "attempt_id": "chain-2",
        "resumed_from": {"attempt_id": "chain-1", "step": 17},
    }
    signals = [{"step": 23, "reward": -0.25}, {"step": 26, "update_seconds": 45}]
    assert publish(native_head | {"training_steps": signals})["training_steps"] == signals
    assert publish(native_head | {"label": "Updated lineage"})["training_steps"] == signals
    lineage = client.get(evals_path, params={"run_id": "test/chain-0", "attempt_id": "chain-2"}).json()["attempts"]
    assert [(row["attempt_id"], row["through_step"]) for row in lineage] == [
        ("chain-2", None),
        ("chain-1", 17),
        ("chain-0", 10),
    ]
    assert [point["step"] for point in lineage[-1]["evals"] if point["step"] <= lineage[-1]["through_step"]] == [5, 10]
    head = {"run_id": "test/chain-0", "attempt_id": "chain-2"}
    assert lineage[0]["label"] == "Updated lineage"
    assert lineage[0]["training_steps"] == signals and "training_steps" not in lineage[1]
    assert client.get(evals_path, params=head | {"pooled": "true"}).json()["attempts"][0]["training_steps"] == signals
    assert "training_steps" not in client.get(evals_path, params=head | {"training": "false"}).json()["attempts"][0]
    (drawer,) = client.get(evals_path, params=head | {"ancestors": "false"}).json()["attempts"]
    assert "training_steps" not in drawer
    assert publish(native_head | {"training_steps": []})["training_steps"] == []
    assert "training_steps" not in client.get(evals_path, params=head).json()["attempts"][0]
    publish(rich | {"run_id": "test/other-run", "attempt_id": "chain-1"})
    assert len(client.get(evals_path, params=head).json()["attempts"]) == 1
    assert all("evals" not in row for row in client.get(api_path, params=params).json()["runs"])
    listed = {row["attempt_id"]: row for row in client.get(api_path).json()["runs"]}
    assert "training_steps" not in listed["chain-2"]
    skipped = {row["run_id"]: row["error"] for row in payload["skipped_records"]}
    assert "gate_result.comparisons" in skipped["test/bad-result"]
    assert "status: literal_error" in skipped["test/bad-status"]
    assert set(skipped) == {
        "test/bad-shape",
        "test/bad-scalar",
        "test/bad-evaluations",
        "test/bad-evaluation-items",
        "test/bad-result",
        "test/huge-extra",
        "test/huge-gate",
        "test/wrong-sql-key",
        "test/bad-status",
        "test/bad-start",
    }

    for run_id in ("test/bad-result", "test/huge-gate"):
        repaired = record | {"run_id": run_id, "attempt_id": "bad", "gate_result": None}
        assert publish(repaired | {"issue": None, "gate": None}) == repaired
        recovered = client.get(api_path).json()
        assert _projection(repaired) in recovered["runs"]
        assert run_id not in {row["run_id"] for row in recovered["skipped_records"]}

    before = client.get(api_path).json()
    for invalid in (
        changed | {"started_at": "2026-11-02T01:00:00+01:00"},
        changed | {"evaluation": None},
        changed | {"elapsed_seconds": float("nan")},
        changed | {"engine": {"value": float("inf")}},
        changed | {"label": "\x00"},
        changed | {"issue": "opted_out"},
        changed | {"gate_result": {"comparisons": "invalid"}},
    ):
        response = client.post(api_path, content=json.dumps(invalid), headers={"Content-Type": "application/json"})
        assert response.status_code == 422
        assert response.json()["detail"]
        assert client.get(api_path).json() == before
