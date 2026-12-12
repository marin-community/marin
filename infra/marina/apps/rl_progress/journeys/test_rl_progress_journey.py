# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import math
import re
from copy import deepcopy
from datetime import UTC, datetime
from itertools import pairwise
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest
from finestore.rl.rl_progress import Comparison, EvaluationScore
from marina.journeys import Journey
from playwright.sync_api import Locator, expect

from infra.marina.tests.rl_progress_fixtures import APPLET_ID, grader_report, progress_record

MINI_RUNS_ROUTE = "**/a/04ce4ca4-6904-4de8-8a78-e7e86f8de615/api/runs?*"


def test_stored_attempts_keep_links_breakdowns_and_refresh(journey: Journey) -> None:
    api = f"{journey.origin}/a/{APPLET_ID}/api/runs"
    record = progress_record() | {
        "run_id": "journey/run",
        "native_run_id": "native/journey/run",
        "label": "Learning fixture",
        "series": "ad-hoc-training",
        "model": "snowball",
        "user": "fixture-user",
        "branch": "experiment",
        "pr_number": 1234,
        "commit": "d" * 40,
        "iris_job_id": "/runner/learning-fixture",
        "wandb_url": "https://wandb.ai/marin-community/marin-rl/runs/learning-fixture",
        "grader_report": grader_report(),
        "compute": {
            "accelerator": "GB200",
            "devices": 60,
            "reserved_gpu_hours": 178,
            "training_gpu_hours": 98,
            "step_gpu_hours": {"25": 60},
        },
        "grafana_url": "https://grafana.oa.dev/d/marin-rl-runs/rl-post-training?from=1&to=now&var-run=journey%2Frun",
        "evaluations": [
            Comparison(metric=metric, role="slice", run=value, tasks=2, n_run=1, n_control=0).model_dump(mode="json")
            for metric, value in (
                ("eval_lite_100@25/family/small/mean", 0.25),
                ("eval_lite_100@25/aai_category/coding/mean", 0.375),
                ("eval_lite_100@25/difficulty/hard/mean", 0.5),
            )
        ],
    }

    def publish(value):
        response = journey.page.request.post(api, data=value)
        assert response.ok, response.text()
        return response.json()

    assert publish(record) == record
    second = record | {
        "attempt_id": "native-second",
        "native_run_id": None,
        "status": "failed",
        "gate": None,
        "gate_result": None,
        "started_at": "2026-11-03T00:00:00Z",
        "completed_at": "2026-11-03T01:00:00Z",
        "failed_facts": ["eval_lite_100@25/task_coverage", "required_gate_report"],
    }
    second.pop("issue")
    publish(second)
    control = progress_record() | {
        "run_id": record["native_run_id"],
        "attempt_id": "legacy-native",
        "label": "Earlier native attempt",
        "series": "legacy-native-training",
        "model": "snowball",
        "branch": "main",
        "dirty": False,
        "is_control": True,
        "commit": "a" * 40,
        "base_commit": "a" * 40,
        "preset_version": "bbbbbbb1",
        "gate_result": None,
    }
    publish(control)
    publish(progress_record() | {"run_id": "journey/qwen", "label": "Qwen fixture", "model": "qwen"})

    def mini_eval(route):
        assert parse_qs(urlsplit(route.request.url).query) == {
            "rl_run": [record["native_run_id"]],
            "version": ["marin-2026-11-30-mini"],
            "status": ["succeeded"],
            "limit": ["500"],
        }
        route.fulfill(
            json=[
                {"eval_name": "math", "rl_step": 0, "score": 0.25},
                {
                    "eval_name": "math",
                    "rl_step": 25,
                    "score": 0.5,
                    "rl_attempt_id": record["attempt_id"],
                },
                {"eval_name": "code", "rl_step": 25, "score": 0.75, "rl_attempt_id": "older-attempt"},
                {"eval_name": "legacy", "rl_step": None, "score": 0.4},
            ]
        )

    journey.page.route(MINI_RUNS_ROUTE, mini_eval)
    journey.page.emulate_media(color_scheme="dark")
    route = urlencode({"run": record["run_id"], "attempt": record["attempt_id"], "view": "runs"})
    journey.page.goto(f"{journey.origin}/a/{APPLET_ID}/#{route}", wait_until="domcontentloaded")
    dialog = journey.page.get_by_role("dialog")
    expect(dialog).to_be_visible()
    assert journey.page.evaluate("getComputedStyle(document.documentElement).colorScheme") == "light"
    mini = dialog.get_by_role("combobox", name="Mini-eval series")
    points = dialog.locator("svg[aria-label^='Pooled mean'] circle")
    points.first.hover()
    expect(dialog.get_by_role("tooltip")).to_contain_text("25.0% · 1 evaluation")
    points.last.focus()
    expect(dialog.get_by_role("tooltip")).to_contain_text("Step 25 · 150 H100-h")
    expect(dialog.get_by_role("tooltip")).to_contain_text("50.0% · 1 evaluation")
    expect(dialog.locator("svg[aria-label^='Pooled mean'] tspan")).to_have_text("150 H100-h")
    mini.select_option("code")
    expect(dialog.locator("svg[aria-label='code by training step'] circle")).to_have_attribute(
        "data-tooltip", "Step 25\n75.0%"
    )
    expect(dialog.get_by_text("legacy · Unknown step · 0.4000", exact=True)).to_be_visible()
    expect(dialog.get_by_role("link", name="Grafana")).to_have_attribute("href", record["grafana_url"])
    expect(dialog.get_by_role("link", name=f"Experiment #{record['issue']}")).to_have_attribute(
        "href", f"https://github.com/marin-community/marin/issues/{record['issue']}"
    )
    expect(dialog.get_by_role("link", name="PR #1234")).to_have_attribute(
        "href", "https://github.com/marin-community/marin/pull/1234"
    )
    expect(dialog.get_by_role("link", name="Config")).to_have_count(0)
    native_route = urlencode({"run": record["native_run_id"], "attempt": record["attempt_id"]})
    journey.page.goto("about:blank")
    journey.page.goto(f"{journey.origin}/a/{APPLET_ID}/#{native_route}", wait_until="domcontentloaded")
    expect(dialog.get_by_text("Learning fixture", exact=True)).to_be_visible()
    row = journey.page.locator("tr[data-run-id]").filter(
        has=journey.page.get_by_role("link", name="Details for Learning fixture")
    )
    hublot_href = "/hublot/?" + urlencode({"run": record["native_run_id"], "date": "2026-11-02"})
    for context in (row, dialog):
        hublot = context.get_by_role("link", name="Hublot", exact=True)
        expect(hublot).to_have_attribute("href", hublot_href)
        expect(hublot).to_have_attribute("target", "_blank")
    legacy = journey.page.locator("tr[data-run-id]").filter(
        has=journey.page.get_by_role("link", name="Details for Earlier native attempt")
    )
    expect(legacy).to_be_visible()
    expect(legacy.get_by_role("link", name="Hublot", exact=True)).to_have_count(0)
    expect(row.get_by_role("cell", name="snowball", exact=True)).to_be_visible()
    expect(journey.page.get_by_role("columnheader", name="Compute")).to_be_visible()
    expect(row.get_by_role("cell", name=re.compile(r"98 GB200-h \(245 H100-h\) training"))).to_contain_text(
        "178 GB200-h (445 H100-h) reserved · 60\u00d7GB200"
    )
    for metric, value in (("family/small", "0.25"), ("aai_category/coding", "0.375"), ("difficulty/hard", "0.5")):
        evaluation = dialog.get_by_role("row").filter(has_text=f"eval_lite_100@25/{metric}/mean")
        expect(evaluation.get_by_role("cell", name=value, exact=True)).to_be_visible()
    for label, href in (
        ("Grafana", record["grafana_url"]),
        ("W&B", record["wandb_url"]),
        ("Commit", f"https://github.com/marin-community/marin/commit/{record['commit']}"),
        ("Issue #123", "https://github.com/marin-community/marin/issues/123"),
        ("Iris", "https://iris.oa.dev/#/job/%2Frunner%2Flearning-fixture"),
    ):
        expect(row.get_by_role("link", name=label, exact=True)).to_have_attribute("href", href)
    dialog.get_by_role("cell", name="eval_lite_100@25/difficulty/hard/mean", exact=True).scroll_into_view_if_needed()
    journey.shoot("stored-attempt-breakdowns")
    dialog.get_by_role("link", name="Grader stats").click()
    expect(journey.page.locator("[title='test/source']").first).to_be_visible()
    journey.page.goto(f"{journey.origin}/a/{APPLET_ID}/#{route}", wait_until="domcontentloaded")
    expect(dialog).to_be_visible()
    journey.page.keyboard.press("Escape")
    expect(dialog).not_to_be_visible()
    model_filter = journey.page.get_by_role("combobox", name="Model", exact=True)
    expect(model_filter).to_have_value("control-models")
    expect(journey.page.get_by_role("link", name="Details for Qwen fixture", exact=True)).to_have_count(0)
    journey.page.get_by_role("button", name="Presets", exact=True).click()
    preset_filter = journey.page.get_by_role("combobox", name="Preset", exact=True)
    expect(preset_filter.locator("option")).to_have_text(
        ["snowball · ad-hoc-training", "snowball · legacy-native-training"]
    )
    journey.page.get_by_role("button", name="Runs", exact=True).click()
    model_filter.select_option(label="All models")
    expect(journey.page.get_by_role("link", name="Details for Qwen fixture", exact=True)).to_be_visible()
    model_filter.select_option(label="Main control models")
    row.get_by_role("cell", name="snowball", exact=True).click()
    expect(dialog).to_be_visible()
    journey.page.keyboard.press("Escape")
    row.press("Enter")
    expect(dialog).to_be_visible()
    journey.page.keyboard.press("Escape")
    expect(row).to_be_focused()
    row.press("Enter")
    expect(dialog).to_be_visible()
    picker = journey.page.get_by_role("combobox", name="Attempt for Learning fixture")
    journey.page.keyboard.press("Escape")
    expect(dialog).not_to_be_visible()
    assert parse_qs(urlsplit(journey.page.url).fragment) == {"view": ["runs"]}
    picker.select_option("native-second")
    expect(dialog).to_contain_text("eval_lite_100@25/task_coverage")
    expect(row).to_contain_text("Failed")
    expect(row).to_contain_text("eval lite 100@25/task coverage")
    expect(dialog.get_by_role("link", name="Hublot", exact=True)).to_have_attribute(
        "href", "/hublot/?" + urlencode({"run": record["iris_job_id"], "date": "2026-11-03"})
    )
    expect(row.get_by_role("cell", name="No gate report", exact=True)).to_be_visible()
    expect(dialog.get_by_role("link", name="Experiment #")).to_have_count(0)
    journey.page.mouse.click(5, 5)
    expect(dialog).not_to_be_visible()
    picker.select_option("native-first")
    expect(dialog).to_be_visible()
    journey.page.keyboard.press("Escape")
    expect(dialog).not_to_be_visible()
    current_row = row.element_handle()
    refresh = journey.page.get_by_role("button", name="Refresh")
    with journey.page.expect_response("**/api/runs?tracker=true") as refresh_response:
        refresh.click()
    assert refresh_response.value.status == 304
    expect(refresh).to_be_enabled()
    assert current_row.get_property("isConnected").json_value()
    changed = deepcopy(record)
    changed["label"] = "Updated learning fixture"
    changed["evaluations"][0]["run"] = 0.625
    assert publish(changed) == changed
    journey.click("Refresh")
    journey.page.get_by_role("link", name="Details for Updated learning fixture").click()
    expect(
        dialog.get_by_role("row").filter(has_text="family/small/mean").get_by_role("cell", name="0.625")
    ).to_be_visible()
    journey.page.reload(wait_until="domcontentloaded")
    expect(dialog).to_be_visible()
    expect(
        dialog.get_by_role("row").filter(has_text="family/small/mean").get_by_role("cell", name="0.625")
    ).to_be_visible()
    expect(journey.page.locator("#attempts > tr")).to_have_count(2)
    response = journey.page.request.get(api)
    assert response.ok and len(response.json()["runs"]) == 4
    journey.page.keyboard.press("Escape")
    publish(control | {"run_id": "journey/mochi", "label": "Mochi fixture", "model": "mochi"})
    journey.click("Refresh")
    model_filter = journey.page.get_by_role("combobox", name="Model", exact=True)
    model_filter.select_option("mochi")
    expect(journey.page.get_by_role("link", name="Details for Mochi fixture")).to_be_visible()
    expect(journey.page.get_by_role("link", name="Details for Updated learning fixture")).to_have_count(0)
    model_filter.select_option("snowball")
    expect(journey.page.get_by_role("link", name="Details for Updated learning fixture")).to_be_visible()
    expect(journey.page.get_by_role("link", name="Details for Mochi fixture")).to_have_count(0)
    expect(journey.page.get_by_role("cell", name="Control", exact=True)).to_be_visible()
    page = journey.page
    page.clock.set_fixed_time(datetime(2026, 11, 30, 12, tzinfo=UTC))
    page.get_by_label("Kind").select_option("gated")
    expect(page.get_by_label("Attempt for Updated learning fixture").locator("option")).to_have_count(2)
    page.get_by_label("Status").select_option("succeeded")
    page.get_by_label("User").select_option("fixture-user")
    page.get_by_label("Preset or name").fill("updated learning")
    page.get_by_label("Issue number").fill("123")
    window = page.get_by_label("Started within")
    window.select_option("7")
    expect(page.locator("#attempts > tr")).to_have_count(0)
    window.select_option("30")
    expect(page.locator("#attempts > tr")).to_have_count(1)
    filtered = {
        "view": ["runs"],
        "model": ["snowball"],
        "kind": ["gated"],
        "status": ["succeeded"],
        "user": ["fixture-user"],
        "q": ["updated learning"],
        "issue": ["123"],
        "within": ["30"],
    }
    assert parse_qs(urlsplit(page.url).fragment) == filtered
    page.reload(wait_until="domcontentloaded")
    expect(page.get_by_label("Preset or name")).to_have_value("updated learning")
    expect(page.locator("#attempts > tr")).to_have_count(1)
    page.get_by_role("link", name="Details for Updated learning fixture").click()
    expect(
        dialog.get_by_role("row").filter(has_text="family/small/mean").get_by_role("cell", name="0.625")
    ).to_be_visible()
    page.keyboard.press("Escape")
    assert parse_qs(urlsplit(page.url).fragment) == filtered


def test_progress_shows_main_segments_and_optional_branch_attempts(journey: Journey) -> None:
    journey.page.route(MINI_RUNS_ROUTE, lambda route: route.fulfill(json=[]))
    api = f"{journey.origin}/a/{APPLET_ID}/api/runs"
    metric = "eval_lite/family_mean"

    def attempt(name, day, raw, *, comparable="tasks-a/grader-a", final=True):
        return progress_record() | {
            "run_id": name,
            "native_run_id": name,
            "attempt_id": name,
            "label": name,
            "model": "snowball",
            "branch": "main",
            "dirty": False,
            "is_control": True,
            "commit": f"{day:040x}",
            "base_commit": f"{day:040x}",
            "preset_version": f"bbbbbbb{day}",
            "artifact_uri": f"s3://example/runs/{name}",
            "started_at": f"2026-11-0{day}T00:00:00Z",
            "completed_at": f"2026-11-0{day}T01:00:00Z",
            "gate_result": None,
            "evaluations": [
                Comparison(
                    metric="eval_lite@25/family_mean",
                    role="slice",
                    run=raw,
                    n_run=1,
                    n_control=0,
                    evaluation_score=EvaluationScore(
                        profile="eval_lite",
                        step=25 if final else 0,
                        statistic="family_mean",
                        final=final,
                        comparability=comparable,
                    ),
                ).model_dump(mode="json")
            ],
        }

    controls = [
        attempt(f"control-{i}", i + 1, raw, comparable=identity) | {"evaluation_data_identity": f"panel@selection-v{i}"}
        for i, (raw, identity) in enumerate(
            ((0.5, "tasks-a/grader-a"), (0.4, "tasks-a/grader-a"), (0.7, "tasks-b/grader-a"), (0.75, "tasks-b/grader-b"))
        )
    ]
    controls[0]["run_id"] = controls[1]["run_id"] = "shared-index-run"
    controls[1]["artifact_uri"] = controls[0]["artifact_uri"]
    controls[1]["preset_version"] = controls[0]["preset_version"]
    controls[0]["commit"] = controls[0]["base_commit"][:10]
    for steps, row in zip((25, 25, 35, 45), controls, strict=True):
        row["launch_config"] = {"skyrl": {"trainer": {"max_steps": steps, "seed": 1, "fixture_flag": "true"}}}
    branch = attempt("branch-at-first-preset", 5, 0.55) | {
        "branch": "experiment",
        "is_control": False,
        "commit": "d" * 40,
        "base_preset_version": controls[0]["preset_version"],
        "settings": ["trainer.max_steps=25"],
        "launch_config": {"skyrl": {"trainer": {"max_steps": 25, "fixture_flag": True}}},
        "wandb_url": "https://wandb.ai/marin-community/marin-rl/runs/fixture",
        "grafana_url": "https://grafana.oa.dev/d/marin-rl-runs/rl-post-training?var-run=fixture",
        "gate_result": progress_record()["gate_result"],
        "diagnostics": {
            "truncation": {"25": 0.17},
            "rollout_archive": True,
            "storage_bytes": 2000000000,
            "inference_activity": {"ready_seconds": 80, "idle_seconds": 20},
        },
    }
    final = branch["evaluations"][0]
    branch["evaluations"].extend(
        (
            final | {"run": 0.35, "evaluation_score": final["evaluation_score"] | {"step": 0, "final": False}},
            final | {"run": 0.65, "evaluation_score": final["evaluation_score"] | {"statistic": "family/code/mean"}},
        )
    )
    controls[0]["launch_config"]["iris"] = {"allocation": {"gpu_variant": "H100", "gpus_per_node": 8, "num_nodes": 5}}
    controls[0].update(timing_scope="native_job_start_to_finish", elapsed_excluding_eval_seconds=900)
    for row, training in ((controls[1], 37), (branch, 30)):
        row["compute"] = {
            "accelerator": "H100",
            "devices": 40,
            "reserved_gpu_hours": 40,
            "training_gpu_hours": training,
        }
    superseded = attempt("superseded", 1, 0.15) | {
        "native_run_id": controls[0]["native_run_id"],
        "artifact_uri": controls[0]["artifact_uri"],
        "completed_at": "2026-11-01T00:30:00Z",
    }
    early_only = attempt("early-only", 6, 0.2, final=False)
    unpushed_main = attempt("unpushed-main", 7, 0.65) | {"base_commit": controls[0]["base_commit"]}
    main_without_control = attempt("main-without-control", 8, 0.68) | {"is_control": False}
    speed_controls = [
        attempt(f"speed-control-{i}", 5, 0)
        | {
            "series": "speed-medium",
            "branch": "control-proof",
            "evaluations": [],
            "optimizer_steps": 10,
            "elapsed_excluding_eval_seconds": elapsed,
            "timing_scope": "checkpoint_lineage_native_jobs",
            "completed_at": "2026-11-05T01:00:00Z",
            "diagnostics": {"step_seconds": {"waiting": 8 + i}},
        }
        for i, elapsed in enumerate((930, 960, None))
    ]
    speed_branch = speed_controls[0] | {
        "run_id": "speed-candidate",
        "attempt_id": "speed-candidate",
        "label": "speed-candidate",
        "artifact_uri": "s3://example/runs/speed-candidate",
        "branch": "experiment",
        "is_control": False,
        "elapsed_excluding_eval_seconds": 905,
        "completed_at": "2026-11-05T01:04:00Z",
        "diagnostics": {"step_seconds": {"rollout": 20, "training": 30, "waiting": 8, "weight sync": 12}},
    }
    other_control = attempt("scored-control", 4, 0.4) | {
        "series": "speed-medium",
        "branch": "scored-proof",
    }
    speed_main = attempt("speed-main", 6, 0) | {"series": "speed-medium", "evaluations": []}
    failed = attempt("failed-attempt", 8, 0) | {
        "branch": "experiment",
        "is_control": False,
        "status": "failed",
        "evaluations": [],
        "diagnostics": {"failure": "out of memory", "error_line": "CUDA out of memory", "storage_bytes": 1024},
    }
    failed_control = failed | {
        "run_id": "failed-control",
        "label": "failed-control",
        "attempt_id": "failed-control",
        "branch": "main",
        "is_control": True,
        "preset_version": controls[0]["preset_version"],
    }
    for record in (
        *controls,
        branch,
        superseded,
        early_only,
        unpushed_main,
        main_without_control,
        *speed_controls,
        speed_branch,
        other_control,
        speed_main,
        failed,
        failed_control,
    ):
        response = journey.page.request.post(api, data=record)
        assert response.ok, response.text()

    health = journey.page.request.post(
        api.replace("/runs", "/control-health"),
        data={
            "model": "snowball",
            "preset": "learning-medium",
            "version": controls[0]["preset_version"],
            "pending": 1,
            "nightly_at": "2026-11-08T01:00:00Z",
            "nightly_result": "submitted",
        },
    )
    assert health.ok, health.text()
    pending = journey.page.request.post(
        api.replace("/runs", "/control-health"),
        data={"model": "snowball", "preset": "learning-medium", "pending": 0},
    )
    assert pending.ok, pending.text()
    journey.page.goto(f"{journey.origin}/a/{APPLET_ID}/", wait_until="domcontentloaded")
    expect(journey.page.locator("#runs-panel")).to_be_hidden()
    expect(journey.page.locator("#run-filters")).to_be_hidden()
    journey.page.get_by_role("combobox", name="Preset", exact=True).select_option(label="snowball · learning-medium")
    chart = journey.page.get_by_role("group", name=metric, exact=True)

    def path_length(plot: Locator, series: str) -> float:
        return plot.locator(f"path.{series}").evaluate("(path) => path.getTotalLength()")

    points = [
        chart.get_by_role("link", name=re.compile(rf"^control-{index} · ")).locator("circle") for index in range(4)
    ]
    positions = [point.evaluate("(point) => [point.cx.baseVal.value, point.cy.baseVal.value]") for point in points]
    total_length = sum(math.dist(start, end) for start, end in pairwise(positions))
    geometry_tolerance = 0.01
    assert path_length(chart, "history-global") == pytest.approx(total_length, abs=geometry_tolerance)
    assert path_length(chart, "history-chain") == pytest.approx(math.dist(*positions[:2]), abs=geometry_tolerance)
    chain_endpoints = chart.locator("path.history-chain").evaluate(
        "(path) => [0, path.getTotalLength()].flatMap((length) => {"
        "const point = path.getPointAtLength(length); return [point.x, point.y]; })"
    )
    assert chain_endpoints == pytest.approx([*positions[0], *positions[1]], abs=geometry_tolerance)
    expect(chart.locator("line.history-marker")).to_have_count(2)
    for attempt_id in ("control-2", "control-3"):
        expect(chart.locator(f'line.history-marker[data-attempt="{attempt_id}"]')).to_have_count(1)
    toggle = journey.page.get_by_role("checkbox", name="Show branch runs")
    expect(toggle).to_be_checked()
    expect(chart.get_by_role("link")).to_have_count(5)
    toggle.uncheck()
    expect(chart.get_by_role("link")).to_have_count(4)
    for name in ("superseded", "early-only", "unpushed-main", "main-without-control"):
        expect(chart.get_by_role("link", name=re.compile(f"^{name}"))).to_have_count(0)
    journey.shoot("preset-main-controls")
    chart.get_by_role("link", name="control-0 · 50.0%").click()
    expect(journey.page.get_by_role("dialog")).to_contain_text("control-0")
    expect(journey.page.get_by_role("link", name="Source commit")).to_have_attribute(
        "href", f"https://github.com/marin-community/marin/commit/{controls[0]['commit']}"
    )
    journey.page.keyboard.press("Escape")

    toggle.check()
    expect(chart.get_by_role("link")).to_have_count(5)
    point = chart.get_by_role("link", name="branch-at-first-preset · 55.0%")
    point.hover()
    expect(journey.page.get_by_role("tooltip")).to_contain_text(
        f"{branch['branch']} · commit {branch['commit']} · preset {branch['preset_version']}"
    )
    assert path_length(chart, "history-global") == pytest.approx(total_length, abs=geometry_tolerance)
    journey.shoot("preset-branch-runs")
    chart.get_by_role("link", name="branch-at-first-preset · 55.0%").click()
    dialog = journey.page.get_by_role("dialog")
    expect(dialog).to_contain_text(branch["base_preset_version"])
    expect(dialog).to_contain_text(branch["commit"])
    expect(dialog.get_by_role("link", name="Source commit")).to_have_attribute(
        "href", f"https://github.com/marin-community/marin/commit/{branch['commit']}"
    )
    expect(dialog).to_contain_text("trainer.max_steps=25")
    expect(dialog.get_by_role("link", name="W&B")).to_have_attribute("href", branch["wandb_url"])
    expect(dialog.get_by_role("link", name="Grafana")).to_have_attribute("href", branch["grafana_url"])
    dialog.get_by_role("link", name="Config").click()
    expect(dialog.locator("pre")).to_contain_text('"max_steps": 25')
    journey.shoot("branch-run-detail")
    dialog.get_by_text("Composed launch configuration", exact=True).hover()
    journey.page.mouse.wheel(0, 1200)
    expect(dialog.get_by_role("link", name="Config")).not_to_be_in_viewport()
    journey.page.keyboard.press("Escape")
    chart.get_by_role("link", name="control-0 · 50.0%").click()
    expect(dialog.get_by_role("heading", name="control-0", exact=True)).to_be_in_viewport(ratio=1)
    expect(dialog.get_by_role("link", name="Source commit")).to_be_in_viewport(ratio=1)
    journey.page.keyboard.press("Escape")

    toggle.uncheck()
    journey.page.get_by_role("button", name="Presets", exact=True).click()
    journey.page.get_by_role("combobox", name="Preset", exact=True).select_option(label="snowball · speed-medium")
    control_branch = journey.page.get_by_role("combobox", name="Control branch")
    expect(control_branch).to_have_value("main")
    timing = journey.page.get_by_role("group", name="Trainer seconds per optimizer update", exact=True)
    expect(timing).to_have_count(0)
    control_branch.select_option("control-proof")
    first = timing.get_by_role("link", name="speed-control-0 · 93 s", exact=True)
    second = timing.get_by_role("link", name="speed-control-1 · 96 s", exact=True)
    expect(first).to_have_attribute("href", re.compile("^#run=speed-control-0&attempt=speed-control-0(?:&|$)"))
    expect(second).to_have_attribute("href", re.compile("^#run=speed-control-1&attempt=speed-control-1(?:&|$)"))
    assert first.locator("circle").get_attribute("cx") != second.locator("circle").get_attribute("cx")
    assert path_length(timing, "history-chain") > 0
    waiting = journey.page.get_by_role("group", name="Step time · waiting")
    assert path_length(waiting, "history-chain") > 0
    expect(timing.get_by_role("link")).to_have_count(2)
    toggle.check()
    expect(timing.get_by_role("link", name="speed-candidate · 90.5 s", exact=True)).to_be_visible()
    expect(timing.get_by_role("link")).to_have_count(3)
    control_branch.select_option("scored-proof")
    expect(chart.get_by_role("link", name="scored-control · 40.0%", exact=True)).to_be_visible()
    expect(timing.get_by_role("link", name="speed-candidate · 90.5 s", exact=True)).to_be_visible()

    axis = journey.page.get_by_role("combobox", name="X axis")
    expect(axis).to_have_value("time")
    axis.select_option("compute")
    assert parse_qs(urlsplit(journey.page.url).fragment)["axis"] == ["compute"]
    journey.page.reload(wait_until="domcontentloaded")
    expect(axis).to_have_value("compute")
    journey.page.get_by_role("combobox", name="Preset", exact=True).select_option(label="snowball · learning-medium")
    expect(chart.locator("text").filter(has_text="Training H100-hours")).to_be_visible()
    expect(journey.page.locator("#compute-caption")).to_contain_text(
        "1 GB200-hour = 2.5 H100-hours (peak BF16 ratio). Training time excludes evaluation"
    )
    expect(journey.page.get_by_text("2 attempts without recorded training H100-hours.", exact=True)).to_be_visible()
    first = chart.get_by_role("link", name="control-0 · 50.0%")
    second = chart.get_by_role("link", name="control-1 · 40.0%")
    candidate = chart.get_by_role("link", name="branch-at-first-preset · 55.0%")
    left, right, middle = [
        float(link.locator("circle").get_attribute("cx") or "nan") for link in (first, second, candidate)
    ]
    assert (middle - left) / (right - left) == pytest.approx(20 / 27)
    candidate.click()
    expect(dialog).to_be_visible()
    assert parse_qs(urlsplit(journey.page.url).fragment)["axis"] == ["compute"]
    journey.page.keyboard.press("Escape")
    axis.select_option("time")
    expect(chart.locator("text").filter(has_text="Attempts by recorded time (UTC)")).to_be_visible()

    page = journey.page
    page.get_by_role("button", name="Presets", exact=True).click()
    idle = page.get_by_role("group", name="Inference idle share", exact=True)
    expect(idle.get_by_role("link", name="branch-at-first-preset · 25.0%")).to_be_visible()
    marker = chart.locator('line[data-attempt="control-2"][role="button"]')
    marker.press("Enter")
    expect(page.locator("#version-detail")).to_contain_text("skyrl.trainer.max_steps")
    expect(page.locator("#version-detail tr").filter(has_text="max_steps").get_by_role("cell")).to_have_text(
        ["skyrl.trainer.max_steps", "25", "35"]
    )
    expect(page.get_by_label("Control mean ± 1 SD")).to_be_hidden()
    expect(chart.locator(".control-band")).to_have_count(0)
    page.get_by_role("checkbox", name="Starting score").check()
    expect(chart.locator(".start-line")).to_have_count(1)
    chart.get_by_role("link", name="branch-at-first-preset · 55.0%").focus()
    expect(page.get_by_role("tooltip")).to_contain_text(
        "20.0 points over step 0 · 17.0% truncated replies at evaluation"
    )
    page.get_by_role("combobox", name="Scores").select_option("code")
    expect(page.get_by_role("group", name="eval_lite/family/code/mean", exact=True)).to_be_visible()
    page.get_by_role("combobox", name="Scores").select_option("")
    page.get_by_role("button", name="Compare", exact=True).click()
    chart.get_by_role("link", name="control-0 · 50.0%").click()
    page.get_by_role("button", name="Runs", exact=True).click()
    page.get_by_role("combobox", name="Sort").select_option("storage")
    candidate_row = page.locator(f'tr[data-run-id="{branch["run_id"]}"]')
    expect(candidate_row).to_contain_text("1.9 GiB")
    expect(page.locator("#attempts tr").first).to_have_attribute("data-run-id", branch["run_id"])
    expect(candidate_row.get_by_role("link", name="Rollouts")).to_have_attribute("href", re.compile(r"view=rollouts$"))
    expect(page.locator(f'tr[data-run-id="{failed["run_id"]}"]')).to_contain_text("out of memory")
    assert page.request.post(api, data=branch | {"compute": branch["compute"] | {"training_gpu_hours": 31}}).ok
    candidate_row.get_by_role("button", name=f"Compare {branch['label']}").click()
    compare = page.get_by_role("dialog", name="Compare attempts")
    expect(compare.get_by_role("columnheader", name="A · control-0").first).to_be_visible()
    expect(compare.get_by_role("columnheader", name="B · branch-at-first-preset").first).to_be_visible()
    expect(compare.get_by_role("row").filter(has_text="Training H100-hours").get_by_role("cell")).to_have_text(
        ["Training H100-hours", "10", "31", "+21"]
    )
    expect(compare.get_by_role("row").filter(has_text="Reserved H100-hours").get_by_role("cell")).to_have_text(
        ["Reserved H100-hours", "40", "40", "0"]
    )
    expect(compare.get_by_role("row").filter(has_text="fixture_flag").get_by_role("cell")).to_have_text(
        ["skyrl.trainer.fixture_flag", '"true"', "true", ""]
    )
    expect(compare.get_by_role("link", name="Compare commits on GitHub")).to_be_visible()
    expect(compare.locator("tr").filter(has_text="skyrl.trainer.seed")).to_be_visible()
    expect(compare.locator("tr").filter(has_text="skyrl.trainer.max_steps")).to_have_count(0)
    page.keyboard.press("Escape")
    page.set_viewport_size({"width": 400, "height": 900})
    page.get_by_role("button", name="Compute", exact=True).click()
    expect(page.get_by_role("region", name="Compute and storage")).to_contain_text("Failure rate")
    expect(page.get_by_role("button", name="Compare", exact=True)).to_be_hidden()
    search = page.get_by_role("searchbox", name="Filter compute by model or preset")
    search.fill("snowball speed-medium")
    expect(page.get_by_text("Week total").first).to_be_visible()
    expect(page.get_by_role("cell", name="snowball · learning-medium", exact=True)).to_have_count(0)
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    page.get_by_role("button", name="Overview", exact=True).click()
    health_row = page.locator("#control-health tr").filter(has_text="snowball · learning-medium")
    expect(health_row.get_by_role("cell")).to_have_text(
        [
            "snowball · learning-medium",
            controls[0]["preset_version"],
            "2/5 · 1 failed",
            "submitted · 2026-11-08 UTC",
            "0",
            "0",
        ]
    )
    for day, score in ((6, 0.45), (7, 0.5), (9, 0.46)):
        record = attempt(f"band-control-{day}", day, score) | {"preset_version": controls[0]["preset_version"]}
        response = page.request.post(api, data=record)
        assert response.ok, response.text()
    page.reload(wait_until="domcontentloaded")
    narrow_width = chart.evaluate("(plot) => plot.viewBox.baseVal.width")
    trend_requests = []
    trend_url = "**/api/trend?*"
    page.route(trend_url, lambda route: trend_requests.append(route))
    with page.expect_request(trend_url):
        page.get_by_role("button", name="Presets", exact=True).click()
    page.set_viewport_size({"width": 1440, "height": 900})
    page.wait_for_function(
        """(narrowWidth) => {
            const plot = document.querySelector('#progress-charts .progress-group:not([hidden]) svg');
            return plot && plot.viewBox.baseVal.width !== narrowWidth
                && plot.viewBox.baseVal.width === plot.closest('figure').clientWidth;
        }""",
        arg=narrow_width,
        timeout=3000,
    )
    trend_requests.pop().continue_()
    page.unroute(trend_url)
    expect(chart.locator(".control-band").first).to_be_attached()
    expect(chart.locator(".control-band").first).to_be_hidden()
    page.get_by_role("checkbox", name="Control mean ± 1 SD").check()
    expect(chart.locator(".control-band").first).to_be_visible()
    theme = page.get_by_role("combobox", name="Theme")
    theme.select_option("dark")
    page.reload(wait_until="domcontentloaded")
    expect(theme).to_have_value("dark")
    assert page.evaluate("getComputedStyle(document.documentElement).colorScheme") == "dark"
    theme.select_option("auto")
    page.emulate_media(color_scheme="dark")
    assert page.evaluate("getComputedStyle(document.documentElement).colorScheme") == "dark"
    page.emulate_media(color_scheme="light")
    assert page.evaluate("getComputedStyle(document.documentElement).colorScheme") == "light"
