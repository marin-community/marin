# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import math
import re
from copy import deepcopy
from datetime import UTC, datetime
from itertools import pairwise
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest
from finestore.rl.rl_progress import EvalPoint
from marina.journeys import Journey
from playwright.sync_api import Locator, Route, expect

from infra.marina.tests.rl_progress_fixtures import APPLET_ID, grader_report, progress_record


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
        "result_step": 25,
        "evals": (
            [
                EvalPoint(suite="eval_lite_100", metric="mean", step=step, value=score).model_dump(mode="json")
                for step, score in ((0, 0.25), (25, 0.5))
            ]
            + [
                EvalPoint(suite="eval_lite_100", benchmark=metric, metric="mean", step=25, value=score).model_dump(
                    mode="json"
                )
                for metric, score in (("family/small", 0.25), ("aai_category/coding", 0.375), ("difficulty/hard", 0.5))
            ]
        ),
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

    journey.page.emulate_media(color_scheme="dark")
    route = urlencode({"run": record["run_id"], "attempt": record["attempt_id"], "view": "runs"})
    journey.page.goto(f"{journey.origin}/a/{APPLET_ID}/#{route}", wait_until="domcontentloaded")
    dialog = journey.page.get_by_role("dialog")
    expect(dialog).to_be_visible()
    assert journey.page.evaluate("getComputedStyle(document.documentElement).colorScheme") == "light"
    chart = dialog.get_by_role("group", name="Evaluation scores across steps")
    expect(chart.locator("[data-eval-marks=complete]")).to_have_count(1)
    chart.focus()
    chart.press("ArrowRight")
    expect(dialog.get_by_role("tooltip")).to_contain_text("Step 0")
    expect(dialog.get_by_role("tooltip")).to_contain_text("25.0%")
    dialog.get_by_role("button", name="H100-h", exact=True).click()
    expect(dialog.get_by_role("button", name="H100-h", exact=True)).to_have_attribute("aria-pressed", "true")
    assert parse_qs(urlsplit(journey.page.url).fragment)["rx"] == ["h100"]
    expect(chart.get_by_text("H100-h 150", exact=True)).to_be_visible()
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
    hublot_href = "https://marina.oa.dev/hublot/?" + urlencode({"run": record["native_run_id"], "date": "2026-11-02"})
    for context in (row, dialog):
        hublot = context.get_by_role("link", name="Hublot", exact=True)
        expect(hublot).to_have_attribute("href", hublot_href)
        expect(hublot).to_have_attribute("target", "_blank")
    legacy = journey.page.locator("tr[data-run-id]").filter(
        has=journey.page.get_by_role("link", name="Details for Earlier native attempt")
    )
    expect(legacy).to_be_visible()
    expect(legacy.get_by_role("link", name="Hublot", exact=True)).to_have_count(0)
    expect(row.locator("span").get_by_text("ad-hoc-training", exact=True)).to_be_visible()
    expect(row.get_by_text("60\N{MULTIPLICATION SIGN}GB200", exact=True)).to_be_visible()
    for column, hours in (("Training H100-h", "245"), ("Reserved H100-h", "445")):
        header = journey.page.get_by_role("columnheader", name=column)
        index = header.evaluate("(header) => header.cellIndex")
        expect(row.get_by_role("cell").nth(index)).to_have_text(hours)
    for label, href in (
        ("Grafana", record["grafana_url"]),
        ("W&B", record["wandb_url"]),
        ("Commit", f"https://github.com/marin-community/marin/commit/{record['commit']}"),
        ("Issue #123", "https://github.com/marin-community/marin/issues/123"),
        ("Iris", "https://iris.oa.dev/#/job/%2Frunner%2Flearning-fixture"),
    ):
        expect(row.get_by_role("link", name=label, exact=True)).to_have_attribute("href", href)
    chart.scroll_into_view_if_needed()
    journey.shoot("stored-attempt-scores")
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
    expect(preset_filter.locator("option")).to_have_count(0)
    journey.page.get_by_role("button", name="Runs", exact=True).click()
    model_filter.select_option(label="All models")
    expect(journey.page.get_by_role("link", name="Details for Qwen fixture", exact=True)).to_be_visible()
    model_filter.select_option(label="Main control models")
    row.get_by_text("60\N{MULTIPLICATION SIGN}GB200", exact=True).click()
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
        "href", "https://marina.oa.dev/hublot/?" + urlencode({"run": record["iris_job_id"], "date": "2026-11-03"})
    )
    expect(row.get_by_text("No gate report", exact=True)).to_be_visible()
    expect(dialog.get_by_role("link", name="Experiment #")).to_have_count(0)
    journey.page.set_viewport_size({"width": 1000, "height": 900})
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
    changed["evals"][2]["value"] = 0.625
    assert publish(changed) == changed
    journey.click("Refresh")
    journey.page.get_by_role("link", name="Details for Updated learning fixture").click()
    journey.page.reload(wait_until="domcontentloaded")
    expect(dialog).to_be_visible()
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
    expect(journey.page.locator("#attempts").get_by_text("Control", exact=True)).to_be_visible()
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
    dialog.get_by_role("link", name="Open run page").click()
    page.get_by_role("button", name="family/small", exact=True).click()
    expect(page.locator("#logical-run").get_by_role("row").filter(has_text="family/small")).to_contain_text("62.5%")
    for benchmark, value in (("aai_category/coding", "37.5%"), ("difficulty/hard", "50.0%")):
        expect(page.locator("#logical-run").get_by_role("row").filter(has_text=benchmark)).to_contain_text(value)
    assert parse_qs(urlsplit(page.url).fragment)["view"] == ["run"]


def test_checkpoint_series_joins_attempts_and_keeps_incomplete_steps(journey: Journey) -> None:
    page = journey.page
    page.clock.set_fixed_time(datetime(2026, 11, 3, 1, tzinfo=UTC))
    api = f"{journey.origin}/a/{APPLET_ID}/api/runs"
    record = progress_record()
    for segment, (steps, parent) in enumerate(
        [
            ((0, 5, 7), None),
            ((5, 10), {"attempt_id": "mochi-0", "step": 5}),
            ((10, 15), {"attempt_id": "mochi-1", "step": 10}),
        ]
    ):
        attempt_id = f"mochi-{segment}"
        response = page.request.post(
            api,
            data=record
            | {
                "run_id": attempt_id,
                "native_run_id": f"logical/{attempt_id}",
                "attempt_id": attempt_id,
                "label": f"Mochi segment {segment}",
                "model": "mochi",
                "series": "big-mochi",
                "resumed_from": parent,
                "result_step": steps[-1],
                "optimizer_steps": steps[-1],
                "status": "running" if segment == 2 else "succeeded",
                "hublot_url": f"https://iris.oa.dev/proxy/runner.mochi-{segment}.hublot/",
                "elapsed_seconds": None if segment == 2 else 3600,
                "started_at": "2026-11-03T00:00:00Z",
                "completed_at": None if segment == 2 else "2026-11-03T01:00:00Z",
                "compute": {"accelerator": "H100", "devices": 40, "reserved_gpu_hours": None if segment == 2 else 40},
                "training_steps": [
                    [{"step": 5, "reward": 0.37, "update_seconds": 60}, {"step": 7, "reward": 9, "update_seconds": 900}],
                    None,
                    [
                        {"step": 10, "reward": 9, "update_seconds": 900},
                        {"step": 11, "reward": 0.44},
                        {"step": 14, "update_seconds": 26},
                        {"step": 15, "update_seconds": 32},
                    ],
                ][segment],
                "evals": (
                    [
                        EvalPoint(
                            suite="2026.12.14",
                            suite_name="Mini-lite",
                            metric="benchmark_mean",
                            step=step,
                            value=0.3 + step / 100,
                            n_scored=1 if step == 10 else 2,
                            n_expected=2,
                            comparability="judge-b" if step == 15 else "judge-a",
                        ).model_dump(mode="json")
                        for step in steps
                    ]
                    + [
                        EvalPoint(
                            suite="2026.12.14",
                            metric="accuracy",
                            benchmark="gpqa-diamond",
                            step=step,
                            value=0.4 if segment == 0 else 0.5,
                            n_scored=3 if step == 10 else 4,
                            n_expected=4,
                            record=f"gpqa-{segment}" if step == steps[-1] else f"gpqa-{segment}-initial",
                        ).model_dump(mode="json")
                        for step in ((5,), (10,), (10, 15))[segment]
                    ]
                ),
            },
        )
        assert response.ok, response.text()
        head_record = response.json()
    page.goto(f"{journey.origin}/a/{APPLET_ID}/", wait_until="domcontentloaded")
    expect(page.get_by_role("combobox", name="Preset", exact=True)).to_have_value("mochi/big-mochi")
    expect(page.get_by_role("heading", name=re.compile(r"by training step · 1 of 1 runs"))).to_be_visible()
    expect(page.get_by_role("button", name=re.compile(r"Mochi segment 2.*3 segments.*Running"))).to_be_visible()
    full_url = re.compile(r"/api/evals\?.*ancestors=true&pooled=false$")
    pending: list[Route] = []
    page.route(full_url, lambda route: pending.append(route))
    with page.expect_request(full_url):
        page.locator("#progress-charts svg").press("Enter")
    logical = page.locator("#logical-run")
    chart = logical.get_by_role("group", name="Evaluation scores across steps")
    expect(chart).to_be_visible()
    expect(logical.get_by_role("link", name="Live Hublot", exact=True)).to_have_attribute(
        "href", "https://iris.oa.dev/proxy/runner.mochi-2.hublot/"
    )
    expect(logical.get_by_text("Loading benchmarks…")).to_be_visible()
    for name, value in (("Mean raw reward", "0.37"), ("Seconds per update", "60")):
        hit = chart.get_by_role("group", name=name).locator(".plot-target")
        bounds = hit.bounding_box()
        assert bounds is not None
        hit.hover(position={"x": bounds["width"] * 7 / 15, "y": bounds["height"] / 2})
        expect(page.get_by_role("tooltip")).to_contain_text(f"Step 5 · {name} {value}")
    recorded = logical.get_by_role("region", name="Recorded runs")
    for name, cells in (
        ("Mochi segment 2", ["10\N{EN DASH}15", "Running", "29", "40 elapsed so far"]),
        ("Mochi segment 1", ["5\N{EN DASH}10", "Succeeded", "—", "40"]),
        ("Mochi segment 0", ["0\N{EN DASH}5", "Succeeded", "60", "40"]),
    ):
        row = recorded.get_by_role("row").filter(has_text=name)
        expect(row.get_by_role("cell")).to_have_text([name, *cells], use_inner_text=True)
    for point in head_record["evals"]:
        if point["step"] == 15 and point["benchmark"] is None:
            point["value"] = 0.58
    refreshed = page.request.post(api, data=head_record)
    assert refreshed.ok, refreshed.text()
    pending.pop().continue_()
    page.unroute(full_url)
    expect(chart.locator(".attempt-strip")).to_have_count(3)
    expect(chart.locator("[data-eval-line]")).to_have_count(2)
    expect(chart.locator("[data-eval-marks=eval-hollow]")).to_have_count(1)
    assert chart.locator("[data-eval-marks=complete]").get_attribute("d").count("M") == 4
    expect(chart.locator(".resume-mark")).to_have_count(2)
    expect(logical.get_by_role("link", name="Evaluations for selected step")).to_have_attribute(
        "href", "https://marina.oa.dev/evaldash/runs?view=runs&rl_run=logical%2Fmochi-2&rl_attempt=mochi-2&rl_step=15"
    )
    expect(logical.get_by_role("link", name="50.0%", exact=True)).to_have_attribute(
        "href", "https://marina.oa.dev/evaldash/runs/gpqa-2"
    )
    expect(logical.locator(".evaluation-table").get_by_text("+10.0 pp")).to_be_visible()
    expect(logical.locator(".tile").filter(has_text="Latest mini-lite")).to_contain_text("58.0%")
    chart.press("ArrowLeft")
    expect(logical.locator(".coverage-low")).to_have_text("3/4")
    expect(page.get_by_role("tooltip")).to_contain_text("Suite version 2026.12.14")
    recorded.get_by_role("button", name="Compare", exact=True).click()
    recorded.get_by_role("button", name="Compare Mochi segment 2").click()
    recorded.get_by_role("button", name="Compare Mochi segment 0").click()
    expect(page.get_by_role("dialog", name="Compare attempts")).to_be_visible()
    page.keyboard.press("Escape")

    duplicate = page.request.post(api, data=record | {"run_id": "duplicate-parent", "attempt_id": "mochi-1"})
    assert duplicate.ok, duplicate.text()
    page.goto(f"{journey.origin}/a/{APPLET_ID}/#run=duplicate-parent&attempt=mochi-1", wait_until="domcontentloaded")
    expect(page.get_by_role("dialog").get_by_role("link", name="Open run page")).to_have_attribute(
        "href", "#view=run&run=duplicate-parent&attempt=mochi-1"
    )


def test_progress_shows_main_segments_and_optional_branch_attempts(journey: Journey) -> None:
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
            "result_step": 25 if final else None,
            "evals": [
                EvalPoint(
                    suite="eval_lite", step=25 if final else 0, metric="family_mean", value=raw, comparability=comparable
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
        "iris_job_id": "/runner/branch-at-first-preset/train",
        "is_control": False,
        "commit": "d" * 40,
        "base_preset_version": controls[0]["preset_version"],
        "settings": ["trainer.max_steps=25"],
        "launch_config": {"skyrl": {"trainer": {"max_steps": 25, "fixture_flag": True}}},
        "wandb_url": "https://wandb.ai/marin-community/marin-rl/runs/fixture",
        "grafana_url": "https://grafana.oa.dev/d/marin-rl-runs/rl-post-training?var-run=fixture",
        "gate_result": progress_record()["gate_result"],
        "diagnostics": {
            "rollout_archive": True,
            "storage_bytes": 2000000000,
            "inference_activity": {"ready_seconds": 80, "idle_seconds": 20},
        },
    }
    final = branch["evals"][0]
    final["truncated"] = 0.17
    branch["evals"].extend(
        (
            final | {"value": 0.35, "step": 0, "truncated": None},
            final | {"value": 0.65, "benchmark": "family/code", "metric": "mean"},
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
            "evals": [],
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
    speed_main = attempt("speed-main", 6, 0) | {"series": "speed-medium", "evals": []}
    failed = attempt("failed-attempt", 8, 0) | {
        "branch": "experiment",
        "is_control": False,
        "status": "failed",
        "evals": [],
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

    health_url = api.replace("/runs", "/control-health")
    description = (
        "Measures the final family score and gain per training hour. "
        "Use this learning run to compare objectives, samplers, and starting checkpoints."
    )
    summary = "Learning: final family score and gain per training hour"
    health = journey.page.request.post(
        health_url,
        data={
            "model": "snowball",
            "preset": "learning-medium",
            "version": controls[0]["preset_version"],
            "pending": 1,
            "nightly_at": "2026-11-08T01:00:00Z",
            "nightly_result": "submitted",
            "description": description,
            "summary": summary,
        },
    )
    assert health.ok, health.text()
    pending = journey.page.request.post(
        health_url,
        data={"model": "snowball", "preset": "learning-medium", "pending": 0},
    )
    assert pending.ok, pending.text()
    stored_health = journey.page.request.get(health_url)
    assert stored_health.ok, stored_health.text()
    stored = next(
        row for row in stored_health.json() if (row["model"], row["preset"]) == ("snowball", "learning-medium")
    )
    assert (stored["description"], stored["summary"]) == (description, summary)
    journey.page.goto(f"{journey.origin}/a/{APPLET_ID}/", wait_until="domcontentloaded")
    expect(journey.page.locator("#runs-panel")).to_be_hidden()
    expect(journey.page.locator("#run-filters")).to_be_hidden()
    journey.page.get_by_role("combobox", name="Preset", exact=True).select_option(label="snowball · learning-medium")
    chart = journey.page.locator("#progress-charts .progress-group:not([hidden])").get_by_role(
        "group", name=metric, exact=True
    )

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
    expect(chart.locator("path.history-marker")).to_have_count(2)
    for attempt_id in ("control-2", "control-3"):
        expect(chart.locator(f'path.history-marker[data-attempt="{attempt_id}"]')).to_have_count(1)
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
    speed = journey.page.get_by_role("group", name="Speed", exact=True)
    assert path_length(speed, "phase-waiting") > 0
    expect(timing.get_by_role("link")).to_have_count(2)
    expect(speed.locator(".phase-rollout")).to_have_count(0)
    toggle.check()
    expect(timing.get_by_role("link", name="speed-candidate · 90.5 s", exact=True)).to_be_visible()
    assert path_length(speed, "phase-rollout") > 0
    expect(timing.get_by_role("link")).to_have_count(3)
    control_branch.select_option("scored-proof")
    expect(chart.get_by_role("link", name="scored-control · 40.0%", exact=True)).to_be_visible()
    assert path_length(speed, "phase-waiting") > 0

    journey.page.get_by_role("combobox", name="Preset", exact=True).select_option(label="snowball · learning-medium")
    journey.page.get_by_text("Result against compute", exact=True).click()
    journey.page.get_by_role("button", name="Training", exact=True).click()
    scatter = journey.page.locator("#scatter-chart")
    expect(scatter.get_by_text("Training H100-equivalent hours", exact=True)).to_be_visible()
    expect(journey.page.locator("#scatter-missing")).to_contain_text("attempts without these measured hours")
    first = scatter.get_by_role("link", name="control-0 · 50.0%")
    second = scatter.get_by_role("link", name="control-1 · 40.0%")
    candidate = scatter.get_by_role("link", name="branch-at-first-preset · 55.0%")
    left, right, middle = [
        float(link.locator("circle").get_attribute("cx") or "nan") for link in (first, second, candidate)
    ]
    assert (middle - left) / (right - left) == pytest.approx(20 / 27)
    candidate.click()
    expect(dialog).to_be_visible()
    assert parse_qs(urlsplit(journey.page.url).fragment)["hours"] == ["training"]
    journey.page.keyboard.press("Escape")
    journey.page.get_by_text("Result against compute", exact=True).click()
    expect(chart.get_by_text("Recorded time (UTC)", exact=True)).to_be_visible()

    page = journey.page
    page.get_by_role("button", name="Presets", exact=True).click()
    idle = page.get_by_role("group", name="Inference idle share", exact=True)
    expect(idle.locator("circle")).to_be_visible()
    branch_point = chart.get_by_role("link", name="branch-at-first-preset · 55.0%").locator("circle")
    expect(idle.locator("circle")).to_have_attribute("cx", branch_point.get_attribute("cx") or "")
    marker = chart.locator('path[data-attempt="control-2"][role="button"]')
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
    page.get_by_role("button", name="Compare chart runs", exact=True).click()
    chart.get_by_role("link", name="control-0 · 50.0%").click()
    page.get_by_role("button", name="Runs", exact=True).click()
    page.get_by_role("button", name="Kept at completion", exact=True).click()
    candidate_row = page.locator(f'tr[data-run-id="{branch["run_id"]}"]')
    expect(candidate_row).to_contain_text("1.9 GiB")
    expect(page.locator("#attempts tr").first).to_have_attribute("data-run-id", branch["run_id"])
    hublot_parameters = {"run": branch["iris_job_id"], "date": branch["started_at"][:10]}
    expect(candidate_row.get_by_role("link", name="Rollouts")).to_have_attribute(
        "href", "https://marina.oa.dev/hublot/?" + urlencode(hublot_parameters | {"view": "rollouts"})
    )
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
    page.get_by_role("button", name="Overview", exact=True).click()
    page.locator("#weekly").scroll_into_view_if_needed()
    expect(page.get_by_role("region", name="Compute by week")).to_contain_text("failure rate")
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    health_row = page.locator("#control-health tr").filter(has_text="snowball · learning-medium")
    name = health_row.get_by_role("link", name="snowball · learning-medium")
    expect(health_row.locator(".preset-summary")).to_have_text(summary)
    name.focus()
    expect(page.get_by_role("tooltip")).to_have_text(description)
    expect(health_row.locator("td:not(:first-child)")).to_have_text(
        [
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
                && plot.viewBox.baseVal.width === plot.closest('.progress-group').clientWidth;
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


def test_step_axis_selects_and_names_independent_runs(journey: Journey) -> None:
    page = journey.page
    api = f"{journey.origin}/a/{APPLET_ID}/api/runs"
    for index in range(1, 5):
        name = f"training-{index}"
        row = progress_record() | {
            "run_id": name,
            "attempt_id": name,
            "label": name,
            "model": "snowball",
            "series": "speed-long",
            "started_at": f"2026-11-0{index}T00:00:00Z",
            "completed_at": f"2026-11-0{index}T01:00:00Z",
            "evals": [
                EvalPoint(
                    suite="eval_lite_100", metric="family_mean", step=step, value=index / 10 + step / 100
                ).model_dump(mode="json")
                for step in (1, 2)
            ],
        }
        assert page.request.post(api, data=row).ok
    page.goto(f"{journey.origin}/a/{APPLET_ID}/#axis=step&p=snowball%2Fspeed-long", wait_until="domcontentloaded")
    view = page.locator("#progress-charts")
    expect(view.get_by_role("heading", name="EvalLite 100 · family mean by training step · 3 of 4 runs")).to_be_visible()
    expect(view.get_by_text("EvalLite 100 · family mean", exact=True)).to_have_count(0)
    assert view.locator("[data-step-run]").evaluate_all(
        "groups => groups.map(group => group.getAttribute('aria-label'))"
    ) == [
        "training-4",
        "training-3",
        "training-2",
    ]
    chart_lines = view.locator("[data-step-run] [data-eval-line]")
    expect(chart_lines).to_have_count(3)
    assert chart_lines.evaluate_all("lines => new Set(lines.map(line => getComputedStyle(line).stroke)).size") == 3
    expect(
        view.get_by_role("button", name=re.compile("training-4.*2026-11-04.*Steps 1\u20132.*Succeeded"))
    ).to_be_visible()
    view.get_by_text("Runs · 3 of 4", exact=True).click()
    view.get_by_role("checkbox", name=re.compile("training-1")).check()
    expect(view.get_by_role("heading", name=re.compile("4 of 4 runs"))).to_be_visible()
    view.get_by_role("button", name=re.compile("training-3")).click()
    page.reload(wait_until="domcontentloaded")
    expect(view.get_by_role("heading", name=re.compile("3 of 4 runs"))).to_be_visible()
    assert view.locator("[data-step-run]").evaluate_all(
        "groups => groups.map(group => group.getAttribute('aria-label'))"
    ) == [
        "training-4",
        "training-2",
        "training-1",
    ]
    first_line = chart_lines.nth(1)
    first_line.scroll_into_view_if_needed()
    x, y = first_line.evaluate(
        "line => { const p = line.getPointAtLength(0).matrixTransform(line.getScreenCTM()); return [p.x, p.y] }"
    )
    page.mouse.move(x + 1, y)
    expect(page.get_by_role("tooltip")).to_contain_text("training-2 · Step 1")
    journey.shoot("step-axis-named-runs")
    page.mouse.click(x + 1, y)
    expect(page.locator("#logical-run").get_by_role("heading", name="training-2", exact=True)).to_be_visible()


def test_preset_panels_share_an_axis_and_runs_sort_by_equivalent_hours(journey: Journey) -> None:
    page = journey.page
    api = f"{journey.origin}/a/{APPLET_ID}/api"
    labels = ["axis-first", "axis-second", "axis-unmeasured"]
    hours = [
        {"accelerator": "GB200", "devices": 8, "reserved_gpu_hours": 40, "training_gpu_hours": 20},
        {"accelerator": "H100", "devices": 8, "reserved_gpu_hours": 90},
        None,
    ]
    for index, (label, compute) in enumerate(zip(labels, hours, strict=True)):
        started = ["2026-12-07T00:00:00Z", "2026-12-07T01:00:00Z", "2026-12-09T01:00:00Z"][index]
        finished = ["2026-12-07T01:00:00Z", "2026-12-07T02:00:00Z", "2026-12-09T02:00:00Z"][index]
        score = EvalPoint(
            suite="eval_lite", metric="family_mean", value=0.5 + index * 0.1, step=25, comparability="common"
        )
        record = progress_record() | {
            "run_id": label,
            "attempt_id": label,
            "label": label,
            "branch": "main",
            "dirty": False,
            "is_control": True,
            "model": "snowball",
            "series": "speed-medium",
            "commit": "a" * 40,
            "base_commit": "a" * 40,
            "artifact_uri": "s3://example/" + label,
            "compute": compute,
            "started_at": started,
            "completed_at": finished,
            "native_run_id": None,
            "optimizer_steps": 25,
            "elapsed_excluding_eval_seconds": 200 if index == 0 else None,
            "preset_version": "bbbbbbb1" if index == 0 else "bbbbbbb2",
            "gate_result": None,
            "result_step": 25,
            "evals": [score.model_dump(mode="json")],
        }
        response = page.request.post(api + "/runs", data=record)
        assert response.ok, response.text()
    failed = record | {
        "run_id": "axis-failed",
        "attempt_id": "axis-failed",
        "label": "axis-failed",
        "status": "failed",
        "is_control": False,
        "branch": "feature",
        "commit": "b" * 40,
        "model": "mochi",
        "series": "learning-medium",
        "compute": {"accelerator": "H100", "devices": 8, "reserved_gpu_hours": 10},
        "evals": [],
    }
    assert page.request.post(api + "/runs", data=failed).ok
    health = page.request.post(
        api + "/control-health",
        data={
            "model": "snowball",
            "preset": "speed-medium",
            "version": "bbbbbbb2",
            "pending": 0,
            "description": "Compares the family mean before and after a fixed number of updates.",
        },
    )
    assert health.ok, health.text()
    page.set_viewport_size({"width": 1440, "height": 390})
    compute_requests = []
    page.on(
        "request", lambda request: compute_requests.append(request) if request.url.endswith("/api/compute") else None
    )
    listing_url = re.compile(r"/api/runs\?tracker=true$")
    pending_listings: list[Route] = []
    page.route(listing_url, lambda route: pending_listings.append(route))
    with page.expect_request(listing_url):
        page.goto(f"{journey.origin}/a/{APPLET_ID}/", wait_until="domcontentloaded")
    expect(page.locator("#progress-charts svg")).to_be_visible()
    expect(page.locator("main")).to_have_attribute("aria-busy", "true")
    assert pending_listings
    pending_listings.pop().continue_()
    page.unroute(listing_url)
    expect(page.locator("main")).to_have_attribute("aria-busy", "false")
    assert not page.locator("#error").is_visible(), page.locator("#error").text_content()
    expect(page.locator("#progress-charts svg")).to_be_visible()
    assert not compute_requests
    page.get_by_role("link", name="snowball · speed-medium", exact=True).first.click()
    heading = page.locator("#preset-heading")
    expect(heading).to_contain_text("Compares the family mean before and after a fixed number of updates.")
    chart = page.locator("#progress-charts .progress-group:not([hidden]) svg")
    speed = chart.get_by_role("group", name="Speed", exact=True)
    compute = chart.get_by_role("group", name="Compute", exact=True)
    point = chart.get_by_role("link", name="axis-first · 50.0%").locator("circle")
    controls = heading.locator(".tile").filter(has=page.locator(".gate-count"))
    expect(controls.locator(".note")).to_contain_text("bbbbbbb2")
    expect(controls.locator("strong .gate-count")).to_have_text("2/5")
    expect(heading.get_by_text(re.compile("No update times recorded"))).to_be_visible()
    expect(heading.locator(".tile").filter(has_text="Median control reserved H100-h").locator("strong")).to_have_text(
        "90"
    )

    def check_shared_horizontal_position():
        x = float(point.get_attribute("cx") or "nan")
        for bar in (speed.locator(".training-bar"), compute.locator(".training-bar")):
            center = bar.evaluate("(bar) => { const box = bar.getBBox(); return box.x + box.width / 2; }")
            assert center == pytest.approx(x, abs=0.01)

    check_shared_horizontal_position()
    marker = chart.get_by_role("button", name=re.compile("Preset version changed")).first
    bottom, length, height = marker.evaluate(
        "(mark) => { const box = mark.getBBox(); " "return [box.y + box.height, mark.getTotalLength(), box.height]; }"
    )
    end = compute.locator(".history-grid").evaluate(
        "(frame) => { const box = frame.getBBox(); return box.y + box.height; }"
    )
    assert bottom == pytest.approx(end)
    assert length < height
    gaps = chart.locator(".plot-frame").evaluate_all(
        "(frames) => frames.slice(1).map((frame, i) => "
        "frame.getBoundingClientRect().top - frames[i].getBoundingClientRect().bottom)"
    )
    assert len(gaps) == 2 and min(gaps) >= 24
    chart.press("ArrowRight")
    assert chart.locator(".crosshair").evaluate("(line) => line.getTotalLength() < line.getBBox().height")
    page.get_by_role("button", name="Date", exact=True).click()
    expect(page.get_by_role("button", name="Date", exact=True)).to_have_attribute("aria-pressed", "true")
    assert parse_qs(urlsplit(page.url).fragment)["axis"] == ["date"]
    page.reload(wait_until="domcontentloaded")
    expect(page.get_by_role("button", name="Date", exact=True)).to_have_attribute("aria-pressed", "true")
    check_shared_horizontal_position()
    positions = [
        float(chart.get_by_role("link", name=re.compile(rf"^{label} ·")).locator("circle").get_attribute("cx") or "nan")
        for label in labels
    ]
    assert (positions[1] - positions[0]) / (positions[2] - positions[1]) == pytest.approx(1 / 48)
    page.set_viewport_size({"width": 1440, "height": 900})
    chart.get_by_role("link", name="axis-first · 50.0%").click()
    drawer = page.get_by_role("dialog", name="axis-first")
    expect(drawer.get_by_text("100", exact=True)).to_be_visible()
    assert not drawer.evaluate("(drawer) => drawer.matches(':modal')")
    chart.get_by_role("link", name="axis-second · 60.0%").click()
    expect(page.get_by_role("dialog", name="axis-second")).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.get_by_role("dialog")).to_have_count(0)
    page.get_by_role("button", name="Runs", exact=True).click()
    page.get_by_label("Model").select_option(label="All models")
    page.get_by_role("searchbox", name="Preset or name").fill("axis-")
    header = page.get_by_role("columnheader", name="Reserved H100-h")
    button = header.get_by_role("button")
    button.click()
    expect(header).to_have_attribute("aria-sort", "descending")
    rows = page.locator("#attempts tr")
    assert [row.get_attribute("data-run-id") for row in rows.all()] == [*labels[:2], "axis-failed", labels[2]]
    button.click()
    expect(header).to_have_attribute("aria-sort", "ascending")
    assert [row.get_attribute("data-run-id") for row in rows.all()] == ["axis-failed", labels[1], labels[0], labels[2]]
    page.get_by_role("button", name="Overview", exact=True).click()
    weekly = page.get_by_role("region", name="Compute by week")
    weekly.scroll_into_view_if_needed()
    expect(weekly.get_by_text("200 h · 25.0% failure rate", exact=True)).to_be_visible()
    widths = (
        weekly.locator("summary")
        .filter(has_text="2026-12-07")
        .locator(".stacked-bar > span")
        .evaluate_all("(bars) => bars.map(bar => Number.parseFloat(bar.style.width))")
    )
    assert widths[0] / widths[1] == pytest.approx(19, rel=0.01)
    assert compute_requests
