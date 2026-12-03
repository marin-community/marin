# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the reconciler campaign section of the difficulty report.

Covers the per-solver population/measured/pending/not_measured accounting with
top reasons, the window delta, the per-source coverage matrix with the
``--source`` drill-down, and the missing-artifact honesty rules — all on a small
on-disk ledger built with the maintained writers.
"""

import hashlib
import json
from datetime import UTC, datetime

from finestore.rl.difficulty import Solver

from experiments.post_training.task_curation import difficulty_report as drep
from experiments.post_training.task_curation.difficulty.importer import population_revision
from experiments.post_training.task_curation.difficulty.ledger import LEDGER_VERSION, append_rows
from experiments.post_training.task_curation.difficulty.state import GapReason, LedgerRow, Outcome

SOURCE_ID = "Src:fixture"
TASKS = (("a", "a" * 64), ("b", "b" * 64))
SAMPLE = {
    "source_id": SOURCE_ID,
    "release": {"repo": "fixture/repo", "revision": "r1", "url": "https://example.com"},
    "converter_version": "1",
    "converter_revision": "c1",
    "task_specs_sha256": "t" * 64,
    "tasks": [{"task_id": task, "task_sha256": sha} for task, sha in TASKS],
}
REGISTRY_REVISION = population_revision(SAMPLE)
RECORDED_AT = "2026-12-02T00:00:00+00:00"


def _row(attempt: str, solver: Solver, task: str, outcome: Outcome, recorded_at: str = RECORDED_AT, **kwargs):
    return LedgerRow(
        REGISTRY_REVISION,
        SOURCE_ID,
        task * 64,
        solver,
        attempt,
        outcome,
        kwargs.pop("reason", None),
        "run",
        0.0,
        recorded_at,
        task_id=task,
        reward=1.0 if outcome == Outcome.SCORED else None,
        **kwargs,
    )


def _queue_file(tmp_path) -> tuple[str, str]:
    payload = json.dumps([{"sample": SAMPLE}])
    path = tmp_path / "queue"
    path.write_text(payload)
    return str(path), hashlib.sha256(payload.encode()).hexdigest()


def _campaign_record(queue_uri: str, queue_sha256: str) -> dict:
    return {
        "campaign_id": "fixture-campaign",
        "identity": {
            "judge": {"version": "fixture-judge"},
            "solvers": {solver.value: {"model": f"model-{solver.value}"} for solver in Solver},
        },
        "cell_key": ["campaign_id", "source_id", "solver", "registry_revision"],
        "queues": [[queue_uri, queue_sha256]],
        "parent_seal": {"uri": "s3://fixture/parent-seal/manifest.json", "sha256": "p" * 64},
        "judge_qualification": {"uri": "s3://fixture/judge.json", "sha256": "j" * 64},
        "holds": [],
        "carry_forward": "none",
    }


def _build_ledger(tmp_path, rows) -> str:
    ledger = tmp_path / "ledger"
    (ledger / LEDGER_VERSION).mkdir(parents=True)
    queue_uri, queue_sha = _queue_file(tmp_path)
    (ledger / LEDGER_VERSION / "campaign.json").write_text(json.dumps(_campaign_record(queue_uri, queue_sha)))
    append_rows(str(ledger), list(rows))
    return str(ledger)


def _pool_row(solver: Solver, attempt: str, gpu_hours: float, receipt_path, recorded_at: str = RECORDED_AT):
    """An engine-pool COST row; TPU pools carry a tpu-accounting receipt as evidence."""
    return LedgerRow(
        REGISTRY_REVISION,
        f"engine-pool:{solver.value}",
        None,
        solver,
        attempt,
        Outcome.COST,
        None,
        "pool-registry",
        gpu_hours,
        recorded_at,
        evidence_uri=str(receipt_path),
    )


def _tpu_receipt(tmp_path, chip_hours: float) -> str:
    path = tmp_path / "tpu-accounting" / f"{chip_hours!r}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"chip_hours": chip_hours, "solver": "small"}))
    return str(path)


def test_campaign_section_counts_reasons_and_window_delta(tmp_path):
    ledger = _build_ledger(
        tmp_path,
        [
            _row("scored-a", Solver.HOSTED, "a", Outcome.SCORED, recorded_at="2026-12-02T10:00:00+00:00"),
            _row("scored-b", Solver.HOSTED, "b", Outcome.SCORED, recorded_at="2026-12-02T11:00:00+00:00"),
            _row(
                "capacity-wait",
                Solver.SMALL,
                "a",
                Outcome.UNSCORED,
                reason=GapReason.PROVIDER_CAPACITY_WAIT,
                recorded_at="2026-12-02T12:00:00+00:00",
            ),
        ],
    )
    since = datetime(2026, 12, 2, 0, tzinfo=UTC)
    report = drep.build_campaign_report(ledger, since=since)
    hosted = report["solvers"]["hosted"]
    assert hosted["population_cells"] == 1
    assert hosted["measured"] == 1
    assert hosted["pending"] == 0
    assert hosted["scored_attempts_since"] == 2
    small = report["solvers"]["small"]
    assert small["measured"] == 0
    assert small["pending"] == 1
    assert small["top_reasons"] == {"PROVIDER_CAPACITY_WAIT": 1}
    assert small["missing_task_attempts"] == 2
    # the delta recomputes cells over pre-window rows: nothing existed then
    assert hosted["measured_delta_since"] == 1 - 0
    assert report["population"]["sources"] == 1
    assert report["population"]["cells"] == 1
    assert report["campaign_id"] == "fixture-campaign"
    assert report["cost"]["budget_limit_gpu_hours"] is None


def test_campaign_cost_reads_tpu_accounting_receipts(tmp_path):
    """TPU pool rows carry gpu_hours=0; the spend lives in their tpu-accounting receipts."""
    receipt_a = _tpu_receipt(tmp_path, 12.5)
    receipt_b = _tpu_receipt(tmp_path, 4.0)
    gpu_pool = _pool_row(Solver.HOSTED, "gpu-pool-1", 3.25, tmp_path / "engine-pool:hosted.json")
    ledger = _build_ledger(
        tmp_path,
        [
            _pool_row(Solver.SMALL, "tpu-pool-a", 0.0, receipt_a, recorded_at="2026-12-02T06:00:00+00:00"),
            _pool_row(Solver.SMALL, "tpu-pool-b", 0.0, receipt_b, recorded_at="2026-12-01T06:00:00+00:00"),
            gpu_pool,
        ],
    )
    since = datetime(2026, 12, 2, 0, tzinfo=UTC)
    report = drep.build_campaign_report(ledger, since=since)
    cost = report["cost"]
    # the TPU rows' own gpu_hours are 0 by construction; the receipts carry the spend
    assert cost["pool_gpu_hours_recorded"] == 3.25
    assert cost["pool_chip_hours_recorded"] == 16.5
    assert cost["pool_cost_rows"] == 3
    # only the in-window receipt counts toward the window total
    assert cost["pool_chip_hours_since"] == 12.5
    assert cost["pool_gpu_hours_since"] == 3.25  # the GPU-era row is inside the window
    small = report["solvers"]["small"]
    assert small["pool_chip_hours_since"] == 12.5
    assert small["pool_gpu_hours_since"] == 0.0
    hosted = report["solvers"]["hosted"]
    assert hosted["pool_gpu_hours_since"] == 3.25
    assert hosted["pool_chip_hours_since"] == 0.0
    # a pool row without a tpu-accounting receipt contributes its own gpu_hours
    text = "\n".join(drep.render_campaign_section(report))
    assert "pool_chip_hours_recorded=16.5" in text
    assert "pool_chip_hours_since=12.5" in text


def test_campaign_section_prior_rows_change_the_delta(tmp_path):
    before = "2026-12-01T00:00:00+00:00"
    during = "2026-12-02T00:00:00+00:00"
    ledger = _build_ledger(
        tmp_path,
        [
            _row("old-a", Solver.HOSTED, "a", Outcome.SCORED, recorded_at=before),
            _row("old-b", Solver.HOSTED, "b", Outcome.SCORED, recorded_at=before),
            _row("new-a", Solver.SMALL, "a", Outcome.SCORED, recorded_at=during),
            _row("new-b", Solver.SMALL, "b", Outcome.SCORED, recorded_at=during),
        ],
    )
    since = datetime(2026, 12, 2, 0, tzinfo=UTC)
    report = drep.build_campaign_report(ledger, since=since)
    hosted = report["solvers"]["hosted"]
    small = report["solvers"]["small"]
    # both solvers measured the same source; the window split the evidence
    assert hosted["measured_delta_since"] == 0
    assert small["measured_delta_since"] == 1
    assert small["scored_attempts_since"] == 2


def test_campaign_source_matrix_and_drill_down(tmp_path):
    ledger = _build_ledger(
        tmp_path,
        [
            _row("scored-a", Solver.HOSTED, "a", Outcome.SCORED),
            _row("scored-b", Solver.HOSTED, "b", Outcome.SCORED),
        ],
    )
    report = drep.build_campaign_report(ledger, since=None, source_ids=(SOURCE_ID, "Src:absent"))
    matrix = report["source_matrix"]
    assert matrix[SOURCE_ID] == {
        "hosted": "MEASURED",
        "small": "NEEDS_ATTEMPTS",
        "snowball": "NEEDS_ATTEMPTS",
        "large": "NEEDS_ATTEMPTS",
    }
    detail = report["source_detail"][SOURCE_ID]
    assert detail["in_population"] is True
    assert detail["hosted"]["state"] == "MEASURED"
    assert detail["hosted"]["scored_attempts"] == 2
    assert detail["small"]["n_missing"] == 2
    assert detail["small"]["latest_recorded_at"] is None
    absent = report["source_detail"]["Src:absent"]
    assert absent["in_population"] is False


def test_campaign_section_missing_campaign_json_names_the_artifact(tmp_path):
    (tmp_path / "ledger" / LEDGER_VERSION).mkdir(parents=True)
    report = drep.build_campaign_report(str(tmp_path / "ledger"), since=None)
    assert report["campaign"] is None
    assert "no v1/campaign.json" in report["notes"][0]


def test_render_campaign_section_prints_every_basis(tmp_path):
    ledger = _build_ledger(
        tmp_path,
        [
            _row("scored-a", Solver.HOSTED, "a", Outcome.SCORED),
            _row("scored-b", Solver.HOSTED, "b", Outcome.SCORED),
        ],
    )
    report = drep.build_campaign_report(ledger, since=datetime(2026, 12, 2, tzinfo=UTC))
    text = "\n".join(drep.render_campaign_section(report))
    assert "== reconciler campaign ==" in text
    assert "population: 1 sources" in text
    assert "fixture-campaign" in text
    assert "PROVIDER_CAPACITY_WAIT" not in text  # no gaps in this fixture
    assert "no v1/budget.json" in text


def test_since_window_filters_scored_attempts_only_in_protocol(tmp_path):
    ledger = _build_ledger(
        tmp_path,
        [
            _row("old-scored", Solver.HOSTED, "a", Outcome.SCORED, recorded_at="2026-12-01T00:00:00+00:00"),
            _row(
                "new-observation",
                Solver.HOSTED,
                "b",
                Outcome.OBSERVATION,
                reason=GapReason.PROVIDER_CAPACITY_WAIT,
                recorded_at="2026-12-02T00:00:00+00:00",
            ),
        ],
    )
    since = datetime(2026, 12, 2, 0, tzinfo=UTC)
    report = drep.build_campaign_report(ledger, since=since)
    hosted = report["solvers"]["hosted"]
    # the pre-window scored row stays out of the window counts but the cell is measured
    assert hosted["scored_attempts_since"] == 0
    assert hosted["rows_since"] == 1
