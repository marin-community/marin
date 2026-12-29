# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Data-boundary and numerical-continuity checks for the measured falsifier."""

import sqlite3
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    run_starcoder_acquisition_retention_response_20261028 as run,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    run_tpp40_whole_response_fold3_noise_20261015 as previous,
)


def test_response_solver_is_unchanged_for_invented_observations(tmp_path, monkeypatch):
    monkeypatch.setattr(run.backend, "require_disk_space", run._disk_guard)
    matrix = np.linspace(-0.6, 0.7, 18).reshape(-1, 1)
    observed = 0.6 + np.exp(-0.2 + 0.3 * matrix[:, 0])
    spec = {"world": "invented", "noise": "0", "outer_fold": 0, "inner_fold": 1}
    old = previous.template.conditional_fit(tmp_path / "old.json.gz", matrix, observed, spec, "invented")
    new = run.template.conditional_fit(tmp_path / "new.json.gz", matrix, observed, spec, "invented")
    assert old == new


def test_training_slices_exclude_held_labels_and_keep_exact_inner_order(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT", tmp_path / "result")
    monkeypatch.setattr(run, "DATA", tmp_path / "input")
    monkeypatch.setattr(run, "TASKS", {"toy": "toy_metric"})
    monkeypatch.setattr(run, "contexts", lambda: [("4", "toy")])
    monkeypatch.setattr(run, "verify_panel", lambda: None)
    rows = pd.DataFrame({"row_id": ["a", "b", "c", "d"], "tied": [False, False, False, True]})
    data = SimpleNamespace(rows=rows)
    split = {"train": np.array([2, 0]), "test": np.array([1]), "tied_test": np.array([3]), "inner": np.array([1, 0])}
    monkeypatch.setattr(run.oracle, "inputs", lambda: (data, None))
    monkeypatch.setattr(run.oracle, "split_indices", lambda *args: split)
    run.DATA.mkdir()
    rows.to_csv(run.DATA / "rows.csv", index=False)
    (run.DATA / "folds.csv").write_text("invented split identity\n")
    pd.DataFrame({"toy_metric": [0.9, 900.0, 0.8, 800.0]}).to_csv(run.DATA / "outcomes.csv", index=False)
    run.prepare_training()
    record = run.prior.read(run.training_folder("4", "toy") / "training.json")
    assert record["train_indices"] == [2, 0] and record["inner_labels"] == [1, 0]
    assert record["observed"] == [0.8, 0.9]
    np.testing.assert_array_equal(run.training_only({"name": "toy"}, "4", split["train"]), [0.8, 0.9])
    with pytest.raises(ValueError, match="row order"):
        run.training_only({"name": "toy"}, "4", split["train"][::-1])
    split["train"] = np.array([2, 3])
    with pytest.raises(ValueError, match="asymmetric"):
        run.prepare_training()


def test_held_frame_contains_only_observed_rows_without_synthetic_matched_ties(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "DATA", tmp_path)
    rows = pd.DataFrame(
        {key: [f"{key}{i}" for i in range(6)] for key in ("row_id", "policy_id", "group_id", "source", "region")}
    )
    rows.to_csv(tmp_path / "rows.csv", index=False)
    data = SimpleNamespace(rows=rows)
    monkeypatch.setattr(
        run.oracle,
        "split_indices",
        lambda *args: {"test": np.array([4, 1]), "tied_test": np.array([5]), "train": np.array([0, 2, 3])},
    )
    indices, frame = run.held_frame(data, None, 4)
    np.testing.assert_array_equal(indices, [4, 1, 5])
    assert frame.role.tolist() == ["test", "test", "tied_test"]
    assert frame.row_id.tolist() == ["row_id4", "row_id1", "row_id5"]


def test_all75_barrier_precedes_held_outcome_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT", tmp_path)
    monkeypatch.setattr(run, "execution_identity", lambda: {})
    (tmp_path / "execution_identity.json").write_text("{}")
    with pytest.raises(ValueError, match="All75"):
        run.score_all()
    assert not (tmp_path / "predictions.csv").exists()


def test_actual_adapter_fit_uses_registered_fold_and_reuses_native_null(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT", tmp_path / "result")
    monkeypatch.setattr(run, "DATA", tmp_path / "input")
    monkeypatch.setattr(run, "verify_panel", lambda: None)
    monkeypatch.setattr(run, "contexts", lambda: [("4", "c4_en")])
    monkeypatch.setattr(run.procedure, "contexts", run.contexts)
    monkeypatch.setattr(run.procedure, "OUTPUT", run.OUTPUT)
    frozen = {"environment": run.prior.runtime(), "source_hashes": {}}
    monkeypatch.setattr(run.procedure, "execution_identity", lambda: frozen)
    monkeypatch.setattr(run, "require_resources", lambda _: None)
    monkeypatch.setattr(run.backend, "require_disk_space", run._disk_guard)
    monkeypatch.setattr(run.backend, "SHAPES", ({"rate": 0.3, "power": 0.7, "threshold": 2.0},))
    monkeypatch.setattr(run.backend, "STRENGTHS", (0.0,))
    rows = pd.DataFrame({"row_id": [f"r{i}" for i in range(8)], "tied": [False] * 7 + [True]})
    train = [6, 4, 2, 0, 5, 1]
    folds = pd.DataFrame(
        [{"row_id": f"r{i}", "role": "train", "outer_fold": 4, "inner_fold": j % 3} for j, i in enumerate(train)]
        + [
            {"row_id": "r3", "role": "test", "outer_fold": 4, "inner_fold": -1},
            {"row_id": "r7", "role": "tied_test", "outer_fold": 4, "inner_fold": -1},
        ]
    )
    code = np.linspace(0.05, 0.95, 8)
    total = np.column_stack((1 - code, 3 * code))
    data = SimpleNamespace(rows=rows, early=0.8 * total, late=0.2 * total, total_scales=np.array([1.0, 3.0]), alpha=0.8)
    monkeypatch.setattr(run.oracle, "inputs", lambda: (data, folds))
    run.DATA.mkdir()
    rows.to_csv(run.DATA / "rows.csv", index=False)
    folds.to_csv(run.DATA / "folds.csv", index=False)
    y = 0.6 + np.exp(-0.2 - 0.4 * (1 - np.exp(-((0.3 * total[:, 1]) ** 0.7))))
    pd.DataFrame({target: y for target in run.TASKS.values()}).to_csv(run.DATA / "outcomes.csv", index=False)
    run.prepare_training()
    run.prior.write(run.OUTPUT / "execution_identity.json", frozen)
    cache = tmp_path / "metadata.sqlite"
    with closing(sqlite3.connect(cache)) as connection, connection:
        connection.execute("CREATE TABLE contexts (key TEXT PRIMARY KEY, identity TEXT NOT NULL)")
        connection.execute(
            "CREATE TABLE features (context TEXT, policy TEXT, request TEXT, response TEXT, response_sha256 TEXT)"
        )
    monkeypatch.setattr(run.procedure, "CACHE", cache)
    run.fit_context(("4", "c4_en"))
    native = run.prior.read(run.cell("4", "c4_en", "aggregate_mariner") / "fit.json")
    assert native["outer_fold"] == 4 and native["train_indices"] == train
    for family in ("equal_group", "global_pool"):
        fitted = run.prior.read(run.cell("4", "c4_en", family) / "fit.json")
        assert fitted["native_full_fit_reused"] and fitted["selected"] == native["selected"]
        assert fitted["full_checkpoint"] == native["full_checkpoint"]
