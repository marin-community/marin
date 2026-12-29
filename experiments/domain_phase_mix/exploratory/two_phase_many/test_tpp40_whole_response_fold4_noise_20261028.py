# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Numerical continuity and durable stop/resume behavior for the fold-4 adapter."""

import gzip
import json
from datetime import timedelta

import numpy as np
import pytest

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    run_tpp40_whole_response_fold3_noise_20261015 as previous,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    run_tpp40_whole_response_fold4_noise_20261028 as current,
)


def test_fresh_conditional_fit_matches_frozen_estimator_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(current.procedure.backend, "require_disk_space", current._disk_guard)
    matrix = np.linspace(-0.6, 0.7, 18).reshape(-1, 1)
    observed = 0.6 + np.exp(-0.2 + 0.3 * matrix[:, 0])
    spec = {"world": "invented", "noise": "paired", "outer_fold": 4, "inner_fold": 0}
    old = previous.template.conditional_fit(tmp_path / "old.json.gz", matrix, observed, spec, "invented")
    path = tmp_path / "new.json.gz"
    new = current.procedure.template.conditional_fit(path, matrix, observed, spec, "invented")
    assert new == old
    saved = path.read_bytes()
    assert current.procedure.template.conditional_fit(path, matrix, observed, spec, "invented") == new
    assert path.read_bytes() == saved
    np.testing.assert_allclose(current.procedure.solver.prior.predict(matrix, new["selected"]), observed, atol=1e-8)
    assert json.loads(gzip.decompress(saved))["header"]["spec"] == spec


def test_deadline_stop_preserves_completed_outputs_without_starting_new_solve(tmp_path):
    existing = tmp_path / "complete.json"
    existing.write_text('{"completed": true}\n')
    before = existing.read_bytes()
    next_path = tmp_path / "next.json.gz"
    with pytest.raises(RuntimeError, match="window ended"):
        current.require_resources(next_path, current.DEADLINE + timedelta(seconds=1))
    assert existing.read_bytes() == before and not next_path.exists()
    stops = list(tmp_path.glob("deadline_stop_*.json"))
    assert len(stops) == 1
    record = json.loads(stops[0].read_text())
    assert record["next_profile"] == str(next_path) and record["scientific_failure"] is False


def test_held_scoring_waits_for_complete_population(tmp_path, monkeypatch):
    procedure = current.procedure
    monkeypatch.setattr(procedure, "OUTPUT", tmp_path)
    (tmp_path / "execution_identity.json").write_text("{}")
    monkeypatch.setattr(procedure, "execution_identity", lambda: {})
    with pytest.raises(ValueError, match="All thirty"):
        procedure.score_all()
    assert not list(tmp_path.glob("cells/**/scores.json"))
