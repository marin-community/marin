# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace
from types import SimpleNamespace

import click
import pytest
from marin.inference.config import ResolvedModelLocator
from rigging.filesystem.storage_path import StoragePath

from experiments.benchmarks import speed_bench
from experiments.benchmarks.speed_bench import (
    SETTINGS_FILE,
    Sampling,
    baseline_settings,
    category_accept_lengths,
    output_token_check,
    pinned_draft,
    resolved_target,
    reuse_baseline,
)
from experiments.evaluation.models import models

SAMPLING = Sampling(concurrency=32, max_output_tokens=16384, temperature=1.0)


def _settings(model_name, model, checkpoint):
    return baseline_settings(
        model_name, model, checkpoint, accelerator="GB200x4", sampling=SAMPLING, inference_build={"backend": "vllm"}
    )


def _earlier_run(tmp_path, settings) -> StoragePath:
    run = tmp_path / "earlier"
    run.mkdir()
    (run / SETTINGS_FILE).write_text(json.dumps(settings))
    return StoragePath(str(run))


def test_a_baseline_is_refused_after_the_hub_branch_moves_to_a_new_revision(tmp_path, monkeypatch):
    heads = iter(["a" * 40, "b" * 40])
    monkeypatch.setattr(speed_bench, "prepare_model", lambda model: replace(model, revision=next(heads)))
    entry = models()["qwen3-8b"]
    assert entry.revision is None
    earlier = _earlier_run(tmp_path, _settings("qwen3-8b", *resolved_target(entry)))

    with pytest.raises(click.BadParameter, match="baseline_model"):
        reuse_baseline(earlier, _settings("qwen3-8b", *resolved_target(entry)), tmp_path / "scratch")


def test_a_baseline_is_refused_after_its_object_store_checkpoint_is_rewritten(tmp_path, monkeypatch):
    monkeypatch.setattr(speed_bench, "prepare_model", lambda model: model)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"step 1")
    entry = replace(models()["qwen3-8b"], location=f"file://{checkpoint}")
    earlier = _earlier_run(tmp_path, _settings("qwen3-8b", *resolved_target(entry)))

    (checkpoint / "model.safetensors").write_bytes(b"step 2, longer")

    with pytest.raises(click.BadParameter, match="checkpoint_digest"):
        reuse_baseline(earlier, _settings("qwen3-8b", *resolved_target(entry)), tmp_path / "scratch")


class _MovingHub:
    """A Hub whose ``main`` branch points to one commit per lookup."""

    def __init__(self, *commits):
        self.commits = iter(commits)

    def model_info(self, repo, revision):
        assert (repo, revision) == ("org/draft", "main")
        return SimpleNamespace(sha=next(self.commits))


def test_a_hub_draft_is_served_and_recorded_at_the_commit_its_branch_names_at_the_start(monkeypatch):
    hub = _MovingHub("c1" * 20, "c2" * 20)
    monkeypatch.setattr(speed_bench, "HfApi", lambda: hub)

    first, first_record = pinned_draft("org/draft@main")
    _, second_record = pinned_draft("org/draft@main")

    assert first == ResolvedModelLocator(uri=f"org/draft@{'c1' * 20}", identity="c1" * 20)
    assert first_record == {"draft": f"org/draft@{'c1' * 20}", "draft_checkpoint_digest": None}
    assert second_record["draft"] == f"org/draft@{'c2' * 20}"


def test_an_object_store_draft_rewritten_under_the_same_label_gets_a_different_record(tmp_path):
    directory = tmp_path / "draft"
    directory.mkdir()
    (directory / "model.safetensors").write_bytes(b"first export")
    ref = f"file://{directory}@run-1-final"

    draft, first_record = pinned_draft(ref)
    (directory / "model.safetensors").write_bytes(b"second export, longer")
    _, second_record = pinned_draft(ref)

    assert draft == ResolvedModelLocator(uri=f"file://{directory}", identity="run-1-final")
    assert first_record["draft"] == second_record["draft"] == ref
    assert first_record["draft_checkpoint_digest"] != second_record["draft_checkpoint_digest"]


CATEGORIES = frozenset({"coding", "math", "writing"})


def _report(tmp_path, columns: dict[str, str]):
    report = tmp_path / "report.csv"
    report.write_text(",".join(columns) + "\n" + ",".join(columns.values()) + "\n")
    return report


def test_a_report_with_every_category_is_read(tmp_path):
    report = _report(tmp_path, {"Model": "draft", "coding": "2.7", "math": "2.72", "writing": "1.83", "Overall": "2.42"})

    assert category_accept_lengths(report, CATEGORIES) == {
        "coding": 2.7,
        "math": 2.72,
        "writing": 1.83,
        "Overall": 2.42,
    }


def test_a_report_missing_a_category_fails(tmp_path):
    report = _report(tmp_path, {"Model": "draft", "coding": "2.7", "math": "2.72", "Overall": "2.71"})

    with pytest.raises(RuntimeError, match="expected all of"):
        category_accept_lengths(report, CATEGORIES)


def test_matching_token_counts_are_recorded_without_a_warning(caplog):
    check = output_token_check("dspark", aiperf_tokens=4_278_970, vllm_tokens=4_282_107)

    assert check["relative_difference"] == pytest.approx(-0.000733, abs=1e-6)
    assert not caplog.records


def test_token_counts_that_disagree_are_recorded_with_a_warning(caplog):
    check = output_token_check("dspark", aiperf_tokens=4_000_000, vllm_tokens=4_282_107)

    assert check == {"aiperf": 4_000_000, "vllm": 4_282_107, "relative_difference": pytest.approx(-0.0659, abs=1e-4)}
    assert "dspark" in caplog.text and "-6.59%" in caplog.text


def test_a_baseline_is_refused_after_the_aiperf_lock_changes(tmp_path, monkeypatch):
    project = tmp_path / "aiperf"
    project.mkdir()
    (project / "uv.lock").write_text('[[package]]\nname = "aiperf"\nversion = "0.15.0"\n')
    monkeypatch.setattr(speed_bench, "AIPERF_PROJECT", project)
    entry = models()["qwen3-8b"]
    earlier = _earlier_run(tmp_path, _settings("qwen3-8b", entry, None))

    (project / "uv.lock").write_text('[[package]]\nname = "aiperf"\nversion = "0.16.0"\n')

    with pytest.raises(click.BadParameter, match="aiperf_lock"):
        reuse_baseline(earlier, _settings("qwen3-8b", entry, None), tmp_path / "scratch")
