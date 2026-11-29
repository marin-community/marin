# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import hashlib
import json
from pathlib import Path

import fsspec
import pytest
from marin.execution.artifact import ArtifactRecord, result_type_name, write_record
from marin.rl.skyrl import SkyRLRun
from rigging.filesystem.storage_path import StoragePath

from experiments.evaluation.micro210 import ServingProfileName, registered_serving_profile
from experiments.evaluation.micro210_policy import POLICY_REFERENCE, Micro210Model, Micro210Record, Micro210Route
from experiments.post_training.long_loop import rl_terminal_evaluation as terminal


@pytest.mark.parametrize("export_exists", [True, False])
def test_comparison_export_preserves_selected_best_and_binds_native_launch(tmp_path, monkeypatch, export_exists):
    training_output = tmp_path / "training"
    export = training_output / "exports/global_step_50/policy"
    export.mkdir(parents=True)
    if export_exists:
        (export / terminal.MODEL_MANIFEST_FILENAME).write_text('{"step":50}')
    compiled = {"run": {"id": "fixture-training"}}
    (training_output / "resolved-launch.yaml").write_text(json.dumps({"config": compiled}))
    training = SkyRLRun(
        hf_model_uri=str(training_output / "exports/global_step_100/policy"),
        global_step=100,
        tokenizer_uri="fixture-tokenizer",
        tokenizer_revision="a" * 40,
        checkpoint_root=str(training_output / "checkpoints"),
        draft_checkpoint_root=None,
        terminal_manifest_uri=str(training_output / "terminal.json"),
        iris_job_id="/fixture/training",
        run_id="fixture-training",
        attempt_id="fixture-attempt",
    )

    def native_export(arguments):
        assert not export_exists, "A verified comparison export must be reused"
        launch = Path(arguments[arguments.index("--launch-config") + 1])
        assert json.loads(launch.read_text()) == compiled
        assert arguments[-2:] == ["--recover-step", "50"]
        (export / terminal.MODEL_MANIFEST_FILENAME).write_text('{"step":50}')

    monkeypatch.setattr(terminal, "native_command", native_export)
    output = tmp_path / "comparison"
    result = terminal.run_checkpoint_export(terminal.CheckpointExport(training, str(training_output), 50, str(output)))

    assert result.global_step == 50
    assert result.hf_model_uri == str(export)
    assert training.global_step == 100
    assert training.hf_model_uri.endswith("global_step_100/policy")
    assert json.loads((output / "policy-selection.json").read_text()) == {
        "step": 50,
        "policy_uri": str(export),
        "training_run": "fixture-training",
    }


def test_preserve_completed_micro210_reads_the_native_launch_envelope(tmp_path, monkeypatch):
    # Envelope and generation-only result contract from completed Mochi .129 Micro210.
    output = "s3://marin-us-east-08a/marin/evaluations/mochi129"
    temporary = "s3://marin-us-east-08a/tmp/ttl=14d/mochi129"
    filesystem = fsspec.filesystem("file")

    def resolve(url, **kwargs):
        return filesystem, str(tmp_path / str(url).removeprefix("s3://"))

    def open_url(url, mode="rb", **kwargs):
        fs, key = resolve(url)
        if "w" in mode:
            Path(key).parent.mkdir(parents=True, exist_ok=True)
        return fs.open(key, mode, **kwargs)

    monkeypatch.setattr("rigging.filesystem.storage_path._url_to_fs", resolve)
    monkeypatch.setattr("rigging.filesystem.storage_path._open_url", open_url)
    monkeypatch.setattr("marin.rl.skyrl_records.filesystem_for", resolve)
    monkeypatch.setattr("rigging.fsutil.verified_copy.filesystem_for", resolve)
    (StoragePath(output) / "resolved-launch.yaml").write_text(
        json.dumps(
            {
                "config": {"artifacts": {"attempts_root": f"{temporary}/attempts"}},
                "train_data_sources": [],
                "val_data_sources": ["frozen-micro210"],
            }
        )
    )
    archive = StoragePath(temporary) / "attempts/acc93c2f5dba/trial/result.json"
    archive.write_bytes(b'{"verifier_result":{"rewards":{"reward":1}}}')
    result = SkyRLRun(
        hf_model_uri=None,
        global_step=None,
        tokenizer_uri="marin-community/marin-tokenizer-tools",
        tokenizer_revision="3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09",
        checkpoint_root=f"{temporary}/checkpoints",
        draft_checkpoint_root=None,
        terminal_manifest_uri=f"{output}/terminal.json",
        iris_job_id="/fixture/mochi129-micro210",
        run_id="long-loop/mochi-v5-exp3-rl/micro210-2026.11.25.129",
        attempt_id="acc93c2f5dba",
    )

    def finish(arguments):
        receipt = Path(arguments[arguments.index("--receipt") + 1])
        receipt.write_text(json.dumps({"scored": 421, "assigned": 434, "coverage_eligible": True}))

    monkeypatch.setattr(terminal, "native_command", finish)
    recovered = terminal.preserve_evaluation(terminal.EvaluationPreservation(result, output, f"{output}/preserve"))
    assert recovered == result
    permanent = f"{output}/trial-archives"
    assert (StoragePath(permanent) / "attempts/acc93c2f5dba/trial/result.json").read_bytes() == archive.read_bytes()
    coverage = json.loads((StoragePath(output) / "coverage-ready.json").read_bytes())
    manifest = StoragePath(coverage["archive_copy"]["manifest_uri"]).read_bytes()
    assert coverage["archive_copy"]["manifest_sha256"] == hashlib.sha256(manifest).hexdigest()
    assert coverage["archive_copy"]["files"] == 1
    assert coverage["scored"] == 421
    assert json.loads((StoragePath(output) / "preserve/preservation.json").read_bytes()) == {
        "source": output,
        "job_id": result.iris_job_id,
    }


def test_reused_preservation_propagates_coverage_through_multiple_selections(tmp_path):
    result = SkyRLRun(
        hf_model_uri=None,
        global_step=None,
        tokenizer_uri="fixture",
        tokenizer_revision="a" * 40,
        checkpoint_root="fixture",
        draft_checkpoint_root=None,
        terminal_manifest_uri="fixture",
        iris_job_id="/fixture/eval",
        run_id="fixture-eval",
        attempt_id="fixture-attempt",
    )
    source = tmp_path / "comparison-eval"
    source.mkdir()
    coverage = b'{"scored":432,"assigned":434,"coverage_eligible":true}'
    (source / "coverage-ready.json").write_bytes(coverage)
    for name in ("best", "final"):
        output = tmp_path / name
        reused = terminal.run_distinct_evaluation(terminal.ReusedEvaluation(result, str(source), str(output)))
        preserved = terminal.preserve_evaluation(
            terminal.EvaluationPreservation(reused, str(output), str(output / "preserve"))
        )
        assert preserved == result
        assert (output / "coverage-ready.json").read_bytes() == coverage
        assert json.loads((output / "preserve/preservation.json").read_text())["source"] == str(source)
        source = output


@pytest.mark.parametrize("case", ["matched", "wrong_model", "wrong_policy", "subset", "uncommitted"])
def test_early_comparison_reuses_only_the_committed_matching_full_evaluation(tmp_path, case):
    source = tmp_path / "early"
    source.mkdir()
    profile = registered_serving_profile(ServingProfileName.MOCHI_GB200_V2)
    expected = Micro210Record(
        POLICY_REFERENCE.sha256,
        Micro210Model("s3://fixture/policy50", "sha256:" + "a" * 64, "fixture-tokenizer", "b" * 40),
        "terminal@2026.11.29.735",
        str(tmp_path / "terminal"),
        POLICY_REFERENCE,
        Micro210Route("lib/iris/config/cw-us-east-08a.yaml", "lib/iris/config/cw-us-east-08a.yaml", "cw-us-east-08a", 0),
    )
    canonical = dataclasses.asdict(expected)
    canonical.update(
        run_id="early@2026.11.29.735",
        output_uri=str(source),
        serving_profile=dataclasses.asdict(profile),
        model_manifest_filename=terminal.MODEL_MANIFEST_FILENAME,
    )
    if case == "wrong_model":
        canonical["model"]["identity"] = "sha256:" + "c" * 64
    if case == "wrong_policy":
        canonical["policy_reference"]["sha256"] = "d" * 64
    if case == "subset":
        canonical["selection"] = {"row_indices": [0]}
    (source / "canonical-evaluation.json").write_text(json.dumps(canonical))
    result = SkyRLRun(
        hf_model_uri=None,
        global_step=None,
        tokenizer_uri="fixture-tokenizer",
        tokenizer_revision="b" * 40,
        checkpoint_root="s3://fixture/checkpoints",
        draft_checkpoint_root=None,
        terminal_manifest_uri="s3://fixture/terminal.json",
        iris_job_id="/fixture/early",
        run_id="early",
        attempt_id="attempt",
    )
    if case != "uncommitted":
        write_record(
            ArtifactRecord(
                output_path=str(source), result_type=result_type_name(SkyRLRun), result=result.result_payload()
            )
        )
    if case != "matched":
        with pytest.raises(ValueError):
            terminal.verified_comparison_run(str(source), expected, profile, terminal.MODEL_MANIFEST_FILENAME)
        return
    reused = terminal.verified_comparison_run(str(source), expected, profile, terminal.MODEL_MANIFEST_FILENAME)
    assert reused.iris_job_id == "/fixture/early"
    assert reused.attempt_id == "attempt"
