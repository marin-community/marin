# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from marin.execution.lazy import ArtifactStep
from marin.rl.cli import _skyrl_executions, _submission_route
from marin.rl.curriculum import CurriculumEntry, CurriculumValidation, RlCurriculum, SamplingMode, SourcePin
from marin.rl.skyrl import SkyRLRun

from experiments.post_training.long_loop.mochi_lr_data import prepare_validation_pool
from experiments.post_training.long_loop.mochi_lr_steps import CONTROL, Arm, arm_evaluation, arm_round, main
from experiments.post_training.long_loop.round_runner import load_round
from experiments.post_training.long_loop.spec_pipeline import runtime_execution
from experiments.post_training.task_curation.curriculum_manifest import curriculum_from_manifest


def test_validation_sample_preserves_every_control_training_byte(tmp_path):
    source = tmp_path / "control"
    source.mkdir()
    files, training_files, counts = {}, {}, {}
    entries = []
    for label, count in (("small", 25), ("large", 475)):
        name = f"{label}.parquet"
        rows = [{"task_spec": json.dumps({"id": f"{label}-{index}"}), "teacher_route": label} for index in range(count)]
        pq.write_table(pa.Table.from_pylist(rows), source / name)
        files[name] = hashlib.sha256((source / name).read_bytes()).hexdigest()
        training_files[label], counts[label] = name, count
        entries.append(
            CurriculumEntry(label, label, "1", SourcePin(label, "a" * 40, "https://example.org"), "fixture", 0.5)
        )
    curriculum = RlCurriculum(
        "fixture", "1", SamplingMode.WEIGHTED, tuple(entries), (), 20261020, CurriculumValidation(0, 20261020, ())
    )
    definition = dataclasses.asdict(curriculum)
    definition.pop("fingerprint")
    manifest = {
        "files": files,
        "training_files": training_files,
        "train_composition": counts,
        "composition": counts,
        "curriculum": curriculum.identity,
        "curriculum_definition": definition,
        "validation": {"size": 0, "seed": 20261020, "rows": []},
    }
    (source / "manifest.json").write_text(json.dumps(manifest))
    outputs = [tmp_path / "first", tmp_path / "second"]
    for output in outputs:
        prepare_validation_pool(
            str(source), hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest(), str(output)
        )
        result = json.loads((output / "manifest.json").read_text())
        for name in training_files.values():
            assert (output / name).read_bytes() == (source / name).read_bytes()
        frozen = curriculum_from_manifest(result)
        assert frozen.seed == curriculum.seed
        assert frozen.entries == curriculum.entries
        assert len(frozen.validation.rows) == 200
        train_ids = {
            json.loads(row["task_spec"])["id"]
            for name in training_files.values()
            for row in pq.read_table(output / name).to_pylist()
        }
        val_ids = {
            json.loads(row["task_spec"])["id"] for row in pq.read_table(output / "validation.parquet").to_pylist()
        }
        assert len(train_ids) == 500
        assert len(val_ids) == 200
        assert val_ids <= train_ids
        assert result["train_composition"] == counts
        assert sum(row.label == "small" for row in frozen.validation.rows) < 25
    assert (outputs[0] / "manifest.json").read_bytes() == (outputs[1] / "manifest.json").read_bytes()


@pytest.mark.parametrize("arm,rate,steps", [(Arm.STEPS, 1e-5, 150), (Arm.LR3, 3e-5, 50), (Arm.LR10, 1e-4, 50)])
def test_arms_preserve_control_optimizer_and_initializer_except_muon_rate(arm, rate, steps):
    control = load_round(CONTROL)
    spec = arm_round(arm, "2026.11.28.731", "/fixture/shared-validation")
    original = control.rl.recipe["trainer"]["policy"]["optimizer_config"]
    actual = spec.rl.recipe["trainer"]["policy"]["optimizer_config"]
    assert actual == {**original, "lr": rate}
    assert actual["optimizer_kwargs"]["adam_lr"] == 2.307692307692308e-6
    assert spec.adopted_model == control.adopted_model
    assert spec.rl.role_plan == {**control.rl.role_plan, "policy_num_nodes": 24}
    assert spec.rl.megatron == {**control.rl.megatron, "pipeline_model_parallel_size": 24}
    assert spec.rl.recipe["generator"] == control.rl.recipe["generator"]
    assert spec.rl.recipe["environment"] == control.rl.recipe["environment"]
    assert spec.rl.recipe["trainer"]["algorithm"] == control.rl.recipe["trainer"]["algorithm"]
    assert spec.rl.recipe["trainer"]["rollout_buffer"] == control.rl.recipe["trainer"]["rollout_buffer"]
    assert spec.rl.max_steps == steps
    assert spec.rl.pools == {"uri": "/fixture/shared-validation"}


def test_public_cli_accepts_documented_arm_value(tmp_path):
    with main.make_context(
        "mochi-lr-steps",
        [
            "--arm",
            "lr-s-150",
            "--version",
            "2026.11.28.731",
            "--validation-pool",
            "/fixture/pool",
            "--validation-output",
            str(tmp_path),
        ],
    ) as context:
        assert context.params["arm"] == "lr-s-150"


def test_shape1_recovery_restores_full_state_and_preserves_remaining_clock():
    original = arm_round(Arm.LR3_RATIO_SHAPE1, "2026.11.30.741", "/fixture/pool")
    checkpoint = "/fixture/741/checkpoints/global_step_5"
    resumed = arm_round(
        Arm.LR3_RATIO_SHAPE1, "2026.11.30.744", "/fixture/pool", native_checkpoint=checkpoint, resume_elapsed=4000
    )
    trainer = resumed.rl.recipe["trainer"]
    assert resumed.rl.native_checkpoint == checkpoint
    assert resumed.adopted_model == original.adopted_model
    assert trainer["resume_mode"] == "from_path"
    assert trainer["restore_dataloader_state"] is True
    assert trainer["reset_global_step_on_resume"] is False
    assert trainer["policy"]["optimizer_config"] == original.rl.recipe["trainer"]["policy"]["optimizer_config"]
    assert resumed.rl.max_steps == 50
    assert resumed.rl.execution["job_timeout_seconds"] == original.rl.execution["job_timeout_seconds"] - 4000
    assert resumed.rl.execution["coordinator_timeout_hours"] == original.rl.execution["coordinator_timeout_hours"] - 1


def test_shape1_arm_charges_only_the_approved_shaping_keys():
    control = load_round(CONTROL)
    spec = arm_round(Arm.LR3_RATIO_SHAPE1, "2026.11.30.741", "/fixture/shared-validation")
    trainer = spec.rl.recipe["trainer"]
    control_trainer = control.rl.recipe["trainer"]
    # The coordinator-approved diff (2026-11-30): clamp true; loop 512/4096 with
    # penalty 1.0; non_termination penalty 1.0; every other control key unchanged.
    assert trainer["algorithm"]["rloo_clamp_all_fail_positive_advantage"] is True
    # The control recipe predates the clamp key; absent means false at render time.
    assert control_trainer["algorithm"].get("rloo_clamp_all_fail_positive_advantage", False) is False
    assert trainer["algorithm"] == {**control_trainer["algorithm"], "rloo_clamp_all_fail_positive_advantage": True}
    shaping = spec.rl.recipe["generator"]["trajectory_reward_shaping"]
    control_shaping = control.rl.recipe["generator"]["trajectory_reward_shaping"]
    assert shaping["loop"] == {"max_period_tokens": 512, "tail_tokens": 4096, "penalty": 1.0}
    assert shaping["non_termination"] == {"penalty": 1.0}
    assert shaping["overlong"] == control_shaping["overlong"]
    assert shaping["reasoning_span"] == control_shaping["reasoning_span"]
    assert set(shaping) == set(control_shaping) | {"loop", "non_termination"}
    # The arm inherits the lr-3e-5-ratio protocol truncated to 50 steps.
    assert trainer["policy"]["optimizer_config"]["lr"] == 3e-5
    assert trainer["policy"]["optimizer_config"]["optimizer_kwargs"]["adam_lr"] == 6.923076923076923e-6
    assert trainer["rollout_buffer"]["max_staleness_steps"] == 3
    assert spec.rl.max_steps == 50


@pytest.mark.parametrize(
    "arm",
    [
        Arm.STEPS,
        Arm.LR3_RATIO,
        Arm.LR10_RATIO_STALE1,
        Arm.LR3_RATIO_SCALE2,
        Arm.LR3_RATIO_SCALE4,
        Arm.LR3_RATIO_SHAPE1,
    ],
)
def test_training_and_best_final_evaluations_share_one_named_coordinator(tmp_path, arm):
    spec = arm_round(arm, "2026.11.28.731", "/fixture/pool")
    training = ArtifactStep.adopt(spec.name, spec.version, str(tmp_path), kind=SkyRLRun)
    training = dataclasses.replace(training, runtime_args={"skyrl_execution": runtime_execution(spec.rl.execution)})
    terminal = arm_evaluation(spec, training)
    route = _submission_route(_skyrl_executions([terminal]))
    assert route.coordinator_name == f"mochi-{arm.value}-2026.11.28.731"
    assert route.priority == "production"
    assert route.target_cluster == "cw-us-east-08a"
