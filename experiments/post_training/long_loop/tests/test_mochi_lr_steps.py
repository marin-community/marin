# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from marin.rl.curriculum import CurriculumEntry, CurriculumValidation, RlCurriculum, SamplingMode, SourcePin

from experiments.post_training.long_loop.mochi_lr_data import prepare_validation_pool
from experiments.post_training.long_loop.mochi_lr_steps import CONTROL, Arm, arm_round
from experiments.post_training.long_loop.round_runner import load_round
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
    assert spec.rl.role_plan == control.rl.role_plan
    assert spec.rl.megatron == control.rl.megatron
    assert spec.rl.recipe["generator"] == control.rl.recipe["generator"]
    assert spec.rl.recipe["environment"] == control.rl.recipe["environment"]
    assert spec.rl.recipe["trainer"]["algorithm"] == control.rl.recipe["trainer"]["algorithm"]
    assert spec.rl.recipe["trainer"]["rollout_buffer"] == control.rl.recipe["trainer"]["rollout_buffer"]
    assert spec.rl.max_steps == steps
    assert spec.rl.pools == {"uri": "/fixture/shared-validation"}
