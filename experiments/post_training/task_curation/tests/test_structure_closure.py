# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The pinned source declarations convert and verify native structural rows."""

import json
from pathlib import Path

import pytest
from shellbox.image import TaskResource
from taskcompendium.models import TextMessage
from taskcompendium.pipeline.controls import run_controls
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import CheckStatus, ImportFailureKind, ImportRejection, IntendedUse
from taskcompendium.runtime.resources import inline_resource, resource_bytes

from experiments.post_training.task_curation.datasets.structure_closure import (
    PREFIX_SPLITS_WORD,
    sources,
    splits_word,
)
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task

FIXTURE = Path(__file__).parent / "fixtures/structure_closure.json"


def test_structure_closure_source_uses_text_prefill_and_passes_grader_controls():
    source = next(
        source for source in sources() if source.config is not None and source.config.intended_use == IntendedUse.TRAIN
    )
    config = source.config
    assert config is not None and config.controls is not None and config.source.select is not None
    row = json.loads(FIXTURE.read_text())
    native = json.loads(row["lowered_task_spec"])["task"]
    native_config = json.loads(resource_bytes(TaskResource.model_validate(native["resources"]["verifier"][0])))
    task = converted_task(config, row)
    assert task.context.events[-1] == TextMessage(role="assistant", content=native_config["extras"]["prefix"])
    verification = run_controls(task, controls=config.controls, machines=None)
    assert verification.checks and all(check.status == CheckStatus.PASS for check in verification.checks)
    other_family = {"lowered_task_spec": json.dumps({"task": {"source": {"dataset": "NVIDIA"}}})}
    assert not config.source.select(other_family, ConversionContext({}, None))


@pytest.mark.parametrize(
    "prefix,expected,split",
    [
        ('{"task":"weather_f', '{"task":"weather_forecast"}', True),
        ('{"n":1', '{"n":12}', True),
        ('{"task":"weather_', '{"task":"weather_forecast"}', True),
        ('{"task":"irrelevance_0"', '{"task":"irrelevance_0"}', False),
        ('{"task":', '{"task":"x"}', False),
        ('{"a":[1', '{"a":[1,2]}', False),
        ('{"task":"weather ', '{"task":"weather forecast"}', False),
        ("", "{}", False),
    ],
)
def test_splits_word_flags_prefixes_cut_between_word_characters(prefix, expected, split):
    assert splits_word(prefix, expected) == split


def test_structure_closure_source_rejects_a_prefix_cut_inside_a_word():
    source = next(
        source for source in sources() if source.config is not None and source.config.intended_use == IntendedUse.TRAIN
    )
    config = source.config
    assert config is not None
    row = json.loads(FIXTURE.read_text())
    lowered = json.loads(row["lowered_task_spec"])
    resource = lowered["task"]["resources"]["verifier"][0]
    native_config = json.loads(resource_bytes(TaskResource.model_validate(resource)))
    extras = native_config["extras"]
    cut = extras["expected"].index("irrelevance") + len("irrel")
    extras["prefix"] = extras["expected"][:cut]
    lowered["task"]["resources"]["verifier"][0] = inline_resource(
        "config.json", json.dumps(native_config).encode()
    ).model_dump(mode="json")
    result = convert_row(config, {**row, "lowered_task_spec": json.dumps(lowered)})
    assert isinstance(result, ImportRejection)
    assert (result.kind, result.reason) == (ImportFailureKind.SOURCE_DEFECT, PREFIX_SPLITS_WORD)
