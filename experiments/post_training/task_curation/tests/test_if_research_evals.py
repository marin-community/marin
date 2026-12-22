# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The instruction-following and research-eval declarations keep their served contracts."""

import json

import pytest
from taskcompendium.models import StatedFormat
from taskcompendium.pipeline.models import ImportRejection, NormalizedTask
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets import dolci_precise_if, ifbench, structeval
from experiments.post_training.task_curation.sources import all_sources
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task

STRUCTEVAL_ROW = {
    "task_id": "fixture-structured",
    "query": "Return the requested object.",
    "feature_requirements": "path",
    "task_name": "fixture",
    "input_type": "text",
    "output_type": "json",
    "query_example": "{}",
    "VQA": None,
    "raw_output_metric": ["a.b"],
    "rendering": False,
}
IFBENCH_ROW = {
    "key": "fixture",
    "messages": [{"content": "Name a color in lowercase.", "role": "user"}],
    "ground_truth": "[{'instruction_id': ['change_case:english_lowercase'], 'kwargs': [None]}]",
    "dataset": "ifeval",
    "constraint_type": "single",
    "constraint": "Use lowercase.",
}


def test_structeval_converts_the_non_renderable_subset():
    """The renderability ruling keeps the path-validated rows and rejects the VLM-scored ones."""
    converted = convert_row(structeval.sources()[0].config, STRUCTEVAL_ROW)
    assert isinstance(converted, NormalizedTask)
    assert converted.task.tags[:1] == ("eval",)


def test_structeval_rejects_a_renderable_row_as_grader_missing():
    """Renderable rows are the typed grader-missing exclusion, not a silent drop."""
    rejected = convert_row(structeval.sources()[0].config, {**STRUCTEVAL_ROW, "rendering": True})
    assert isinstance(rejected, ImportRejection)
    assert rejected.reason == "grader_missing_renderable_structeval"


def test_structeval_rejects_a_metric_path_the_official_grammar_cannot_tokenize():
    """The official path tokenizer decides admission at conversion time."""
    rejected = convert_row(structeval.sources()[0].config, {**STRUCTEVAL_ROW, "raw_output_metric": [""]})
    assert isinstance(rejected, ImportRejection)
    assert rejected.reason == "invalid_metric_paths"


def test_ifbench_ships_the_verifyit_checks_for_the_row_bundle():
    """The converted task carries the row's instructions as verifyit constraint config."""
    task = converted_task(ifbench.sources()[0].config, IFBENCH_ROW)
    configs = [
        json.loads(resource_bytes(resource)) for resource in task.resources.verifier if resource.path == "config.json"
    ]
    assert configs == [{"constraints": [{"name": "change_case:english_lowercase", "params": {}}]}]
    assert isinstance(task.answer_format, StatedFormat)


@pytest.mark.parametrize(
    ("bundle", "reason"),
    [
        ("[{'instruction_id': ['keywords:key_sentences'], 'kwargs': [None]}]", "unsupported_ifeval_constraint"),
        (
            "[{'instruction_id': ['language:response_language'], 'kwargs': [{'language': 'gu'}]}]",
            "unsupported_ifeval_constraint",
        ),
        ("not a bundle", "invalid_ifbench_contract"),
    ],
)
def test_ifbench_fails_closed_on_unresolvable_or_unsupported_instructions(bundle, reason):
    """An instruction verifyit cannot resolve is a typed rejection, never a silently graded task."""
    rejected = convert_row(ifbench.sources()[0].config, {**IFBENCH_ROW, "ground_truth": bundle})
    assert isinstance(rejected, ImportRejection)
    assert rejected.reason == reason


@pytest.mark.parametrize(
    ("source_id", "name", "version"),
    [
        ("AllenAI:Dolci-Think-SFT-Clean-v2/precise-if", "dolci-precise-if", dolci_precise_if.VERSION),
        ("AllenAI:IF_multi_constraints_upto5", "ifbench-train", ifbench.VERSION),
        ("Tiger-lab:StructEval", "structeval-path-validation", structeval.VERSION),
    ],
)
def test_the_declaration_serves_from_the_catalog(source_id, name, version):
    """Each ported declaration reaches the registry under its served identity."""
    source = all_sources()[source_id]
    assert (source.name, source.version) == (name, version)
    assert source.declaration.status == "Available"


def test_dolci_declares_every_published_train_shard():
    """The pinned Precise IF revision publishes 128 TRAIN shards and the recipe reads all of them."""
    assert len(dolci_precise_if.FILES) == 128
    assert dolci_precise_if.FILES[0] == "data/train-00000-of-00128.parquet"
    assert dolci_precise_if.FILES[-1] == "data/train-00127-of-00128.parquet"
    assert dolci_precise_if.source(dolci_precise_if.FILES).files == dolci_precise_if.FILES


def test_ifbench_declares_the_pinned_training_split():
    """IFBench's declaration pins the multi-constraint TRAIN split."""
    source = ifbench.sources()[0]
    assert source.info.id == "AllenAI:IF_multi_constraints_upto5"
    assert source.dataset.name == "allenai/IF_multi_constraints_upto5"
    assert source.dataset.revision == ifbench.REVISION
    assert source.files == ifbench.FILES
