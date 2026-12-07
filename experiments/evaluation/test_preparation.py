# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Artifact graph regressions for source preparation identity and release commitment."""

import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.curation import TaskFormat
from finestore.rl.status_taxonomy import DataRestriction
from fray.current_client import set_current_client
from fray.local_backend import LocalClient
from marin.execution.lazy import run
from taskcompendium.convert.answers import answer_task
from taskcompendium.evaluation.corpus import MANIFEST_FILENAME, chat_item, evaluation_cases, evaluation_protocol
from taskcompendium.evaluation.spec import (
    ChatGeneration,
    EvaluationProtocol,
    Metric,
    MetricKind,
    Sampling,
    SummaryKind,
    TextGeneration,
    TrialPolicy,
)
from taskcompendium.importers.evalchemy.code import python_item
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import IntendedUse, RawRow
from taskcompendium.pipeline.source_processing import SourceProcessingMode
from verifyit.spec import ExactSpec
from zephyr.context import ZephyrContext

from experiments.evaluation.benchmarks.code import sources as python_sources
from experiments.evaluation.preparation import EvaluationCorpusRecipe, prepare_evaluation
from experiments.post_training.task_curation.campaign import CampaignRuntime
from experiments.post_training.task_curation.config import InputOverrides, PipelineOptions
from experiments.post_training.task_curation.driver import _conversion_steps
from experiments.post_training.task_curation.environment import Environment
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin
from experiments.post_training.task_curation.tests.license_fixtures import with_license


def decode_prefix(data: dict, _context: ConversionContext, *, prefix: str) -> dict:
    return {**data, "prompt": prefix + data["prompt"]}


def convert_fixture(row: RawRow, _context: ConversionContext):
    task = answer_task(row, prompt=row.data["prompt"], spec=ExactSpec(expected=("red",)))
    return task.model_copy(update={"tags": ("eval",)})


def convert_mutating_fixture(row: RawRow, context: ConversionContext):
    task = convert_fixture(row, context)
    marker = Path(row.data["mutation_marker"])
    if not marker.exists():
        path = Path(row.data["mutate_path"])
        path.write_bytes(path.read_bytes() + b"\n")
        marker.write_text("mutation completed")
    return task


def grouped_item(task):
    return chat_item(task).model_copy(update={"groups": {"panel": "changed"}})


def fixture_source() -> RlDataSource[EvaluationCorpusRecipe]:
    return RlDataSource(
        info=SourceInfo(
            task_format=TaskFormat.TASKSPEC,
            data_restriction=DataRestriction.OPEN,
            id="Marin:eval-identity",
            upstream_dataset="eval-identity",
            upstream_name="eval-identity",
            build_path="test",
            origin=SourceOrigin.MARIN,
            family="test",
            tags=("eval",),
            count=1,
        ),
        config=EvaluationCorpusRecipe(
            CurationRecipe(
                name="eval-identity",
                source=HfSource("test/identity", "0" * 40, ("rows.jsonl",), SourceFormat.JSONL),
                convert=convert_fixture,
                version="1",
                intended_use=IntendedUse.EVAL,
            ),
            EvaluationProtocol(
                benchmark="identity",
                version="1",
                operation="chat_generation",
                sampling=Sampling(temperature=0, top_p=1, top_k=None, max_tokens=10, stop=(), chat_template_kwargs={}),
                trials=TrialPolicy(count=1, seed=None),
                metrics=(Metric(name="accuracy", kind=MetricKind.BINARY, higher_is_better=True),),
                primary_metric="accuracy",
                summary=SummaryKind.MEAN,
                expected_population=1,
            ),
            chat_item,
        ),
        pipeline=prepare_evaluation,
    )


@pytest.fixture
def local_graph(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "artifacts"))
    runtime = CampaignRuntime()
    options = PipelineOptions(SourceProcessingMode.QUICK, runtime, inputs=InputOverrides(root=str(root)))
    client = LocalClient()
    try:
        with (
            set_current_client(client),
            ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "chunks")) as context,
            runtime.activate(context),
        ):
            yield root, options
    finally:
        client.shutdown()


def test_evaluation_artifact_cache_distinguishes_source_preparation(local_graph):
    root, options = local_graph
    (root / "rows.jsonl").write_text(json.dumps({"prompt": "Name a color"}) + "\n")
    source = with_license(fixture_source())
    dataset = source.config
    assert dataset is not None
    outputs = []
    for prefix in ("First: ", "Second: "):
        prepared = replace(dataset.recipe.source, decode=partial(decode_prefix, prefix=prefix))
        configured = replace(source, config=replace(dataset, recipe=replace(dataset.recipe, source=prepared)))
        artifact = run(prepare_evaluation(with_license(configured), options), max_concurrent=1)[0]
        outputs.append(next(evaluation_cases(artifact.path)).task.context.events[0].content)
    assert outputs == ["First: Name a color", "Second: Name a color"]


def test_python_evaluation_artifact_cache_separates_operation_models_and_options(local_graph):
    root, options = local_graph
    source = next(source for source in python_sources() if source.name == "evalchemy-humaneval")
    dataset = source.config
    assert dataset is not None
    file = root / dataset.files[0]
    file.parent.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "task_id": "HumanEval/0",
                    "prompt": "def two():\n",
                    "canonical_solution": "    return 2\n",
                    "test": "def check(candidate):\n    assert candidate() == 2\n",
                    "entry_point": "two",
                }
            ]
        ),
        file,
    )
    # Publication packages the grader without running it, so no image or lock build is needed.
    recipe = replace(dataset.recipe, grader=Environment(image="fixture@sha256:" + "0" * 64))
    content_first = ChatGeneration(response_selection="final_or_complete_reasoning")
    operations = (
        TextGeneration(),
        ChatGeneration(),
        content_first,
        ChatGeneration.model_validate_json(content_first.model_dump_json()),
    )
    published = []
    for operation in operations:
        configured = replace(
            source,
            config=replace(
                dataset,
                recipe=recipe,
                protocol=dataset.protocol.model_copy(update={"expected_population": 1, "operation": operation.kind}),
                item_builder=partial(python_item, generation=operation),
            ),
        )
        artifact = run(prepare_evaluation(with_license(configured), options), max_concurrent=1)[0]
        published.append((artifact.path, next(evaluation_cases(artifact.path)).item.operation))
    assert len({path for path, _ in published}) == 3
    assert published[-1] == published[-2]


def test_evaluation_input_change_during_conversion_withdraws_the_release_marker(local_graph):
    root, options = local_graph
    path = root / "rows.jsonl"
    path.write_text(
        json.dumps({"prompt": "Name a color", "mutate_path": str(path), "mutation_marker": str(root / "mutated")}) + "\n"
    )
    original = path.read_bytes()
    source = with_license(fixture_source())
    dataset = source.config
    assert dataset is not None
    source = replace(source, config=replace(dataset, recipe=replace(dataset.recipe, convert=convert_mutating_fixture)))
    step = prepare_evaluation(source, options)
    with pytest.raises(RuntimeError):
        run(step, max_concurrent=1)
    assert not (Path(step.path()) / MANIFEST_FILENAME).exists()
    path.write_bytes(original)
    with pytest.raises(RuntimeError):
        run(step, max_concurrent=1)
    retry = prepare_evaluation(
        replace(source, config=replace(dataset, recipe=replace(source.config.recipe, version="2"))), options
    )
    artifact = run(retry, max_concurrent=1)[0]
    assert artifact.path != step.path()
    assert len(list(evaluation_cases(artifact.path))) == 1


def test_remote_quick_wrapper_does_not_reuse_corpora_after_protocol_or_item_builder_changes(local_graph):
    root, options = local_graph
    (root / "rows.jsonl").write_text(json.dumps({"prompt": "Name a color"}) + "\n")
    source = with_license(fixture_source())
    dataset = source.config
    assert dataset is not None
    changed = replace(
        dataset,
        protocol=dataset.protocol.model_copy(
            update={"sampling": dataset.protocol.sampling.model_copy(update={"max_tokens": 7})}
        ),
    )
    versions = (dataset, changed, replace(changed, item_builder=grouped_item))
    published = []
    for version in versions:
        configured = replace(source, config=version)
        # Remote QUICK uses this wrapper; run the same ArtifactSteps in the local cache.
        steps = _conversion_steps({source.name: configured}, options)
        artifact = run(steps[source.name], max_concurrent=1)[0]
        protocol, _ = evaluation_protocol(artifact.path)
        case = next(evaluation_cases(artifact.path))
        published.append((protocol.sampling.max_tokens, case.item.groups))
    assert published == [(10, {}), (7, {}), (7, {"panel": "changed"})]
