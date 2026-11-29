# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise staged few-shot inputs through native publication and duplicate source identities."""

import json
from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from evalrecords.records import PromptFormat
from finestore.rl.curation import CurationCatalog
from fray.local_backend import LocalClient
from shellbox.machine import PackageSpec
from taskcompendium.evaluation.corpus import evaluation_cases, evaluation_protocol
from taskcompendium.evaluation.selection import select_cases
from taskcompendium.importers.evalchemy.scorers.fewshot import score
from taskcompendium.models import CommandSemantics, EnvironmentRequirements
from taskcompendium.pipeline.evaluation import publish_evaluation_corpus
from taskcompendium.pipeline.inputs import SourceFiles, SourceFormat
from taskcompendium.runtime.resources import resource_bytes
from zephyr.context import ZephyrContext

from experiments.evaluation.catalog import evaluation_benchmarks
from experiments.evaluation.curated import load_evaluations
from experiments.post_training.task_curation.campaign import CampaignStatus, SourceOutcome, write_campaign_report
from experiments.post_training.task_curation.catalog_snapshot import publish_catalog
from experiments.post_training.task_curation.pipeline import source_recipe


@pytest.mark.parametrize(
    "benchmark,shots,form",
    [
        ("mmlu", 5, None),
        ("arc-easy", 0, None),
        ("arc-easy", 10, None),
        *(("gsm8k", shots, form) for shots in (0, 5) for form in PromptFormat),
    ],
)
def test_publication_compiles_selected_fewshots_and_retains_duplicate_rows(tmp_path, benchmark, shots, form):
    selection = tmp_path / "eval.yaml"
    format_line = f"    prompt_format: {form.value}\n" if form is not None else ""
    selection.write_text(
        f"evaluations:\n  selected:\n    benchmark: {benchmark}\n    num_fewshot: {shots}\n{format_line}"
    )
    (selected,) = load_evaluations(selection)
    source = evaluation_benchmarks()[selected.benchmark].resolve(selected.protocol, selected.num_fewshot, form)[0]
    dataset = source.config
    assert dataset is not None
    document = {
        "question": "Which integer is even?",
        "subject": "abstract_algebra",
        "choices": (
            ["1", "2", "3", "5"]
            if benchmark == "mmlu"
            else {"text": ["1", "2", "3", "5"], "label": ["A", "B", "C", "D"]}
        ),
        "answer": 1,
        "answerKey": "B",
    }
    if benchmark == "gsm8k":
        document = {"question": "Which integer is even?", "answer": "Two is even.\n#### 2"}
    source_root = tmp_path / "source"
    fewshot_root = tmp_path / "fewshot"
    output = tmp_path / "output"
    primary = source_root / dataset.recipe.files[0]
    primary.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([document] * 2), primary)
    if shots:
        pool = fewshot_root / dataset.recipe.inputs["fewshot"].files[0]
        pool.parent.mkdir(parents=True)
        pq.write_table(
            pa.Table.from_pylist([{**document, "question": f"AUXILIARY_SENTINEL {i}"} for i in range(shots + 1)]),
            pool,
        )
    grader = (
        EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            package_spec=PackageSpec(pypi_packages=dataset.recipe.grader.requirements),
        )
        if dataset.recipe.grader is not None
        else None
    )
    recipe = source_recipe(dataset.recipe, {"fewshot": str(fewshot_root)} if shots else {}, grader)
    protocol = dataset.protocol.model_copy(update={"expected_population": 2})
    client = LocalClient()
    try:
        with ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "chunks")) as context:
            manifest = publish_evaluation_corpus(
                recipe,
                protocol,
                dataset.item_builder,
                context,
                str(source_root),
                str(output),
                protocol_name=dataset.protocol_name,
            )
    finally:
        client.shutdown()
    cases = list(evaluation_cases(str(output)))
    published_protocol, _ = evaluation_protocol(str(output))
    assert published_protocol.num_fewshot == shots
    assert manifest.rows == 2
    assert [case.item.source_ordinal for case in cases] == [0, 1]
    assert cases[0].task.id != cases[1].task.id
    for case in cases:
        operation = case.item.operation
        context = operation.requests[0].context if benchmark != "gsm8k" else case.task.context.events[0].content
        if benchmark == "gsm8k":
            assert operation.kind.value == ("chat_generation" if form is PromptFormat.CHAT else "text_generation")
        assert context.count("AUXILIARY_SENTINEL") == shots
        assert document["question"].strip() in context
    catalog_root = str(tmp_path / "catalog")
    declared = replace(source, info=replace(source.info, count=2), config=replace(dataset, protocol=protocol))
    write_campaign_report(
        str(tmp_path / "campaign.json"),
        CampaignStatus.COMPLETED,
        mode="quick",
        outcomes=[SourceOutcome(declared.name, str(output), "completed", pipeline_key="fixture")],
        run_id="published-eval",
        started_at="2026-11-05T00:00:00+00:00",
        source_ids={declared.name: declared.info.id},
        execution={},
        catalog_root=catalog_root,
    )
    snapshot = publish_catalog(catalog_root, "published-eval", [declared])
    (published,) = CurationCatalog(catalog_root).sources(snapshot.snapshot_id)
    assert published.curation is not None
    assert published.curation.status == "completed"
    assert published.curation.processed_rows == 2
    assert published.curation.raw_population_count == 2
    assert published.declaration.type == "eval"


def _published_gsm8k_chat_case(tmp_path, protocol_name):
    selection = tmp_path / "eval.yaml"
    selection.write_text(
        f"evaluations:\n  selected:\n    benchmark: gsm8k\n    protocol: {protocol_name}\n    num_fewshot: 8\n"
    )
    (selected,) = load_evaluations(selection)
    (source,) = evaluation_benchmarks()[selected.benchmark].resolve(
        selected.protocol, selected.num_fewshot, model_format=PromptFormat.CHAT
    )
    dataset = source.config
    assert dataset is not None
    source_root = tmp_path / "source"
    primary = source_root / dataset.recipe.files[0]
    primary.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([{"question": "Which integer is even?", "answer": "Two.\n#### 2"}]), primary)
    recipe = source_recipe(
        dataset.recipe,
        {},
        EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            package_spec=PackageSpec(pypi_packages=dataset.recipe.grader.requirements),
        ),
    )
    protocol = dataset.protocol.model_copy(update={"expected_population": 1})
    output = str(tmp_path / "output")
    client = LocalClient()
    try:
        with ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "chunks")) as context:
            publish_evaluation_corpus(
                recipe, protocol, dataset.item_builder, context, str(source_root), output, protocol_name=protocol_name
            )
    finally:
        client.shutdown()
    (case,) = evaluation_cases(output)
    published, _ = evaluation_protocol(output)
    assert published.operation.value == "chat_generation"
    assert published.sampling is not None and published.sampling.stop == ()
    assert published.sampling.chat_template_kwargs == {}
    assert case.item.operation.response_selection == "final_only"
    assert [event.role for event in case.task.context.events] == ["user", "assistant"] * 8 + ["user"]
    (config,) = [json.loads(resource_bytes(item)) for item in case.task.resources.verifier if item.path == "config.json"]
    return case, published, config


def test_gsm8k_cot_chat_sends_demonstrations_as_turns_and_grades_the_reply(tmp_path):
    case, _, config = _published_gsm8k_chat_case(tmp_path, "cot-chat")
    events = case.task.context.events
    assert events[0].content == (
        "Q: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
        "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\nA:"
    )
    assert events[1].content == (
        "There are 15 trees originally. Then there were 21 trees after some more were planted. "
        "So there must have been 21 - 15 = 6. The answer is 6."
    )
    assert events[-1].content == "Q: Which integer is even?\nA:"
    assert score("gsm8k_cot", config, "Two is even. The answer is 2.").detail["metrics"] == {
        "exact_match,flexible-extract": 1.0,
        "exact_match,strict-match": 1.0,
    }


def test_gsm8k_cot_llama_sends_lm_eval_chat_turns_and_grades_strict_match(tmp_path):
    case, published, config = _published_gsm8k_chat_case(tmp_path, "cot-llama")
    events = case.task.context.events
    # lm-eval gsm8k-cot-llama.yaml doc_to_text and the first fewshot target, rendered without a target delimiter.
    assert events[0].content == (
        "Given the following problem, reason and give a final answer to the problem.\n"
        "Problem: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
        "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
        'Your response should end with "The final answer is [answer]" where [answer] is the response to the problem.\n'
    )
    assert events[1].content == (
        "There are 15 trees originally. Then there were 21 trees after some more were planted. "
        "So there must have been 21 - 15 = 6. The final answer is 6"
    )
    assert events[15].content.endswith("23 - 15 is 8. The final answer is 8")
    assert events[-1].content.startswith(
        "Given the following problem, reason and give a final answer to the problem.\nProblem: Which integer is even?\n"
    )
    assert published.primary_metric == "exact_match,strict-match"
    assert score("gsm8k_cot_llama", config, "Two is even. The final answer is 2").detail["metrics"] == {
        "exact_match,strict-match": 1.0,
        "exact_match,flexible-extract": 1.0,
    }


@pytest.mark.parametrize("benchmark", ["humanevalplus", "mbppplus", "ifbench"])
@pytest.mark.parametrize("run_cap", [4096, 768])
def test_generation_selection_preserves_context_derived_or_explicit_budget(tmp_path, benchmark, run_cap):
    (source,) = evaluation_benchmarks()[benchmark].resolve()
    dataset = source.config
    assert dataset is not None
    row = (
        {"prompt": "Write a short answer.", "instruction_id_list": [], "kwargs": []}
        if benchmark == "ifbench"
        else {"prompt": "def answer():\n    pass", "evaluation_prompt": "Write a function returning 42."}
    )
    inputs = tmp_path / "source"
    inputs.mkdir()
    (inputs / "row.jsonl").write_text(json.dumps(row) + "\n")
    recipe = replace(
        source_recipe(
            dataset.recipe,
            {},
            EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                package_spec=PackageSpec(pypi_packages=dataset.recipe.grader.requirements),
            ),
        ),
        source=SourceFiles("budget-regression", "1", ("row.jsonl",), SourceFormat.JSONL),
    )
    protocol = dataset.protocol.model_copy(update={"expected_population": 1})
    root = str(tmp_path / "published")
    client = LocalClient()
    try:
        with ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "chunks")) as context:
            publish_evaluation_corpus(recipe, protocol, dataset.item_builder, context, str(inputs), root)
    finally:
        client.shutdown()
    (decision,) = select_cases(
        root,
        protocol,
        dataset_id="budget-regression",
        context_window=16384,
        max_tokens=run_cap,
        limit=None,
        tokenizer=None,
    )
    assert decision.case is not None
    assert decision.record.max_tokens == run_cap
