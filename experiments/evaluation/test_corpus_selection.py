# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise runtime eligibility and raw ledgers against real published benchmark corpora."""

import copy
import json
import re
from functools import partial
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.eval import ARCHIVE_SAMPLES_TABLE, sample_from_archive_row
from finestore.reader import ReadView
from fray.local_backend import LocalClient
from marin.rollouts.evaluation import EvaluationRunConfig, ModelIdentity, run_evaluation
from rolloutengine.models import ModelRequest, ModelTurn, RolloutLimits, TokenUsage
from shellbox.context import ShellboxContext
from shellbox.machine import CommandSemantics, PackageSpec
from taskcompendium.evaluation.corpus import EvaluationCorpus
from taskcompendium.evaluation.selection import SELECTIONS_TABLE, select_cases
from taskcompendium.evaluation.spec import (
    ContextPolicy,
    EvaluationProtocol,
    Metric,
    MetricKind,
    OperationKind,
    Sampling,
    SummaryKind,
    TrialPolicy,
)
from taskcompendium.grader import verifyit_package
from taskcompendium.importers.evalchemy.long_context import (
    convert_graphwalks,
    convert_mrcr,
    decode_mrcr,
    graphwalks_item,
    mrcr_item,
    read_mrcr,
)
from taskcompendium.models import EnvironmentRequirements
from taskcompendium.pipeline.evaluation import publish_evaluation_corpus
from taskcompendium.pipeline.inputs import ConversionContext, SourceFiles, SourceFormat
from taskcompendium.pipeline.models import IntendedUse, SourceRecipe
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast
from verifyit.spec import ExactSpec
from zephyr.context import ZephyrContext

from experiments.evaluation.benchmarks.long_context import (
    GRAPHWALKS_COHORT,
    GRAPHWALKS_CONTEXT_POLICY,
    MRCR_COHORT,
    MRCR_MAX_OUTPUT_TOKENS,
    mrcr_source,
)


class WordTokenizer:
    """A deterministic model-tokenizer boundary, deliberately different from official o200k counts."""

    def __init__(self):
        self.chat_calls: list[dict[str, Any]] = []

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return [0] * len(text.split())

    def apply_chat_template(
        self,
        conversation: list[dict[str, Any]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_dict: bool = False,
        **kwargs: Any,
    ) -> list[int]:
        self.chat_calls.append(
            {
                "messages": copy.deepcopy(conversation),
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "kwargs": kwargs,
            }
        )
        content = sum(
            len(message["content"].split()) * (3 if message["content"].startswith("costly ") else 1)
            for message in conversation
        )
        return [0] * (content + 2 * len(conversation) + int(add_generation_prompt))


def mrcr_row(index: int, needles: int, words: int, *, costly: bool = False) -> dict:
    content = ("costly " if costly else "") + "word " * words
    nonce = f"nonce-{index}"
    return {
        "prompt": json.dumps(
            [
                {"role": "user", "content": content},
                {"role": "assistant", "content": "prior answer"},
                {"role": "user", "content": f"Repeat {nonce}."},
            ]
        ),
        "answer": nonce + "target",
        "random_string_to_prepend": nonce,
        "n_needles": needles,
    }


def graph_row(prompt: str, nodes: tuple[str, ...], kind: str = "bfs") -> dict:
    return {"prompt": prompt, "prompt_chars": len(prompt), "answer_nodes": list(nodes), "problem_type": kind}


def selection_task(row, context, *, convert):
    task = convert(row, context)
    expected = row.data.get("answer")
    if expected is None:
        expected = "Final Answer: [" + ", ".join(row.data["answer_nodes"]) + "]"
    # Selection and ledger tests use a shared comparison without a grading machine.
    return task.model_copy(update={"grader": verifyit_package(ExactSpec(expected=(expected,))).grader})


def publish_fixture(tmp_path: Path, benchmark: str, rows: list[dict], *, context_window: int | None = None):
    if benchmark == "MRCR":
        converter, item_builder, reader = convert_mrcr, mrcr_item, read_mrcr
        cohort = MRCR_COHORT
        context_policy = ContextPolicy()
        context_window = min(context_window or 73728, 73728)
        metric_name, max_tokens, enable_thinking = "accuracy", 4096, False
    elif benchmark == "GraphWalks":
        converter, item_builder, reader = convert_graphwalks, graphwalks_item, None
        cohort = GRAPHWALKS_COHORT
        context_policy = GRAPHWALKS_CONTEXT_POLICY
        metric_name, max_tokens, enable_thinking = "f1", 131072, True
    else:
        raise ValueError(f"Unknown selection fixture benchmark: {benchmark}")
    tmp_path = tmp_path / benchmark
    root = tmp_path / "input"
    root.mkdir(parents=True)
    filename = "rows.parquet"
    pq.write_table(pa.Table.from_pylist(rows), root / filename)
    output = str(tmp_path / "published")
    protocol = EvaluationProtocol(
        benchmark=benchmark,
        version="2026.11.02",
        operation=OperationKind.CHAT_GENERATION,
        sampling=Sampling(
            temperature=0,
            top_p=None,
            top_k=None,
            max_tokens=max_tokens,
            stop=(),
            chat_template_kwargs={"enable_thinking": enable_thinking},
        ),
        trials=TrialPolicy(count=1, seed=None),
        metrics=(Metric(name=metric_name, kind=MetricKind.CONTINUOUS, higher_is_better=True),),
        primary_metric=metric_name,
        summary=SummaryKind.MEAN,
        context_window=context_window,
        cohort=cohort,
        context_policy=context_policy,
    )
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        package_spec=PackageSpec(pypi_packages=("tomli-w==1.2.0",)),
    )
    recipe = SourceRecipe(
        name="selection-" + benchmark.lower(),
        version="2026.11.02",
        source=SourceFiles(benchmark, "fixture", (filename,), SourceFormat.PARQUET, read=reader),
        convert=partial(selection_task, convert=converter),
        rubric=None,
        controls=None,
        intended_use=IntendedUse.EVAL,
        grader_environment=environment,
        resource_budget_bytes=64 * 1024 * 1024,
    )
    client = LocalClient()
    try:
        with ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "chunks")) as context:
            publish_evaluation_corpus(
                recipe,
                protocol,
                item_builder,
                context,
                str(root),
                output,
            )
    finally:
        client.shutdown()
    return output, protocol, filename


@pytest.fixture
def interleaved_mrcr(tmp_path):
    rows = [
        mrcr_row(0, 2, 4100, costly=True),
        mrcr_row(1, 2, 4100),
        mrcr_row(2, 2, 9000),
        mrcr_row(3, 4, 4100),
        mrcr_row(4, 4, 9000),
        mrcr_row(5, 8, 4100),
        mrcr_row(6, 8, 9000),
        mrcr_row(7, 2, 17000),
        mrcr_row(8, 2, 10),
    ]
    return (*publish_fixture(tmp_path, "MRCR", rows), rows)


@pytest.fixture
def refill_mrcr(tmp_path):
    rows = [mrcr_row(0, 2, 4100, costly=True), mrcr_row(1, 2, 4100), mrcr_row(2, 4, 4100), mrcr_row(3, 8, 4100)]
    return (*publish_fixture(tmp_path, "MRCR", rows), rows)


@pytest.fixture
def graph_corpus(tmp_path):
    rows = [
        graph_row("word " * 2000, ("a", "b")),
        graph_row("gold exceeds output cap", ("node",) * 100),
        graph_row("longwordwith16chars " * 1000, ("a", "b")),
        graph_row("empty graph", (), "parents"),
        graph_row("word " * 3000, ("a", "b")),
    ]
    return (*publish_fixture(tmp_path, "GraphWalks", rows), rows)


def test_mrcr_selects_interleaved_cohort_and_preserves_history_and_safe_output_cap(interleaved_mrcr):
    root, protocol, filename, rows = interleaved_mrcr
    tokenizer = WordTokenizer()
    decisions = list(
        select_cases(
            EvaluationCorpus(root),
            protocol,
            dataset_id="mrcr-fixture",
            context_window=16384,
            max_tokens=4096,
            limit=4,
            tokenizer=tokenizer,
        )
    )
    selected = {decision.record.source_row: decision for decision in decisions if decision.case is not None}
    assert {row: decision.record.rank for row, decision in selected.items()} == {
        f"{filename}:0": 0,
        f"{filename}:3": 1,
        f"{filename}:5": 2,
        f"{filename}:2": 3,
    }
    assert selected[f"{filename}:0"].record.max_tokens == 4006
    assert selected[f"{filename}:0"].record.prompt_tokens == 12314
    assert [
        (decision.record.source_ordinal, decision.record.reason) for decision in decisions if decision.case is None
    ] == [
        (1, "source_limit"),
        (4, "source_limit"),
        (6, "source_limit"),
        (7, "group_filter"),
        (8, "group_filter"),
    ]
    assert len(decisions) == len(rows)
    expected = json.loads(rows[0]["prompt"])
    expected[1]["reasoning_content"] = ""
    assert any(call["messages"] == expected for call in tokenizer.chat_calls)
    assert all(call["kwargs"] == {"enable_thinking": False} for call in tokenizer.chat_calls)
    assert all(call["tokenize"] and call["add_generation_prompt"] for call in tokenizer.chat_calls)


@pytest.mark.parametrize("limit", [None, 2])
def test_mrcr_records_every_exclusion_when_no_official_bin_fits(interleaved_mrcr, limit):
    root, protocol, filename, rows = interleaved_mrcr
    decisions = list(
        select_cases(
            EvaluationCorpus(root),
            protocol,
            dataset_id="too-small",
            context_window=4096,
            max_tokens=1024,
            limit=limit,
            tokenizer=WordTokenizer(),
        )
    )
    assert [decision.record.source_row for decision in decisions] == [f"{filename}:{i}" for i in range(len(rows))]
    assert all(decision.case is None and decision.record.reason == "group_filter" for decision in decisions)


def test_mrcr_refills_cohort_after_served_context_exclusion(refill_mrcr):
    root, protocol, filename, _rows = refill_mrcr
    decisions = list(
        select_cases(
            EvaluationCorpus(root),
            protocol,
            dataset_id="mrcr-refill",
            context_window=8192,
            max_tokens=4096,
            limit=2,
            tokenizer=WordTokenizer(),
        )
    )
    selected = {decision.record.source_row: decision.record.rank for decision in decisions if decision.case is not None}
    assert selected == {f"{filename}:2": 1, f"{filename}:3": 2}
    assert {
        decision.record.source_ordinal: decision.record.reason for decision in decisions if decision.case is None
    } == {
        0: "context_window",
        1: "source_limit",
    }


@pytest.mark.parametrize("served_window,effective_window,budget", [(20000, 10000, 4096), (8192, 8192, 4017)])
def test_protocol_context_cap_precedes_bin_selection_and_per_prompt_budget(
    tmp_path,
    served_window,
    effective_window,
    budget,
):
    rows = [
        mrcr_row(0, 2, 4100),
        mrcr_row(1, 4, 4100),
        mrcr_row(2, 8, 4100),
        mrcr_row(3, 2, 9000),
        mrcr_row(4, 4, 9000),
        mrcr_row(5, 8, 9000),
    ]
    root, protocol, filename = publish_fixture(tmp_path, "MRCR", rows, context_window=10000)
    decisions = list(
        select_cases(
            EvaluationCorpus(root),
            protocol,
            dataset_id="capped",
            context_window=served_window,
            max_tokens=4096,
            limit=3,
            tokenizer=WordTokenizer(),
        )
    )
    assert [
        (decision.record.source_row, decision.record.max_tokens) for decision in decisions if decision.case is not None
    ] == [
        (f"{filename}:0", budget),
        (f"{filename}:1", budget),
        (f"{filename}:2", budget),
    ]
    assert all(decision.record.context_window == effective_window for decision in decisions)
    assert [decision.record.reason for decision in decisions[3:]] == ["group_filter"] * 3


def test_graphwalks_filters_before_limit_and_retains_reference_dependent_budgets(graph_corpus):
    root, protocol, filename, rows = graph_corpus
    tokenizer = WordTokenizer()
    decisions = list(
        select_cases(
            EvaluationCorpus(root),
            protocol,
            dataset_id="graphs",
            context_window=10000,
            max_tokens=8300,
            limit=2,
            tokenizer=tokenizer,
        )
    )
    assert [
        (decision.record.source_ordinal, decision.record.reason) for decision in decisions if decision.case is None
    ] == [
        (0, "context_window"),
        (1, "output_cap"),
        (4, "source_limit"),
    ]
    assert [
        (decision.record.source_row, decision.record.rank, decision.record.max_tokens)
        for decision in decisions
        if decision.case is not None
    ] == [
        (f"{filename}:2", 0, 8200),
        (f"{filename}:3", 1, 8198),
    ]
    after_limit = decisions[4].record
    assert after_limit.status == "uninspected"
    assert (after_limit.prompt_tokens, after_limit.reference_tokens, after_limit.max_tokens) == (None, None, None)
    assert any(call["messages"] == [{"role": "user", "content": rows[2]["prompt"]}] for call in tokenizer.chat_calls)
    assert all(call["kwargs"] == {"enable_thinking": True} for call in tokenizer.chat_calls)


def test_graphwalks_counts_huggingface_chat_tokens_before_admitting_a_prompt(graph_corpus):
    backend = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        chat_template="{% for message in messages %}{{ message['content'] }} {% endfor %}",
    )
    root, protocol, _, _ = graph_corpus
    decisions = list(
        select_cases(
            EvaluationCorpus(root),
            protocol,
            dataset_id="huggingface-graphs",
            context_window=10000,
            max_tokens=8300,
            limit=None,
            tokenizer=tokenizer,
        )
    )
    assert [decision.record.source_ordinal for decision in decisions if decision.case is not None] == [2, 3]
    assert decisions[0].record.prompt_tokens == 2000
    assert decisions[0].record.reason == "context_window"
    assert decisions[4].record.reason == "context_prefix"


@pytest.mark.asyncio
async def test_driver_archives_full_selection_ledger_and_sends_full_prompts(refill_mrcr, graph_corpus, tmp_path):
    mrcr_root, _mrcr_protocol, mrcr_file, mrcr_rows = refill_mrcr
    graph_root, _graph_protocol, graph_file, graph_rows = graph_corpus
    requests = []

    async def model(request: ModelRequest) -> ModelTurn:
        requests.append(request)
        content = request.messages[-1]["content"]
        if match := re.search(r"nonce-\d+", content):
            answer = match.group(0) + "target"
        else:
            answer = "Final Answer: []" if content == "empty graph" else "Final Answer: [a, b]"
        return ModelTurn(
            message={"role": "assistant", "content": answer},
            prompt_token_ids=(),
            response_token_ids=(),
            logprobs=None,
            stop_reason="stop",
            text=answer,
            usage=TokenUsage(10, 2),
            # Graders see only the final answer, so separate reasoning cannot displace MRCR's nonce.
            metadata={"reasoning": "Let me find the requested message."},
        )

    config = EvaluationRunConfig(
        model=ModelIdentity(
            name="word-model",
            revision="model-commit",
            tokenizer="word-tokenizer",
            tokenizer_revision="tokenizer-commit",
            context_window=10000,
            serving={"backend": "fake"},
        ),
        max_tokens=8300,
        concurrency=2,
        source_limit=2,
        limits=RolloutLimits(
            max_turns=1,
            max_total_tokens=None,
            model_turn_timeout=10,
            tool_turn_timeout=10,
            total_turn_timeout=20,
            attempt_timeout=30,
            verifier_timeout=10,
            cleanup_timeout=10,
        ),
    )
    output = str(tmp_path / "results")
    await run_evaluation(
        (mrcr_root, graph_root), output, config, model, machines=ShellboxContext(), tokenizer=WordTokenizer()
    )
    reader = ReadView(output)
    ledger = list(reader.iter_rows(SELECTIONS_TABLE))
    assert len(ledger) == len(mrcr_rows) + len(graph_rows)
    selected = [row for row in ledger if row["status"] == "selected"]
    assert {(row["source_row"], row["rank"]) for row in selected} == {
        (f"{mrcr_file}:2", 1),
        (f"{mrcr_file}:3", 2),
        (f"{graph_file}:2", 0),
        (f"{graph_file}:3", 1),
    }
    assert {row["dataset"] for row in selected} == {row["dataset"] for row in ledger}
    assert sum(row["status"] == "uninspected" for row in ledger) == 1
    assert len(requests) == 4
    graph_requests = [request for request in requests if len(request.messages) == 1]
    assert {(request.messages[0]["content"], request.options["max_tokens"]) for request in graph_requests} == {
        (graph_rows[2]["prompt"], 8200),
        (graph_rows[3]["prompt"], 8198),
    }
    mrcr_requests = [request for request in requests if len(request.messages) > 1]
    expected_messages = []
    for index in (2, 3):
        messages = json.loads(mrcr_rows[index]["prompt"])
        messages[1]["reasoning_content"] = ""
        expected_messages.append(messages)
    assert all(list(request.messages) in expected_messages for request in mrcr_requests)
    samples = [sample_from_archive_row(row) for row in reader.iter_rows(ARCHIVE_SAMPLES_TABLE)]
    assert len(samples) == 4
    assert all(sample.metrics.get("accuracy", sample.metrics.get("f1")) == 1 for sample in samples)


def test_mrcr_source_filters_prompts_exceeding_window() -> None:
    """MRCR variants keep prompts within max_context - max_tokens and drop too-long prompts."""
    max_context = 32704
    source = mrcr_source(name="MRCR-32k", max_context=max_context)
    recipe = source.config.recipe
    select = recipe.source.select
    assert select is not None
    assert f"window{max_context}" in recipe.version

    context = ConversionContext({}, None)
    budget = max_context - MRCR_MAX_OUTPUT_TOKENS
    fitting = decode_mrcr(mrcr_row(0, 2, 100))
    assert fitting["official_prompt_tokens"] <= budget
    assert select(fitting, context) is True

    too_long = {**fitting, "official_prompt_tokens": budget + 1}
    assert select(too_long, context) is False

    at_boundary = {**fitting, "official_prompt_tokens": budget}
    assert select(at_boundary, context) is True

    # Raw prompt fallback (when official_prompt_tokens is absent) still drops an oversized prompt.
    raw_too_long = mrcr_row(1, 2, budget + 500)
    assert select(raw_too_long, context) is False
