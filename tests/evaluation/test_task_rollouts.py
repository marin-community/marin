# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import math
import os
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from evalrecords.records import (
    CuratedRef,
    CuratedSettings,
    EvalRef,
    EvalRunRecord,
    EvalTaskRef,
    HardwareRef,
    JudgeIdentity,
    ModelRef,
    Provenance,
    RunStatus,
    TaskEvidence,
)
from evalrecords.rollout_attempts import ATTEMPTS_TABLE, RUN_OBJECT
from evalrecords.rollout_results import score_curated_record, terminal_attempts
from finestore.eval import ARCHIVE_SAMPLES_TABLE, sample_from_archive_row
from finestore.layout import RESERVED_COLUMNS
from finestore.reader import ReadView
from finestore.store import DataStore
from fray.local_backend import LocalClient
from marin.evaluation import task_worker
from marin.rollouts import evaluation
from marin.rollouts.evaluation import (
    RESPONSE_SOURCES,
    REUSED_FROM_RUN,
    EvaluationInfrastructureError,
    EvaluationRunConfig,
    ModelIdentity,
    RepeatedAttemptError,
    episode_turn,
    generation_turn,
    grader_runtime,
    grading_limits,
    run_identity,
)
from rolloutengine.agents.environment import ExecResult
from rolloutengine.agents.pi.agent import AgentKilledBySignalError
from rolloutengine.agents.terminus.tmux_session import TmuxCommandError
from rolloutengine.chat import ChatModel
from rolloutengine.completion import CompletionModel
from rolloutengine.harness.core import UnsupportedTask
from rolloutengine.harness.external import AgentHarness
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.likelihood import LikelihoodScore, VllmLikelihood
from rolloutengine.models import ModelRequest, ModelTurn, Prompt, RolloutLimits, TokenUsage
from rolloutengine.test_support import machine_runtime
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.context import ShellboxContext
from shellbox.deployment import ShellboxConfig
from shellbox.machine import (
    Backend,
    Command,
    CommandOutputLost,
    CommandSemantics,
    ExitReason,
    MachineDiskFull,
    MachineSpec,
    MachineTerminated,
    NetworkPolicy,
    PackageSpec,
    Result,
)
from taskcompendium.convert.answers import answer_task, exact_answer_task, source_evidence
from taskcompendium.evaluation.corpus import chat_item, evaluation_cases, evaluation_protocol
from taskcompendium.evaluation.selection import SELECTIONS_TABLE
from taskcompendium.evaluation.spec import (
    AgentEpisode,
    ChatGeneration,
    ChatPromptVariant,
    ChoiceLikelihood,
    ContinuationLikelihood,
    EpisodeInputs,
    EpisodeLimits,
    EvaluationItem,
    EvaluationProtocol,
    LikelihoodContext,
    LikelihoodMetric,
    LikelihoodNormalization,
    LikelihoodRequest,
    Metric,
    MetricKind,
    MiniSweAgent,
    PiAgent,
    Sampling,
    ShellAgent,
    SummaryKind,
    TextGeneration,
    TrialPolicy,
)
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    ExitCodeReward,
    FileReward,
    GraderMachine,
    NoGrader,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.evaluation import publish_evaluation_corpus
from taskcompendium.pipeline.inputs import ConversionContext, SourceFiles, SourceFormat
from taskcompendium.pipeline.models import IntendedUse, RawRow, SourceRecipe
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import (
    EmptyOutputPolicy,
    ExactSpec,
    JudgeCompletionPolicy,
    JudgeSpec,
)
from zephyr.context import ZephyrContext

CORPUS_TRIAL_SEED = 7


def convert(row: RawRow, _context: ConversionContext):
    task = exact_answer_task(row, prompt=row.data["question"], answers=("red",), ignore_case=False)
    return task.model_copy(update={"tags": ("eval",)})


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["stop", "length", "tool_calls"])
async def test_provider_response_preserves_failures_without_executing_tools(finish_reason):
    requests = []
    message = {
        "role": "assistant",
        "content": "FINAL: 2",
        "reasoning_content": "reasoning",
        "refusal": "provider refused",
        "tool_calls": [{"id": "call", "type": "function", "function": {"name": "unexpected", "arguments": "{}"}}],
    }

    async def handle(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "response",
                "object": "chat.completion",
                "created": 0,
                "model": "fixture",
                "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
            },
        )

    prompt = ({"role": "system", "content": "frozen system"}, {"role": "user", "content": "frozen question"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        async with openai.AsyncOpenAI(base_url="http://fixture/v1", api_key="fixture", http_client=http) as client:
            turn = await generation_turn(
                ModelRequest(prompt, {"extra_body": {"tool_choice": "auto"}}),
                model=ChatModel(client, "fixture", 16),
                operation=ChatGeneration(response_selection="provider_response"),
            )
    assert requests[0]["messages"] == list(prompt)
    assert requests[0]["tools"] is None
    assert requests[0]["tool_choice"] == "none"
    assert json.loads(turn.text) == {"message": message, "finish_reason": finish_reason}
    assert "tool_calls" not in turn.message
    assert turn.metadata["evaluation_raw_message"] == message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation,graded",
    [
        (ChatGeneration(response_selection="final_only"), "Answer"),
        # Text completions have no reasoning separator; a leading newline is the model's own output.
        (TextGeneration(), "\n\nAnswer"),
    ],
)
async def test_generation_turn_drops_reasoning_separator_only_for_chat(operation, graded):
    async def model(request):
        return ModelTurn(
            {"role": "assistant", "content": "\n\nAnswer"},
            prompt_token_ids=(),
            response_token_ids=(),
            logprobs=None,
            stop_reason="stop",
            text="\n\nAnswer",
            metadata={},
            usage=TokenUsage(1, 1),
        )

    prompt = ({"role": "user", "content": "question"},)
    turn = await generation_turn(ModelRequest(prompt, {}), model=model, operation=operation)
    assert turn.text == graded
    assert turn.metadata["evaluation_raw_message"]["content"] == "\n\nAnswer"


@pytest.fixture
def published_corpora(tmp_path):
    client = LocalClient()
    roots = []
    try:
        with ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "chunks")) as context:
            for benchmark in ("colors", "paints"):
                source = tmp_path / benchmark
                source.mkdir()
                (source / "rows.jsonl").write_text(
                    "".join(json.dumps({"question": f"{benchmark}/{index}"}) + "\n" for index in range(3))
                )
                recipe = SourceRecipe(
                    name=benchmark,
                    version="1",
                    source=SourceFiles(benchmark, "pinned", ("rows.jsonl",), SourceFormat.JSONL),
                    convert=convert,
                    rubric=None,
                    controls=None,
                    intended_use=IntendedUse.EVAL,
                )
                protocol = EvaluationProtocol(
                    benchmark=benchmark,
                    version="1",
                    operation="chat_generation",
                    sampling=Sampling(
                        temperature=0.7, top_p=1, top_k=None, max_tokens=8, stop=(), chat_template_kwargs={}
                    ),
                    trials=TrialPolicy(count=2, seed=CORPUS_TRIAL_SEED),
                    metrics=(Metric(name="accuracy", kind=MetricKind.BINARY, higher_is_better=True),),
                    primary_metric="accuracy",
                    summary=SummaryKind.MEAN,
                )
                output = tmp_path / (benchmark + "-published")
                publish_evaluation_corpus(
                    recipe,
                    protocol,
                    partial(chat_item, response_selection="final_only"),
                    context,
                    str(source),
                    str(output),
                )
                roots.append(str(output))
        return tuple(roots)
    finally:
        client.shutdown()


async def run_evaluation(datasets, output, config, model, *, factory=None, **kwargs):
    if factory is not None:
        config = config.model_copy(update={"deployment": ShellboxConfig(order=(factory.backend,))})
    machines = ShellboxContext(() if factory is None else (factory,))
    async with machines:
        return await evaluation.run_evaluation(datasets, output, config, model, machines=machines, **kwargs)


@pytest.fixture
def run_config():
    return EvaluationRunConfig(
        model=ModelIdentity(
            name="fixture",
            revision="model-commit",
            tokenizer="fixture",
            tokenizer_revision="tokenizer-commit",
            context_window=1024,
            serving={"backend": "fake"},
        ),
        max_tokens=16,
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


@pytest.mark.asyncio
async def test_unexpected_model_error_is_saved_and_propagates(tmp_path, published_corpora, run_config):
    async def model(_request):
        raise RuntimeError("model adapter bug") from ConnectionError("connection reset")

    output = str(tmp_path / "unexpected-error")
    with pytest.raises(ExceptionGroup) as failure:
        await run_evaluation(published_corpora, output, run_config, model)
    assert failure.value.subgroup(RuntimeError) is not None
    assert failure.value.subgroup(EvaluationInfrastructureError) is None
    reader = ReadView(output)
    failed = [row for row in reader.iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert failed
    assert all((row["retry"], row["outcome"]) == (0, "infra_error") for row in failed)
    failures = [json.loads(reader.read_blob(row["result_blob"]))["failure"] for row in failed]
    assert all(record["exception_type"] == "RuntimeError" for record in failures)
    assert all(record["cause_type"] == "ConnectionError" for record in failures)
    assert all(record["operation"] == "model" for record in failures)
    assert all(record["retry_disposition"] == "transient" for record in failures)


@pytest.mark.asyncio
async def test_malformed_model_tool_arguments_score_zero_without_cancelling_other_attempts(
    tmp_path, published_corpora, run_config
):
    malformed_arguments = '{"cmd": "oops'

    async def model(request):
        prompt = request.messages[-1]["content"]
        if prompt == "colors/0" and request.options["seed"] == CORPUS_TRIAL_SEED:
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call-1", "type": "function", "function": {"name": "bash", "arguments": malformed_arguments}}
                ],
            }
        else:
            message = {"role": "assistant", "content": "red"}
        return ModelTurn(message, (), (), None, "stop", usage=TokenUsage(3, 1))

    output = str(tmp_path / "results")
    await run_evaluation((published_corpora[0],), output, run_config, model)

    reader = ReadView(output)
    finished = [row for row in reader.iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert Counter(row["outcome"] for row in finished) == {"submission_failure": 1, "graded": 3}
    failed = next(row for row in finished if row["outcome"] == "submission_failure")
    assert failed["retry"] == 0
    raw = json.loads(reader.read_blob(failed["result_blob"]))
    assert raw["grade"]["reward"] == 0
    samples = list(reader.iter_rows(ARCHIVE_SAMPLES_TABLE))
    assert Counter(row["grading"]["score"] for row in samples) == {0.0: 1, 1.0: 3}
    assert (
        raw["conversations"][0]["steps"][0]["turn"]["message"]["tool_calls"][0]["function"]["arguments"]
        == malformed_arguments
    )


@pytest.mark.asyncio
async def test_attempts_larger_than_the_store_s_batch_limit_are_saved(
    tmp_path, published_corpora, run_config, monkeypatch
):
    open_store = evaluation.DataStore.open
    monkeypatch.setattr(evaluation.DataStore, "open", lambda root: open_store(root, max_buffer_bytes=64 * 1024))
    reply = "red " * 64 * 1024

    async def model(_request):
        return ModelTurn({"role": "assistant", "content": reply}, (), (), None, "stop", usage=TokenUsage(3, 1))

    output = str(tmp_path / "results")
    await run_evaluation(published_corpora, output, run_config, model)
    reader = ReadView(output)
    finished = [row for row in reader.iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert finished
    assert all(row["outcome"] == "graded" for row in finished)
    assert all(reply in reader.read_blob(row["result_blob"]).decode() for row in finished)


@pytest.mark.asyncio
@pytest.mark.parametrize("changed_setting", ["selection", "deployment", "turn_budget", "token_budget"])
async def test_driver_resume_rejects_different_scoring_settings(
    tmp_path, published_corpora, run_config, changed_setting
):
    async def model(_request):
        return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(3, 1))

    output = str(tmp_path / "results")
    await run_evaluation(published_corpora, output, run_config, model)
    updates = {
        "selection": {"source_limit": 1},
        "deployment": {"deployment": ShellboxConfig(order=(Backend.DOCKER,))},
        "turn_budget": {"limits": run_config.limits.model_copy(update={"max_turns": 2})},
        "token_budget": {"limits": run_config.limits.model_copy(update={"max_total_tokens": 128})},
    }
    with pytest.raises(ValueError, match="Resume requires"):
        await run_evaluation(
            published_corpora,
            output,
            run_config.model_copy(update=updates[changed_setting]),
            model,
        )


@pytest.mark.asyncio
async def test_driver_resumes_partial_archive_after_operational_settings_change(tmp_path, published_corpora, run_config):
    calls = 0
    recovered = False

    async def model(_request):
        nonlocal calls
        calls += 1
        if not recovered and calls > 1:
            raise RuntimeError("interrupted transport")
        return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(3, 1))

    output = str(tmp_path / "results")
    with pytest.raises(EvaluationInfrastructureError):
        await run_evaluation(published_corpora, output, run_config.model_copy(update={"concurrency": 1}), model)
    saved = list(ReadView(output).iter_rows(ARCHIVE_SAMPLES_TABLE))
    successful = [row for row in saved if row["grading"]["score"] == 1]
    assert len(successful) == 1
    completed = successful[0]
    recovered = True
    await run_evaluation(
        published_corpora,
        output,
        run_config.model_copy(
            update={
                "concurrency": 3,
                "task_evidence": TaskEvidence.REFERENCE,
                "limits": run_config.limits.model_copy(
                    update={"model_turn_timeout": 60, "total_turn_timeout": 60, "attempt_timeout": 90}
                ),
            }
        ),
        model,
    )
    samples = list(ReadView(output).iter_rows(ARCHIVE_SAMPLES_TABLE))
    assert sum(row["grading"]["score"] == 1 for row in samples) == 8
    assert sum((row["doc_id"], row["trial_id"]) == (completed["doc_id"], completed["trial_id"]) for row in samples) == 1
    assert calls == 15


def convert_ungraded(row: RawRow, _context: ConversionContext):
    task = exact_answer_task(row, prompt=row.data["question"], answers=("red",), ignore_case=False)
    return task.model_copy(update={"grader": NoGrader(reason="Graded in a later pass"), "tags": ("eval",)})


@pytest.fixture
def ungraded_corpus(tmp_path):
    client = LocalClient()
    source = tmp_path / "ungraded"
    source.mkdir()
    (source / "rows.jsonl").write_text(
        "".join(json.dumps({"question": f"ungraded/{index}"}) + "\n" for index in range(2))
    )
    recipe = SourceRecipe(
        name="ungraded",
        version="1",
        source=SourceFiles("ungraded", "pinned", ("rows.jsonl",), SourceFormat.JSONL),
        convert=convert_ungraded,
        rubric=None,
        controls=None,
        intended_use=IntendedUse.EVAL,
    )
    protocol = EvaluationProtocol(
        benchmark="ungraded",
        version="1",
        operation="chat_generation",
        sampling=Sampling(temperature=0.7, top_p=1, top_k=None, max_tokens=8, stop=(), chat_template_kwargs={}),
        trials=TrialPolicy(count=1, seed=None),
        metrics=(Metric(name="accuracy", kind=MetricKind.BINARY, higher_is_better=True),),
        primary_metric="accuracy",
        summary=SummaryKind.MEAN,
    )
    output = tmp_path / "ungraded-published"
    try:
        with ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "chunks")) as context:
            publish_evaluation_corpus(
                recipe, protocol, partial(chat_item, response_selection="final_only"), context, str(source), str(output)
            )
    finally:
        client.shutdown()
    return (str(output),)


@pytest.mark.asyncio
async def test_a_task_without_a_grader_completes_its_rollout_and_is_not_retried(tmp_path, ungraded_corpus, run_config):
    calls = 0

    async def model(_request):
        nonlocal calls
        calls += 1
        return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(3, 1))

    output = str(tmp_path / "ungraded-results")
    await run_evaluation(ungraded_corpus, output, run_config, model)

    attempts = [row for row in ReadView(output).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert {(row["outcome"], row["error"]) for row in attempts} == {("graded", None)}
    samples = list(ReadView(output).iter_rows(ARCHIVE_SAMPLES_TABLE))
    assert {row["grading"]["score"] for row in samples} == {None}
    assert samples[0]["output"] == "red"

    await run_evaluation(ungraded_corpus, output, run_config, model)

    assert calls == 2


def convert_mixed_row(row: RawRow, _context: ConversionContext):
    spec = ExactSpec((row.data.get("expected", "Paris"),), ignore_case=False, empty_output=EmptyOutputPolicy.GRADE)
    task = answer_task(row, prompt=row.data["prompt"], spec=spec, evidence=row.data)
    if row.data["kind"] == "raw":
        verdicts = tuple(
            json.dumps(
                {
                    "reward": 1,
                    "detail": {
                        "metrics": {"exact_match,strict_answer": strict, "exact_match,extract_answer": 1},
                        "extracted": {"strict_answer": "Paris" if strict else "[invalid]", "extract_answer": "Paris"},
                    },
                }
            )
            for strict in (0, 1)
        )
        task = task.model_copy(
            update={
                "grader": ScriptGrader(
                    argv=(
                        "sh",
                        "-c",
                        'if test "$(cat /app/answer.txt)" = "Answer: Paris."; then printf %s "$2"; '
                        'else printf %s "$1"; fi > /app/verdict.json',
                        "fixture-grader",
                        *verdicts,
                    ),
                    reward=FileReward(files=(RewardFile(path="/app/verdict.json", format=RewardFileFormat.JSON),)),
                    placement=GraderMachine(
                        environment=EnvironmentRequirements(
                            command_semantics=CommandSemantics.SHELL_SIMULATOR, package_spec=PackageSpec()
                        )
                    ),
                )
            }
        )
    if row.data["kind"] == "sandbox":
        task = task.model_copy(
            update={
                "grader": ScriptGrader(
                    argv=("sh", "-c", 'test "$(cat /app/answer.txt)" = red'),
                    answer_path="/app/answer.txt",
                    reward=ExitCodeReward(),
                    placement=GraderMachine(
                        environment=EnvironmentRequirements(
                            command_semantics=CommandSemantics.SHELL_SIMULATOR,
                            package_spec=PackageSpec(),
                        )
                    ),
                )
            }
        )
    if row.data.get("history"):
        task = task.model_copy(
            update={
                "context": ConversationInput(
                    events=(
                        TextMessage(role="user", content="A historical question"),
                        TextMessage(role="assistant", content="blue"),
                        *task.context.events,
                    )
                )
            }
        )
    return task.model_copy(update={"tags": ("eval",)})


def mixed_item(task):
    source = source_evidence(task)
    kind = source["kind"]
    if kind == "raw":
        operation = TextGeneration()
    elif kind == "choice":
        operation = ChoiceLikelihood(
            choices=("A", "BBBB"),
            gold=(1,),
            requests=tuple(LikelihoodRequest(context=" café ", continuation=choice) for choice in ("A", "BBBB")),
        )
    elif kind == "continuation":
        operation = ContinuationLikelihood(
            request=LikelihoodRequest(context="L", continuation="x" * 64 if source.get("unscorable") else " word")
        )
    else:
        operation = ChatGeneration(response_selection=source["selection"], historical_assistant_reasoning="empty")
    return EvaluationItem(task_id=task.id, source_row=task.source.row, operation=operation)


@pytest.fixture
def mixed_corpora(tmp_path):
    rows = {
        "chat": [
            {
                "kind": "chat",
                "prompt": "chat/final",
                "expected": "red",
                "selection": "final_or_complete_reasoning",
                "history": True,
            },
            {"kind": "chat", "prompt": "chat/reasoning", "expected": "red", "selection": "final_or_complete_reasoning"},
            {"kind": "chat", "prompt": "chat/truncated", "expected": "red", "selection": "final_or_complete_reasoning"},
            {"kind": "chat", "prompt": "chat/combine", "expected": "red\n\nblue", "selection": "combine"},
        ],
        "raw": [{"kind": "raw", "prompt": name} for name in ("raw/contract", "raw/bare")],
        "choice": [{"kind": "choice", "prompt": " café ", "expected": "BBBB"}],
        "continuation": [
            {"kind": "continuation", "prompt": "L", "expected": " word"},
            {"kind": "continuation", "prompt": "unscorable", "expected": "", "unscorable": True},
        ],
        "sandbox": [{"kind": "sandbox", "prompt": "chat/sandbox", "expected": "red", "selection": "combine"}],
    }
    roots = []
    client = LocalClient()
    try:
        with ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "mixed-chunks")) as context:
            for benchmark, documents in rows.items():
                primary = tmp_path / (benchmark + "-source")
                primary.mkdir()
                (primary / "rows.jsonl").write_text("".join(json.dumps(doc) + "\n" for doc in documents))
                recipe = SourceRecipe(
                    name=benchmark,
                    version="1",
                    source=SourceFiles(benchmark, "immutable", ("rows.jsonl",), SourceFormat.JSONL),
                    convert=convert_mixed_row,
                    rubric=None,
                    controls=None,
                    intended_use=IntendedUse.EVAL,
                )
                likelihoods = ()
                if benchmark == "choice":
                    names = ("acc,none", "acc_norm,none")
                    likelihoods = tuple(
                        LikelihoodMetric(name=name, normalization=normalization)
                        for name, normalization in zip(
                            names, (LikelihoodNormalization.RAW, LikelihoodNormalization.CHARACTERS), strict=True
                        )
                    )
                elif benchmark == "continuation":
                    names = ("acc,none", "perplexity,none")
                    likelihoods = tuple(
                        LikelihoodMetric(name=name, normalization=LikelihoodNormalization.RAW, scoring=scoring)
                        for name, scoring in zip(names, ("greedy_accuracy", "log_likelihood"), strict=True)
                    )
                else:
                    names = (
                        ("accuracy",)
                        if benchmark in {"chat", "sandbox"}
                        else ("exact_match,strict_answer", "exact_match,extract_answer")
                    )
                protocol = EvaluationProtocol(
                    benchmark=benchmark,
                    version="1",
                    operation={
                        "chat": "chat_generation",
                        "raw": "text_generation",
                        "choice": "choice_likelihood",
                        "continuation": "continuation_likelihood",
                        "sandbox": "chat_generation",
                    }[benchmark],
                    sampling=(
                        Sampling(
                            temperature=0.7 if benchmark == "chat" else None if benchmark == "sandbox" else 0,
                            top_p=None if benchmark == "sandbox" else 1,
                            top_k=9 if benchmark == "chat" else None,
                            max_tokens=8 if benchmark == "chat" else 6,
                            stop=("STOP",) if benchmark == "chat" else ("\nQuestion:",),
                            chat_template_kwargs={"enable_thinking": False} if benchmark == "chat" else {},
                        )
                        if benchmark in ("chat", "raw", "sandbox")
                        else None
                    ),
                    trials=TrialPolicy(
                        count=2 if benchmark == "chat" else 1,
                        seed=7 if benchmark == "chat" else 11 if benchmark in {"choice", "continuation"} else None,
                    ),
                    metrics=tuple(
                        Metric(
                            name=name,
                            kind=MetricKind.CONTINUOUS if name.startswith("perplexity") else MetricKind.BINARY,
                            higher_is_better=not name.startswith("perplexity"),
                        )
                        for name in names
                    ),
                    primary_metric=names[0],
                    summary=SummaryKind.MEAN,
                    likelihood_metrics=likelihoods,
                )
                output = tmp_path / (benchmark + "-mixed-corpus")
                publish_evaluation_corpus(recipe, protocol, mixed_item, context, str(primary), str(output))
                roots.append(str(output))
    finally:
        client.shutdown()
    return tuple(roots)


class CharacterTokenizer:
    eos_token_id = 0

    def encode(self, text, *, add_special_tokens=False):
        return [ord(character) for character in text]

    def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt, **kwargs):
        return self.encode("".join(message["content"] for message in conversation))


def policy_item(task):
    source = source_evidence(task)
    operation = ChatGeneration(response_selection="final_only")
    if "zero_shot" in source:
        operation = ChatGeneration(
            response_selection="final_only",
            variants=(
                ChatPromptVariant(
                    context=ConversationInput(events=(TextMessage(role="user", content=source["zero_shot"]),)),
                    fewshot=0,
                ),
                ChatPromptVariant(context=task.context, fewshot=1),
            ),
            prompt_selection="fit_context",
        )
    return EvaluationItem(task_id=task.id, source_row=task.source.row, operation=operation)


def publish_policy_corpus(tmp_path, rows, converter=convert_mixed_row):
    source = tmp_path / "source"
    source.mkdir()
    (source / "rows.jsonl").write_text("".join(json.dumps({"kind": "raw", **row}) + "\n" for row in rows))
    recipe = SourceRecipe(
        name="policy",
        version="1",
        source=SourceFiles("policy", "immutable", ("rows.jsonl",), SourceFormat.JSONL),
        convert=converter,
        rubric=None,
        controls=None,
        intended_use=IntendedUse.EVAL,
    )
    names = ("exact_match,strict_answer", "exact_match,extract_answer")
    protocol = EvaluationProtocol(
        benchmark="policy",
        version="1",
        operation="chat_generation",
        sampling=Sampling(temperature=0, top_p=1, top_k=None, max_tokens=800, stop=(), chat_template_kwargs={}),
        trials=TrialPolicy(count=1, seed=None),
        metrics=tuple(Metric(name=name, kind=MetricKind.BINARY, higher_is_better=True) for name in names),
        primary_metric=names[0],
        summary=SummaryKind.MEAN,
    )
    output = str(tmp_path / "corpus")
    client = LocalClient()
    try:
        with ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "chunks")) as context:
            publish_evaluation_corpus(recipe, protocol, policy_item, context, str(source), output)
    finally:
        client.shutdown()
    return output


@pytest.mark.asyncio
async def test_driver_zero_shot_fallback_reduces_output_cap_and_records_oversized_prompt(tmp_path, run_config):
    corpus = publish_policy_corpus(
        tmp_path,
        [
            {"prompt": "A" * 500, "zero_shot": "a" * 300},
            {"prompt": "B" * 1100, "zero_shot": "b" * 1000},
            {"prompt": "C" * 200, "zero_shot": "c" * 100},
            {"prompt": "D" * 199, "zero_shot": "d" * 50},
        ],
    )
    requests = []

    async def model(request):
        requests.append(request)
        return ModelTurn({"role": "assistant", "content": "Paris"}, (), (), None, "stop", usage=TokenUsage(10, 1))

    config = run_config.model_copy(
        update={
            "model": run_config.model.model_copy(update={"context_window": 1000}),
            "max_tokens": 800,
            "source_limit": None,
            "verifier_machine": machine_runtime(),
        }
    )
    output = str(tmp_path / "results")
    await run_evaluation(
        (corpus,),
        output,
        config,
        model,
        factory=ShellSimMachineFactory(),
        tokenizer=CharacterTokenizer(),
    )
    # Source MMLU-Pro stops at zero shots, then endpoint preflight reserves 64 tokens.
    assert {(request.messages[0]["content"], request.options["max_tokens"]) for request in requests} == {
        ("a" * 300, 636),
        ("c" * 100, 800),
        ("D" * 199, 737),
    }
    reader = ReadView(output)
    ledger = sorted(reader.iter_rows(SELECTIONS_TABLE), key=lambda row: row["source_ordinal"])
    assert [(row["status"], row["reason"]) for row in ledger] == [
        ("selected", None),
        ("excluded", "context_window"),
        ("selected", None),
        ("selected", None),
    ]
    samples = [sample_from_archive_row(row) for row in reader.iter_rows(ARCHIVE_SAMPLES_TABLE)]
    assert len(samples) == 3
    assert all(sample.metrics == {"exact_match,strict_answer": 0, "exact_match,extract_answer": 1} for sample in samples)


@pytest.mark.asyncio
@pytest.mark.parametrize("task_evidence", list(TaskEvidence))
async def test_driver_multimetric_submission_failure_saves_raw_response_without_component_scores(
    tmp_path, run_config, task_evidence
):
    corpus = publish_policy_corpus(tmp_path, [{"prompt": "Return an answer"}])
    raw_message = {
        "role": "assistant",
        "content": "Paris",
        "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "unexpected", "arguments": "{}"}}],
    }
    requests = []

    async def model(request):
        requests.append(request)
        return ModelTurn(raw_message, (), (), None, "tool_calls", usage=TokenUsage(10, 1))

    output = str(tmp_path / "results")
    config = run_config.model_copy(update={"verifier_machine": machine_runtime(), "task_evidence": task_evidence})
    factory = ShellSimMachineFactory()
    await run_evaluation((corpus,), output, config, model, factory=factory)
    reader = ReadView(output)
    terminal = [row for row in reader.iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert len(terminal) == 1
    assert terminal[0]["outcome"] == "submission_failure"
    raw = json.loads(reader.read_blob(terminal[0]["result_blob"]))
    assert raw["conversations"][0]["steps"][0]["turn"]["metadata"]["evaluation_raw_message"] == raw_message
    # Evidence always names its task in the immutable corpus; only embedded evidence copies it.
    (case,) = evaluation_cases(corpus, source_rows={raw["item"]["source_row"]})
    assert case.task.id == raw["item"]["task_id"]
    if task_evidence is TaskEvidence.EMBEDDED:
        assert TaskSpec.model_validate(raw["task"]) == case.task
    else:
        assert "task" not in raw
    assert raw["grade"]["status"] == "submission_failure"
    samples = [sample_from_archive_row(row) for row in reader.iter_rows(ARCHIVE_SAMPLES_TABLE)]
    assert len(samples) == 1
    assert samples[0].metrics == {}
    assert samples[0].grading.score == 0
    assert samples[0].output == "Paris"
    await run_evaluation((corpus,), output, config, model, factory=factory)
    assert len(requests) == 1


def convert_judged_row(row, _context):
    judge = JudgeSpec(
        references=("2",),
        model=row.data.get("model", ""),
        rubric="labels",
        transport_attempts=1,
        parse_attempts=row.data.get("parse_attempts", 1),
        exact_gate=False,
        prompt_template="Reference: {reference}\nCandidate: {candidate}",
        label_scores={"A": 1, "B": 0},
        label_metrics={
            label: {"exact_match,strict_answer": score, "exact_match,extract_answer": score}
            for label, score in (("A", 1), ("B", 0))
        },
        label_scan="whole",
        label_case="upper",
        completion_policy=JudgeCompletionPolicy.CONTENT,
        transport_budget=row.data.get("judge_budget", 180.0),
    )
    task = answer_task(row, prompt=row.data["prompt"], spec=judge, evidence=row.data)
    if row.data.get("scripted"):
        task = task.model_copy(
            update={
                "grader": ScriptGrader(
                    argv=("true",),
                    placement=GraderMachine(
                        environment=EnvironmentRequirements(
                            package_spec=PackageSpec(), command_semantics=CommandSemantics.SHELL_SIMULATOR
                        )
                    ),
                    judge=judge,
                ),
            }
        )
    return task.model_copy(update={"tags": ("eval",)})


@pytest.fixture(params=["http-503"])
def judge_endpoint(monkeypatch, request):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = {
                "id": "judge-response",
                "object": "chat.completion",
                "created": 0,
                "model": "judge-served-revision",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "A"}}],
            }
            status = 200
            if request.param in ("always-400", "always-408"):
                body = {"error": {"message": "fixture rejects the request"}}
                status = int(request.param.removeprefix("always-"))
            elif len(requests) == 1 or request.param == "always-503":
                if request.param in ("http-503", "always-503"):
                    body = {"error": {"message": "fixture unavailable"}}
                    status = 503
                else:
                    body["choices"] = []
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield requests, JudgeConnection(f"http://127.0.0.1:{server.server_port}/v1", "private-judge-key"), request.param
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.asyncio
@pytest.mark.parametrize("judge_endpoint", ["http-503", "empty-choices"], indirect=True)
async def test_driver_judge_identity_pins_explicit_and_default_models_across_failed_attempt_resume(
    tmp_path, run_config, judge_endpoint, monkeypatch
):
    monkeypatch.setenv("VERIFYIT_JUDGE_MODEL", "ambient-must-not-win")
    corpus = publish_policy_corpus(
        tmp_path,
        [
            {"prompt": "explicit judge", "model": "source-judge"},
            {"prompt": "default judge"},
        ],
        converter=convert_judged_row,
    )
    judge_requests, connection, failure_kind = judge_endpoint
    config = run_config.model_copy(
        update={
            "concurrency": 1,
            "source_limit": None,
            "judge": JudgeIdentity(
                deployment="fixture-deployment",
                models={"source-judge": "source-revision", "run-default": "default-revision"},
                default_model="run-default",
            ),
        }
    )
    model_requests = []

    async def model(request):
        model_requests.append(request)
        return ModelTurn({"role": "assistant", "content": r"\boxed{4}"}, (), (), None, "stop", usage=TokenUsage(10, 1))

    output = str(tmp_path / "results")
    for unpaired_config, unpaired_connection in ((run_config, connection), (config, None)):
        with pytest.raises(ValueError, match="both an explicit connection"):
            await run_evaluation((corpus,), output, unpaired_config, model, judge_connection=unpaired_connection)
    assert model_requests == judge_requests == []
    with pytest.raises(EvaluationInfrastructureError, match="raw evidence is saved"):
        await run_evaluation((corpus,), output, config, model, judge_connection=connection)
    reader = ReadView(output)
    failed = [row for row in reader.iter_rows(ATTEMPTS_TABLE) if row["outcome"] == "infra_error"]
    assert len(failed) == 1
    failed_raw = json.loads(reader.read_blob(failed[0]["result_blob"]))
    assert failed_raw["grade"]["reward"] is None
    detail = failed_raw["grade"]["detail"]
    if failure_kind == "empty-choices":
        assert detail["judge_response"]["id"] == "judge-response"
        assert detail["judge_response"]["choices"] == []
        assert detail["judge_request"] == judge_requests[0]
    else:
        assert "fixture unavailable" in json.dumps(detail)
    assert connection.api_key not in json.dumps(failed_raw)
    assert [request["model"] for request in judge_requests] == ["source-judge", "run-default"]
    await run_evaluation((corpus,), output, config, model, judge_connection=connection)
    assert [request["model"] for request in judge_requests] == [
        "source-judge",
        "run-default",
        "source-judge",
    ]
    assert len(model_requests) == 2
    final_reader = ReadView(output)
    graded = [row for row in final_reader.iter_rows(ATTEMPTS_TABLE) if row["outcome"] == "graded"]
    assert len(graded) == 2
    retry = next(row for row in graded if row["retry"] == 1)
    # The retry grades the response its first attempt saved, so it records that response's usage and stop reason.
    assert (retry["prompt_tokens"], retry["completion_tokens"], retry["stop_reason"]) == (10, 1, "stop")
    assert json.loads(final_reader.read_blob(retry["result_blob"]))["reused_response_from_retry"] == 0
    grade_details = [json.loads(final_reader.read_blob(row["result_blob"]))["grade"]["detail"] for row in graded]
    assert {detail["requested_model"] for detail in grade_details} == {"source-judge", "run-default"}
    assert {detail["response_model"] for detail in grade_details} == {"judge-served-revision"}
    descriptor = final_reader.read_blob(RUN_OBJECT).decode()
    assert json.loads(descriptor)["config"]["judge"] == config.judge.model_dump(mode="json")
    assert connection.base_url not in descriptor
    assert connection.api_key not in descriptor
    assert "ambient-must-not-win" not in descriptor
    changed = config.model_copy(
        update={
            "judge": config.judge.model_copy(
                update={
                    "models": {
                        "source-judge": "changed-revision",
                        "run-default": "default-revision",
                    }
                }
            )
        }
    )
    with pytest.raises(ValueError, match="Resume requires"):
        await run_evaluation((corpus,), output, changed, model, judge_connection=connection)
    assert len(model_requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("source_model", ["source-judge", ""])
@pytest.mark.parametrize("scripted", [False, True])
async def test_driver_unmapped_judge_model_is_rejected_before_generation(
    tmp_path, run_config, judge_endpoint, monkeypatch, source_model, scripted
):
    monkeypatch.setenv("VERIFYIT_JUDGE_MODEL", "different")
    corpus = publish_policy_corpus(
        tmp_path,
        [{"prompt": "unmapped judge", "model": source_model, "scripted": scripted}],
        converter=convert_judged_row,
    )
    judge_requests, connection, _ = judge_endpoint
    config = run_config.model_copy(
        update={"judge": JudgeIdentity(deployment="fixture", models={"different": "revision"})}
    )
    model_requests = []

    async def model(request):
        model_requests.append(request)
        return ModelTurn({"role": "assistant", "content": "answer"}, (), (), None, "stop", usage=TokenUsage(10, 1))

    with pytest.raises(ExceptionGroup) as missing:
        await run_evaluation((corpus,), str(tmp_path / "missing"), run_config, model)
    assert any("requires an explicit judge identity" in str(error) for error in missing.value.exceptions)
    with pytest.raises(ExceptionGroup, match="TaskGroup") as failure:
        await run_evaluation((corpus,), str(tmp_path / "results"), config, model, judge_connection=connection)
    assert any("no recorded immutable revision" in str(error) for error in failure.value.exceptions)
    assert model_requests == judge_requests == []


# A labels grade makes one call per parse attempt and a strict-format retry: two calls with one parse attempt,
# three with two.
@pytest.mark.parametrize(
    "grader,deadlines",
    [
        ({"judge_budget": 1200.0}, (2430.0, 3630.0)),
        ({"judge_budget": 1200.0, "parse_attempts": 2}, (3630.0, 4830.0)),
        ({"judge_budget": 180.0}, (600.0, 1800.0)),
        ({"judge_budget": 180.0, "scripted": True}, (630.0, 1830.0)),
    ],
    ids=["long-judge", "three-call-judge", "judge-within-run-deadline", "script-timeout"],
)
def test_grading_deadline_covers_the_time_the_grader_declares(run_config, grader, deadlines):
    source = Source(dataset="fixture", revision="a" * 40, row="rows.jsonl:0", importer_revision="1")
    task = convert_judged_row(RawRow("judged", source, {"prompt": "p", **grader}), None)
    limits = run_config.limits.model_copy(update={"verifier_timeout": 600, "attempt_timeout": 1800})
    extended = grading_limits(limits, task)
    assert (extended.verifier_timeout, extended.attempt_timeout) == deadlines


@pytest.mark.parametrize(
    "capabilities,authored_network,network",
    [
        (("network",), None, NetworkPolicy.ALLOW),
        ((), NetworkPolicy.ALLOW, NetworkPolicy.ALLOW),
        ((), None, NetworkPolicy.DENY),
    ],
)
def test_grader_machines_have_the_network_their_environment_requires(capabilities, authored_network, network):
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=f"grader@sha256:{'a' * 64}",
        capabilities=capabilities,
        network=authored_network,
    )
    run_default = machine_runtime(network=NetworkPolicy.DENY)
    assert grader_runtime(run_default, environment, None) == run_default.model_copy(update={"network": network})


@dataclass
class MixedEndpoint:
    requests: list[tuple[str, dict]] = field(default_factory=list)
    completed: list[tuple[str, int | None]] = field(default_factory=list)
    release_first: asyncio.Event = field(default_factory=asyncio.Event)
    malformed_remaining: bool = True

    async def handle(self, request):
        body = json.loads(request.content)
        self.requests.append((request.url.path, body))
        if request.url.path.endswith("/chat/completions"):
            prompt = body["messages"][-1]["content"]
            if prompt == "chat/final" and body["seed"] == 7:
                await self.release_first.wait()
            elif prompt == "chat/final" and body["seed"] == 8:
                self.release_first.set()
            messages = {
                "chat/final": {"content": "red", "reasoning_content": "wrong"},
                "chat/reasoning": {"content": None, "reasoning": "red"},
                "chat/truncated": {"content": None, "reasoning_content": "red"},
                "chat/combine": {"content": "blue", "reasoning_content": "red"},
                "chat/sandbox": {"content": "red"},
            }
            result = {
                "id": f"chat-{len(self.requests)}",
                "object": "chat.completion",
                "created": 0,
                "model": "fixture",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "length" if prompt == "chat/truncated" else "stop",
                        "message": {"role": "assistant", **messages[prompt]},
                    }
                ],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
            }
            self.completed.append((prompt, body.get("seed")))
        elif isinstance(body["prompt"], str):
            result = {
                "id": f"raw-{len(self.requests)}",
                "object": "text_completion",
                "created": 0,
                "model": "fixture",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "text": "Answer: Paris." if body["prompt"] == "raw/contract" else "Paris",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            }
        else:
            text = "".join(chr(token) for token in body["prompt"])
            context = "L" if text.startswith("L") else " café"
            target = text[len(context) :]
            value = -0.1 if context == "L" else (-0.3 if target.endswith("A") else -0.4) / len(target)
            values = [None] * len(context) + [value] * len(target) + [-0.2]
            if target.endswith("BBBB") and self.malformed_remaining:
                self.malformed_remaining = False
                values[len(context)] = None
            result = {
                "id": f"likelihood-{len(self.requests)}",
                "object": "text_completion",
                "created": 0,
                "model": "fixture",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "length",
                        "text": text + "!",
                        "logprobs": {
                            "tokens": list(text + "!"),
                            "text_offset": list(range(len(text) + 1)),
                            "token_logprobs": values,
                            "top_logprobs": [None] * len(context) + [{"target": value}] * len(target) + [{"!": -0.2}],
                        },
                    }
                ],
                "usage": {"prompt_tokens": len(text), "completion_tokens": 1, "total_tokens": len(text) + 1},
            }
        return httpx.Response(200, json=result)


@pytest.mark.asyncio
async def test_mixed_http_driver_preserves_wire_channels_metrics_failures_and_resume(
    tmp_path, mixed_corpora, run_config
):
    endpoint = MixedEndpoint()
    tokenizer = CharacterTokenizer()
    config = run_config.model_copy(
        update={
            "source_limit": None,
            "concurrency": 3,
            "verifier_machine": machine_runtime(),
            "generation_extra_body": {"skip_special_tokens": False},
        }
    )
    output = str(tmp_path / "mixed-results")
    async with openai.AsyncOpenAI(
        api_key="test",
        base_url="http://fixture.test/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(endpoint.handle)),
    ) as client:
        arguments = dict(
            factory=ShellSimMachineFactory(),
            tokenizer=tokenizer,
            completion_model=CompletionModel(client, "fixture"),
            likelihood=VllmLikelihood(client, "fixture", tokenizer, 64, 0, None),
        )
        model = ChatModel(client, "fixture", 16, extra_body={"skip_special_tokens": True})
        with pytest.raises(EvaluationInfrastructureError, match="raw evidence is saved"):
            await run_evaluation(mixed_corpora, output, config, model, **arguments)
        first = ReadView(output)
        failed = [
            row
            for row in first.iter_rows(ATTEMPTS_TABLE)
            if row["phase"] == "finished" and row["outcome"] == "infra_error"
        ]
        assert len(failed) == 1
        failed_raw = json.loads(first.read_blob(failed[0]["result_blob"]))
        assert len(failed_raw["scores"]) == 1
        assert failed_raw["scores"][0]["usage"] == {"prompt_tokens": 7, "completion_tokens": 1}
        evidence = failed_raw["failure_evidence"]
        assert evidence["response"]["choices"][0]["logprobs"]["token_logprobs"][5] is None
        assert evidence["request"]["prompt"] == list(map(ord, " café BBBB"))
        assert evidence["prepared"]["context_tokens"] == 5
        partial_samples = [
            sample_from_archive_row(row) for row in first.iter_rows(ARCHIVE_SAMPLES_TABLE) if row["task"] == "choice"
        ]
        assert len(partial_samples) == 1
        assert partial_samples[0].metrics == {}
        assert partial_samples[0].model_choice is None
        assert partial_samples[0].choices[0].loglikelihood == -0.3
        assert partial_samples[0].choices[1].loglikelihood is None
        before = len(endpoint.requests)
        await run_evaluation(mixed_corpora, output, config, model, **arguments)
        assert len(endpoint.requests) == before + 2
        assert [body for _, body in endpoint.requests[-2:]] == [
            body
            for _, body in endpoint.requests
            if isinstance(body.get("prompt"), list) and body["prompt"][0] != ord("L")
        ][:2]
        final_count = len(endpoint.requests)
        await run_evaluation(mixed_corpora, output, config, model, **arguments)
        assert len(endpoint.requests) == final_count
        assert all(
            body["skip_special_tokens"] is False
            for _, body in endpoint.requests
            if "messages" in body or isinstance(body.get("prompt"), str)
        )
    reader = ReadView(output)
    assert json.loads(reader.read_blob(RUN_OBJECT))["config"]["generation_extra_body"] == {"skip_special_tokens": False}
    samples = [sample_from_archive_row(row) for row in reader.iter_rows(ARCHIVE_SAMPLES_TABLE)]
    assert len([row for row in reader.iter_rows(ATTEMPTS_TABLE) if row["outcome"] == "graded"]) == 13
    # Both trials of chat/truncated end at the output limit; likelihood scoring has no stop reason.
    assert Counter(
        (row["outcome"], row["stop_reason"]) for row in reader.iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"
    ) == {
        ("graded", "stop"): 9,
        ("graded", "length"): 2,
        ("graded", None): 2,
        ("infra_error", None): 1,
        ("invalid_task", None): 1,
    }
    invalid = [row for row in reader.iter_rows(ATTEMPTS_TABLE) if row["outcome"] == "invalid_task"]
    assert len(invalid) == 1
    assert invalid[0]["retry"] == 0
    assert next(sample for sample in samples if sample.task == "sandbox").metrics == {"accuracy": 1}
    sandbox_wire = next(
        body for _, body in endpoint.requests if body.get("messages", [{}])[-1].get("content") == "chat/sandbox"
    )
    assert "temperature" not in sandbox_wire
    assert "seed" not in sandbox_wire
    assert "top_p" not in sandbox_wire
    chat = [sample for sample in samples if sample.task == "chat"]
    assert len(chat) == 8
    assert sorted(sample.metrics["accuracy"] for sample in chat) == [0, 0, 1, 1, 1, 1, 1, 1]
    assert any(sample.output == "wrong\n\nred" and sample.metrics["accuracy"] == 1 for sample in chat)
    assert any(sample.output == "red" and sample.metrics["accuracy"] == 0 for sample in chat)
    assert [seed for prompt, seed in endpoint.completed if prompt == "chat/final"] == [8, 7]
    raw_samples = {sample.prompt_text: sample for sample in samples if sample.task == "raw"}
    assert set(raw_samples) == {"raw/contract", "raw/bare"}
    assert raw_samples["raw/bare"].metrics == {"exact_match,strict_answer": 0, "exact_match,extract_answer": 1}
    assert json.loads(raw_samples["raw/bare"].extracted) == {"strict_answer": "[invalid]", "extract_answer": "Paris"}
    assert raw_samples["raw/contract"].metrics == {"exact_match,strict_answer": 1, "exact_match,extract_answer": 1}
    successful_choice = next(sample for sample in samples if sample.task == "choice" and sample.metrics)
    assert successful_choice.metrics == {"acc,none": 0, "acc_norm,none": 1}
    assert [choice.text for choice in successful_choice.choices] == ["A", "BBBB"]
    assert next(sample for sample in samples if sample.task == "continuation" and sample.metrics).metrics == {
        "acc,none": 1,
        "perplexity,none": -0.5,
    }
    wire = next(
        body
        for path, body in endpoint.requests
        if path.endswith("/chat/completions")
        and body.get("seed") == 7
        and body["messages"][-1]["content"] == "chat/final"
    )
    assert wire == {
        "model": "fixture",
        "messages": [
            {"role": "user", "content": "A historical question"},
            {"role": "assistant", "content": "blue", "reasoning_content": ""},
            {"role": "user", "content": "chat/final"},
        ],
        "temperature": 0.7,
        "top_p": 1,
        "top_k": 9,
        "max_tokens": 8,
        "stop": ["STOP"],
        "seed": 7,
        "chat_template_kwargs": {"enable_thinking": False},
        "skip_special_tokens": False,
        "stream": False,
    }
    raw_wire = next(body for _, body in endpoint.requests if body.get("prompt") == "raw/bare")
    assert raw_wire == {
        "model": "fixture",
        "prompt": "raw/bare",
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 6,
        "stop": ["\nQuestion:"],
        "skip_special_tokens": False,
        "stream": False,
    }
    likelihood_wire = next(body for _, body in endpoint.requests if isinstance(body.get("prompt"), list))
    assert likelihood_wire == {
        "model": "fixture",
        "prompt": list(map(ord, " café A")),
        "temperature": 0,
        "max_tokens": 1,
        "logprobs": 1,
        "echo": True,
        "seed": 11,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["http-503", "missing-usage", "empty-choices"])
async def test_generation_failure_archives_provider_body_and_resumes_only_failed_attempt(
    tmp_path, published_corpora, run_config, failure_kind
):
    requests = []
    provider_error = {"error": {"message": "temporarily unavailable", "type": "ServiceUnavailableError", "code": 503}}

    def serve(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1 and failure_kind == "http-503":
            return httpx.Response(503, json=provider_error)
        response = {
            "id": "generation-response",
            "object": "chat.completion",
            "created": 0,
            "model": "fixture",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "red"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        }
        if len(requests) == 1:
            if failure_kind == "missing-usage":
                del response["usage"]
            elif failure_kind == "empty-choices":
                response["choices"] = []
        return httpx.Response(200, json=response)

    output = str(tmp_path / "provider-failure")
    async with openai.AsyncOpenAI(
        api_key="test",
        base_url="http://fixture.test/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(serve)),
    ) as client:
        model = ChatModel(client, "fixture", 16)
        with pytest.raises(EvaluationInfrastructureError, match="raw evidence is saved"):
            await run_evaluation(published_corpora, output, run_config, model)
        reader = ReadView(output)
        failed = [row for row in reader.iter_rows(ATTEMPTS_TABLE) if row["outcome"] == "infra_error"]
        assert len(failed) == 1
        raw = json.loads(reader.read_blob(failed[0]["result_blob"]))
        evidence = raw["failure_evidence"]
        if failure_kind == "http-503":
            assert evidence["provider_error"] == provider_error["error"]
        else:
            assert evidence["response"]["id"] == "generation-response"
            if failure_kind == "empty-choices":
                assert evidence["response"]["choices"] == []
            else:
                assert evidence["response"]["choices"][0]["message"]["content"] == "red"
                assert evidence["response"]["usage"] is None
        assert len(requests) == 8
        await run_evaluation(published_corpora, output, run_config, model)
        assert len(requests) == 9
        assert requests[-1] == requests[0]
        await run_evaluation(published_corpora, output, run_config, model)
        assert len(requests) == 9


def save_before_stop_reasons(source: str, output: str) -> None:
    """Copy the run descriptor, attempts and evidence of a result root as they were saved before stop reasons."""
    reader = ReadView(source)
    attempts = reader.scan(ATTEMPTS_TABLE)
    assert attempts is not None
    attempts = attempts.select(
        [name for name in attempts.column_names if name not in RESERVED_COLUMNS and name != "stop_reason"]
    )
    with DataStore.open(output) as store:
        store.table(
            ATTEMPTS_TABLE,
            schema=attempts.schema,
            primary_key=("dataset", "source_row", "trial", "retry", "phase"),
            schema_version=1,
        )
        with store.transaction() as transaction:
            transaction.write_object(RUN_OBJECT, reader.read_blob(RUN_OBJECT))
            for row in attempts.to_pylist():
                transaction.table(ATTEMPTS_TABLE).add(row)
                if row["result_blob"] is not None:
                    transaction.write_object(row["result_blob"], reader.read_blob(row["result_blob"]))


@pytest.mark.asyncio
async def test_resume_retries_attempts_saved_before_stop_reasons_were_recorded(tmp_path, published_corpora, run_config):
    prompts = []

    async def model(request):
        prompts.append(request.messages[-1]["content"])
        if len(prompts) == 1:
            raise ConnectionError("the endpoint closed the connection")
        return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(3, 1))

    current = str(tmp_path / "current")
    with pytest.raises(EvaluationInfrastructureError, match="raw evidence is saved"):
        await run_evaluation(published_corpora, current, run_config, model)
    earlier = str(tmp_path / "earlier")
    save_before_stop_reasons(current, earlier)
    await run_evaluation(published_corpora, earlier, run_config, model)
    assert len(prompts) == 9
    assert prompts[-1] == prompts[0]
    finished = [row for row in ReadView(earlier).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert Counter((row["retry"], row["outcome"], row["stop_reason"]) for row in finished) == {
        (0, "graded", None): 7,
        (0, "infra_error", None): 1,
        (1, "graded", "stop"): 1,
    }


@pytest.mark.asyncio
async def test_scoring_upgrades_a_schema_3_run_descriptor(tmp_path, published_corpora, run_config):
    async def model(_request):
        return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(3, 1))

    output = str(tmp_path / "schema-3")
    await run_evaluation(published_corpora, output, run_config, model)

    # Rewind the run descriptor to its pre-measured shape: schema 3 with a hand-written population.
    descriptor = json.loads(ReadView(output).read_blob(RUN_OBJECT))
    for entry in descriptor["datasets"]:
        entry["protocol"] = {**entry["protocol"], "schema_version": 3, "expected_population": 3}
    with DataStore.open(output) as store:
        store.write_object(RUN_OBJECT, json.dumps(descriptor, allow_nan=False).encode())

    record = EvalRunRecord(
        run_id="20261125-schema3-rollout",
        group_id="20261125-schema3-rollout",
        created_at="2026-11-25T18:00:00+00:00",
        user="fixture",
        model=ModelRef(name="fixture", location="memory://fixture-model", backend="fixture"),
        evaluation=EvalRef(
            name="colors",
            mechanism="curated",
            tasks=(EvalTaskRef(name="colors", num_fewshot=0),),
            curated=CuratedRef(datasets=("colors", "paints"), settings=CuratedSettings()),
        ),
        hardware=HardwareRef(platform="cpu", accelerator="cpu", region_or_cluster="local"),
        status=RunStatus.SUCCEEDED,
        error=None,
        results_path=output,
        metrics={},
        jobs={},
        log_tails={},
        provenance=Provenance(git_sha="abc123", launch_host="dev-box"),
    )
    scored = score_curated_record(record)
    assert set(scored.metrics) == {"colors", "paints"}
    assert scored.evaluation.curated.datasets == ("colors", "paints")


@pytest.mark.asyncio
async def test_model_rendering_overrides_preserve_published_corpus_identity(tmp_path, mixed_corpora, run_config):
    corpus = next(root for root in mixed_corpora if evaluation_protocol(root)[0].operation == "chat_generation")
    published, _ = evaluation_protocol(corpus)
    template_options = []
    requests = []

    class Tokenizer(CharacterTokenizer):
        def apply_chat_template(self, conversation, **kwargs):
            template_options.append(kwargs)
            return super().apply_chat_template(conversation, **kwargs)

    async def model(request):
        requests.append(request)
        return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(3, 1))

    config = run_config.model_copy(
        update={
            "chat_template_kwargs": {"reasoning_effort": "low"},
            "thinking_off_template_kwargs": {"reasoning_effort": "none"},
        }
    )
    output = str(tmp_path / "rendering")
    await run_evaluation((corpus,), output, config, model, tokenizer=Tokenizer())
    assert requests
    assert all(
        request.options["extra_body"]["chat_template_kwargs"] == {"reasoning_effort": "none"} for request in requests
    )
    assert template_options
    assert all(
        options["reasoning_effort"] == "none" and "enable_thinking" not in options for options in template_options
    )
    saved = json.loads(ReadView(output).read_blob(RUN_OBJECT))
    assert saved["datasets"][0]["protocol"] == published.model_dump(mode="json")


@pytest.mark.asyncio
async def test_chat_selection_uses_served_chat_template_override(tmp_path, mixed_corpora, run_config):
    corpus = next(root for root in mixed_corpora if evaluation_protocol(root)[0].operation == "chat_generation")
    override = "[served]"

    class OverrideRequiredTokenizer(CharacterTokenizer):
        def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt, chat_template=None, **kwargs):
            if chat_template != override:
                raise ValueError("default template rejects conversation")
            return self.encode(chat_template + "".join(message["content"] for message in conversation))

    async def model(_request):
        return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(3, 1))

    config = run_config.model_copy(update={"model": run_config.model.model_copy(update={"chat_template": override})})
    output = str(tmp_path / "served-template")
    await run_evaluation((corpus,), output, config, model, tokenizer=OverrideRequiredTokenizer())
    selections = list(ReadView(output).iter_rows(SELECTIONS_TABLE))
    selected = [row for row in selections if row["status"] == "selected"]
    expected_lengths = {
        case.item.source_row: len(override) + sum(len(event.content) for event in case.task.context.events)
        for case in evaluation_cases(corpus)
    }
    assert selected
    assert all(row["prompt_tokens"] == expected_lengths[row["source_row"]] for row in selected)


STALL = "episode/stall"


def convert_episode_row(row: RawRow, _context: ConversionContext):
    task = exact_answer_task(row, prompt=row.data["question"], answers=("red",), ignore_case=False)
    environment = EnvironmentRequirements(command_semantics=CommandSemantics.SHELL_SIMULATOR, capabilities=("shell",))
    return task.model_copy(update={"tags": ("eval",), "environment_requirements": environment})


def episode_item(task, agent=ShellAgent(), verifier_timeout=None):
    limits = EpisodeLimits(
        max_turns=4,
        max_total_tokens=None,
        model_turn_timeout=20,
        total_turn_timeout=20,
        verifier_timeout=10,
        attempt_timeout=60,
    )
    stalls = task.context.events[0].content == STALL
    return EvaluationItem(
        task_id=task.id,
        source_row=task.source.row,
        operation=AgentEpisode(harness=agent, limits=limits),
        episode=EpisodeInputs(
            agent_timeout=0.5 if stalls else None,
            verifier_timeout=verifier_timeout,
            memory_mb=512,
            network=NetworkPolicy.DENY,
        ),
    )


def convert_keyed_episode_row(row: RawRow, context: ConversionContext):
    task = convert_episode_row(row, context)
    environment = task.environment_requirements.model_copy(
        update={"environment_variables": {"SEARCH_API_KEY": "${SEARCH_API_KEY}"}}
    )
    return task.model_copy(update={"environment_requirements": environment})


def publish_episodes(tmp_path, questions, agent, convert=convert_episode_row, verifier_timeout=None):
    source = tmp_path / "episodes"
    source.mkdir()
    (source / "rows.jsonl").write_text("".join(json.dumps({"question": question}) + "\n" for question in questions))
    recipe = SourceRecipe(
        name="episodes",
        version="1",
        source=SourceFiles("episodes", "pinned", ("rows.jsonl",), SourceFormat.JSONL),
        convert=convert,
        rubric=None,
        controls=None,
        intended_use=IntendedUse.EVAL,
    )
    protocol = EvaluationProtocol(
        benchmark="episodes",
        version="1",
        operation="agent_episode",
        sampling=Sampling(temperature=0.7, top_p=None, top_k=None, max_tokens=8, stop=(), chat_template_kwargs={}),
        trials=TrialPolicy(count=1, seed=3),
        metrics=(Metric(name="accuracy", kind=MetricKind.BINARY, higher_is_better=True),),
        primary_metric="accuracy",
        summary=SummaryKind.MEAN,
    )
    output = tmp_path / "episodes-published"
    client = LocalClient()
    try:
        with ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "chunks")) as context:
            item = partial(episode_item, agent=agent, verifier_timeout=verifier_timeout)
            publish_evaluation_corpus(recipe, protocol, item, context, str(source), str(output))
    finally:
        client.shutdown()
    return str(output)


@pytest.mark.asyncio
async def test_reused_model_tool_call_id_scores_zero_without_cancelling_other_attempts(tmp_path, run_config):
    corpus = publish_episodes(tmp_path, ("episode/reused", "episode/solve"), ShellAgent())

    async def model(request):
        question = request.messages[0]["content"]
        observations = sum(message["role"] == "tool" for message in request.messages)
        if question == "episode/reused" and observations < 2:
            call = {
                "id": "reused",
                "type": "function",
                "function": {"name": "shell", "arguments": json.dumps({"command": "echo red"})},
            }
            message = {"role": "assistant", "content": "", "tool_calls": [call]}
        else:
            message = {"role": "assistant", "content": "red"}
        return ModelTurn(message, (), (), None, "stop", usage=TokenUsage(5, 2))

    config = run_config.model_copy(update={"source_limit": None, "task_machine": machine_runtime()})
    output = str(tmp_path / "results")
    await run_evaluation(
        (corpus,),
        output,
        config,
        model,
        factory=ShellSimMachineFactory(),
        harnesses={"shell": lambda _agent, _budget: ShellHarness(command_timeout=None)},
    )

    reader = ReadView(output)
    finished = [row for row in reader.iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert Counter(row["outcome"] for row in finished) == {"submission_failure": 1, "graded": 1}
    failed = next(row for row in finished if row["outcome"] == "submission_failure")
    assert json.loads(reader.read_blob(failed["result_blob"]))["grade"]["reward"] == 0.0


@pytest.fixture
def episode_corpus(tmp_path):
    return publish_episodes(tmp_path, ("episode/flaky", STALL, "episode/solve"), ShellAgent())


class FlakyProviderFactory(ShellSimMachineFactory):
    """ShellSim machines whose first creation fails as a sandbox provider outage would."""

    def __init__(self):
        super().__init__()
        self.failures = 1
        self.created: list[MachineSpec] = []

    async def create(self, spec):
        if self.failures:
            self.failures -= 1
            raise RuntimeError("sandbox provider unavailable")
        self.created.append(spec)
        return await super().create(spec)


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_timeout", [None, 0.3, 0.9])
async def test_agent_episodes_grade_turn_deadlines_and_retry_machine_start_failures(
    tmp_path, episode_corpus, run_config, agent_timeout
):
    requests = []

    async def model(request):
        requests.append(request)
        question = request.messages[0]["content"]
        observed = any(message["role"] == "tool" for message in request.messages)
        if observed and question == STALL:
            await asyncio.Event().wait()
        message = {"role": "assistant", "content": "red"}
        if not observed:
            arguments = json.dumps({"command": "echo red"})
            call = {"id": "write", "type": "function", "function": {"name": "shell", "arguments": arguments}}
            message = {"role": "assistant", "content": "", "tool_calls": [call]}
        return ModelTurn(message, (), (), None, "stop", usage=TokenUsage(5, 2))

    factory = FlakyProviderFactory()
    config = run_config.model_copy(
        update={
            "concurrency": 1,
            "source_limit": None,
            "agent_timeout": agent_timeout,
            "task_machine": machine_runtime(),
            "agent_extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
        }
    )
    arguments = {
        "factory": factory,
        "harnesses": {"shell": lambda _agent, _budget: ShellHarness(command_timeout=None)},
    }
    output = str(tmp_path / "results")
    with pytest.raises(EvaluationInfrastructureError):
        await run_evaluation((episode_corpus,), output, config, model, **arguments)
    await run_evaluation((episode_corpus,), output, config, model, **arguments)

    reader = ReadView(output)
    finished = {
        (row["source_row"], row["retry"]): (row["outcome"], json.loads(reader.read_blob(row["result_blob"])))
        for row in reader.iter_rows(ATTEMPTS_TABLE)
        if row["phase"] == "finished"
    }
    # The stalled episode ends at its task's agent deadline and is scored on its last, unanswered command.
    assert {key: outcome for key, (outcome, _) in finished.items()} == {
        ("rows.jsonl:0", 0): "infra_error",
        ("rows.jsonl:0", 1): "graded",
        ("rows.jsonl:1", 0): "submission_failure",
        ("rows.jsonl:2", 0): "graded",
    }
    assert finished["rows.jsonl:0", 0][1]["failure"]["operation"] == "start"
    stalled = finished["rows.jsonl:1", 0][1]
    assert (stalled["stop_reason"], stalled["limits"]["total_turn_timeout"]) == (
        "total_turn_timeout",
        min(agent_timeout or 0.5, 0.5),
    )
    samples = [sample_from_archive_row(row) for row in reader.iter_rows(ARCHIVE_SAMPLES_TABLE)]
    assert sorted(sample.grading.score for sample in samples if sample.grading.score is not None) == [0, 1, 1]
    assert {(spec.memory_mb, spec.network) for spec in factory.created} == {(512, NetworkPolicy.DENY)}
    assert all(request.options["temperature"] == 0.7 and request.options["tools"] for request in requests)
    # The model's agent request body replaces the protocol's chat template arguments, as under Harbor.
    assert all(
        request.options["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True} for request in requests
    )


@pytest.mark.asyncio
async def test_task_machines_read_only_host_variables_the_run_supplies(tmp_path, run_config, monkeypatch):
    corpus = publish_episodes(tmp_path, ("episode/solve",), ShellAgent(), convert=convert_keyed_episode_row)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))
    monkeypatch.setenv("SEARCH_API_KEY", "old-key")
    (tmp_path / "SEARCH_API_KEY").write_text("search-key")
    factory = FlakyProviderFactory()
    factory.failures = 0

    async def model(_request):
        return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(5, 1))

    config = run_config.model_copy(update={"source_limit": None, "task_machine": machine_runtime()})
    arguments = {
        "factory": factory,
        "harnesses": {"shell": lambda _agent, _budget: ShellHarness(command_timeout=None)},
    }
    # The worker has the key, but the run has not declared it.
    with pytest.raises(ExceptionGroup) as unsupplied:
        await run_evaluation((corpus,), str(tmp_path / "unsupplied"), config, model, **arguments)
    assert any("does not supply: ['SEARCH_API_KEY']" in str(error) for error in unsupplied.value.exceptions)
    assert factory.created == []

    supplied = config.model_copy(update={"task_secrets": ("SEARCH_API_KEY",)})
    await run_evaluation((corpus,), str(tmp_path / "supplied"), supplied, model, **arguments)

    assert [spec.env["SEARCH_API_KEY"] for spec in factory.created] == ["search-key"]


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", [PiAgent(), MiniSweAgent()], ids=lambda agent: agent.kind)
async def test_agents_that_send_their_own_request_options_reach_the_model_without_the_protocols(
    tmp_path, run_config, agent
):
    corpus = publish_episodes(tmp_path, ("episode/solve",), agent)
    requests = []

    async def model(request):
        requests.append(request)
        return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(5, 2))

    config = run_config.model_copy(update={"concurrency": 1, "source_limit": None, "task_machine": machine_runtime()})
    await run_evaluation(
        (corpus,),
        str(tmp_path / "results"),
        config,
        model,
        factory=ShellSimMachineFactory(),
        # The shell harness stands in for the agent: its requests carry only its tools.
        harnesses={agent.kind: lambda _agent, _budget: ShellHarness(command_timeout=None)},
    )

    [request] = requests
    assert set(request.options) == {"tools"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        AgentKilledBySignalError("pi was killed", signal_number=9, result=ExecResult("", "", 137)),
        TmuxCommandError("tmux capture failed: return_code=1, stderr='server exited unexpectedly'"),
    ],
    ids=["pi-signal", "tmux-server-exit"],
)
async def test_harness_infrastructure_failures_are_retried_on_resume_instead_of_stopping_the_run(
    tmp_path, run_config, failure
):
    corpus = publish_episodes(tmp_path, ("episode/solve",), PiAgent())
    failures = [failure]

    async def run_pi(context, complete):
        if failures:
            raise failures.pop()
        await complete(Prompt(({"role": "user", "content": "Solve."},), {}))

    async def model(request):
        return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(5, 2))

    config = run_config.model_copy(update={"concurrency": 1, "source_limit": None, "task_machine": machine_runtime()})
    arguments = {
        "factory": ShellSimMachineFactory(),
        "harnesses": {"pi": lambda _agent, _budget: AgentHarness(run_pi)},
    }
    output = str(tmp_path / "results")
    with pytest.raises(EvaluationInfrastructureError):
        await run_evaluation((corpus,), output, config, model, **arguments)
    await run_evaluation((corpus,), output, config, model, **arguments)

    outcomes = [row["outcome"] for row in ReadView(output).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert outcomes == ["infra_error", "graded"]


def pi_run(run_pi):
    """A model that answers "red", and the run arguments that run each episode's agent with ``run_pi``."""

    async def model(request):
        return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(5, 2))

    return model, {
        "factory": ShellSimMachineFactory(),
        "harnesses": {"pi": lambda _agent, _budget: AgentHarness(run_pi)},
    }


def finished_outcomes(output):
    return sorted(row["outcome"] for row in ReadView(output).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [RuntimeError("Failed to start tmux session"), json.JSONDecodeError("Expecting value", "", 0)],
    ids=["runtime-error", "json-decode-error"],
)
async def test_one_episodes_unexpected_error_leaves_the_others_running_and_is_retried(tmp_path, run_config, failure):
    corpus = publish_episodes(tmp_path, ("episode/a", "episode/b", "episode/c"), PiAgent())
    failures = [failure]

    async def run_pi(context, complete):
        if failures:
            raise failures.pop()
        await asyncio.sleep(0.05)
        await complete(Prompt(({"role": "user", "content": "Solve."},), {}))

    model, arguments = pi_run(run_pi)
    config = run_config.model_copy(update={"concurrency": 3, "source_limit": None, "task_machine": machine_runtime()})
    output = str(tmp_path / "results")
    with pytest.raises(EvaluationInfrastructureError) as first:
        await run_evaluation((corpus,), output, config, model, **arguments)
    first_outcomes = finished_outcomes(output)
    await run_evaluation((corpus,), output, config, model, **arguments)

    assert first_outcomes == ["graded", "graded", "infra_error"]
    assert finished_outcomes(output) == ["graded", "graded", "graded", "infra_error"]
    assert task_worker.pass_wait(first.value) == task_worker.RETRY_WAIT


@pytest.mark.asyncio
async def test_an_overlapping_model_request_in_every_first_attempt_is_retried_without_stopping_the_run(
    tmp_path, run_config
):
    """Pi resends a slow turn's request when its HTTP client gives up, and the recorder refuses the second request."""
    names = tuple(f"episode/{index}" for index in range(evaluation.REPEATED_ERROR_ATTEMPTS))
    corpus = publish_episodes(tmp_path, names, PiAgent())
    resent: set[str] = set()

    async def run_pi(context, complete):
        prompt = Prompt(({"role": "user", "content": "Solve."},), {})
        name = context.task.context.events[0].content
        if name not in resent:
            resent.add(name)
            await asyncio.gather(complete(prompt), complete(prompt))
        await complete(prompt)

    _, arguments = pi_run(run_pi)

    async def model(request):
        # The first request is still running when the second one arrives.
        await asyncio.sleep(0.01)
        return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(5, 2))

    config = run_config.model_copy(update={"concurrency": 1, "source_limit": None, "task_machine": machine_runtime()})
    output = str(tmp_path / "results")
    with pytest.raises(EvaluationInfrastructureError) as first:
        await run_evaluation((corpus,), output, config, model, **arguments)

    count = evaluation.REPEATED_ERROR_ATTEMPTS
    assert (first.value.attempts, first.value.failures, first.value.transient_failures) == (count, count, count)
    assert task_worker.pass_wait(first.value) == task_worker.OUTAGE_WAIT
    assert finished_outcomes(output) == ["infra_error"] * count
    await run_evaluation((corpus,), output, config, model, **arguments)
    assert finished_outcomes(output) == ["graded"] * count + ["infra_error"] * count


class CheckedHarness(AgentHarness):
    """An agent harness whose check rejects every task."""

    def check(self, task, limits):
        raise UnsupportedTask("The task has more than one user instruction")


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["check", "run"])
async def test_a_task_the_harness_cannot_run_is_invalid_without_stopping_the_run(tmp_path, run_config, where):
    corpus = publish_episodes(tmp_path, ("episode/a", "episode/b"), PiAgent())
    failures = [UnsupportedTask("The task has more than one user instruction")]

    async def run_pi(context, complete):
        if failures:
            raise failures.pop()
        await complete(Prompt(({"role": "user", "content": "Solve."},), {}))

    model, arguments = pi_run(run_pi)
    if where == "check":
        arguments["harnesses"] = {"pi": lambda _agent, _budget: CheckedHarness(run_pi)}
    config = run_config.model_copy(update={"concurrency": 1, "source_limit": None, "task_machine": machine_runtime()})
    output = str(tmp_path / "results")
    await run_evaluation((corpus,), output, config, model, **arguments)
    await run_evaluation((corpus,), output, config, model, **arguments)

    expected = ["invalid_task", "invalid_task"] if where == "check" else ["graded", "invalid_task"]
    assert finished_outcomes(output) == expected


@pytest.mark.asyncio
async def test_an_error_in_every_attempt_stops_the_run_after_the_first_repeated_attempts(tmp_path, run_config):
    count = evaluation.REPEATED_ERROR_ATTEMPTS + 4
    corpus = publish_episodes(tmp_path, tuple(f"episode/{index}" for index in range(count)), PiAgent())

    async def run_pi(context, complete):
        raise TypeError("run_pi() got an unexpected keyword argument")

    model, arguments = pi_run(run_pi)
    config = run_config.model_copy(update={"concurrency": 1, "source_limit": None, "task_machine": machine_runtime()})
    output = str(tmp_path / "results")
    with pytest.raises(ExceptionGroup) as stopped:
        await run_evaluation((corpus,), output, config, model, **arguments)

    [error] = stopped.value.subgroup(RepeatedAttemptError).exceptions
    assert isinstance(error.__cause__, TypeError)
    assert finished_outcomes(output) == ["infra_error"] * evaluation.REPEATED_ERROR_ATTEMPTS


@pytest.mark.asyncio
async def test_final_pass_seals_partial_archive_within_infra_limit_and_retry_tail_does_not_abort(tmp_path, run_config):
    corpus = publish_episodes(tmp_path, tuple(f"episode/{index}" for index in range(8)), PiAgent())
    failing = {"episode/6", "episode/7"}

    async def run_pi(context, complete):
        if context.task.context.events[0].content in failing:
            raise TypeError("persistent task-specific bug")
        await complete(Prompt(({"role": "user", "content": "Solve."},), {}))

    model, arguments = pi_run(run_pi)
    config = run_config.model_copy(update={"concurrency": 1, "source_limit": None, "task_machine": machine_runtime()})
    output = str(tmp_path / "results")

    # Pass 1 (non-final) still raises even when within budget so retries always run first.
    with pytest.raises(EvaluationInfrastructureError) as pass1:
        await run_evaluation(
            (corpus,), output, config, model, **arguments, final_pass=False, max_infra_failure_fraction=0.25
        )
    assert (pass1.value.attempts, pass1.value.failures) == (8, 2)
    assert not ReadView(output).is_sealed()

    # Under strict 0.0 tolerance, a retry pass whose attempts all fail with one unexpected error still stops early.
    with pytest.raises(RepeatedAttemptError):
        await run_evaluation(
            (corpus,), output, config, model, **arguments, final_pass=True, max_infra_failure_fraction=0.0
        )
    assert not ReadView(output).is_sealed()

    # With a positive tolerance, the 2-item retry tail does not abort on RepeatedAttemptError,
    # still rejects when 2/8 (25%) exceeds a 10% cap, and seals once within a 25% cap.
    with pytest.raises(EvaluationInfrastructureError) as too_tight:
        await run_evaluation(
            (corpus,), output, config, model, **arguments, final_pass=True, max_infra_failure_fraction=0.10
        )
    assert (too_tight.value.attempts, too_tight.value.failures) == (2, 2)
    assert not ReadView(output).is_sealed()

    await run_evaluation((corpus,), output, config, model, **arguments, final_pass=True, max_infra_failure_fraction=0.25)
    assert ReadView(output).is_sealed()
    assert sorted(row["outcome"] for row in terminal_attempts(ReadView(output)).values()) == (
        ["graded"] * 6 + ["infra_error"] * 2
    )


@pytest.mark.asyncio
async def test_final_pass_rejects_chat_archive_exceeding_infra_limit_and_seals_within_limit(tmp_path, run_config):
    corpus = publish_policy_corpus(tmp_path, [{"prompt": "p0"}, {"prompt": "p1"}, {"prompt": "p2"}, {"prompt": "p3"}])

    async def flaky_model(request):
        if request.messages[-1]["content"] == "p3":
            raise openai.APIConnectionError(request=httpx.Request("POST", "http://solver.test/v1/chat/completions"))
        return ModelTurn({"role": "assistant", "content": r"\boxed{2}"}, (), (), None, "stop", usage=TokenUsage(3, 1))

    config = run_config.model_copy(
        update={"concurrency": 1, "source_limit": None, "verifier_machine": machine_runtime()}
    )
    factory = ShellSimMachineFactory()
    output = str(tmp_path / "results")

    # 1 of 4 (25%) exceeds 10% cap -> still fails on final pass without sealing.
    with pytest.raises(EvaluationInfrastructureError):
        await run_evaluation(
            (corpus,), output, config, flaky_model, factory=factory, final_pass=True, max_infra_failure_fraction=0.10
        )
    assert not ReadView(output).is_sealed()

    # Same archive with 25% cap seals cleanly on final pass.
    await run_evaluation(
        (corpus,), output, config, flaky_model, factory=factory, final_pass=True, max_infra_failure_fraction=0.25
    )
    assert ReadView(output).is_sealed()
    assert sorted(row["outcome"] for row in terminal_attempts(ReadView(output)).values()) == [
        "graded",
        "graded",
        "graded",
        "infra_error",
    ]


def test_execute_with_retries_retries_before_sealing_admissible_partial_archive(tmp_path, run_config, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    tokenizer_dir = tmp_path / "tokenizer"
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<bos>": 0, "<eos>": 1, "a": 2}, unk_token="<eos>")),
        bos_token="<bos>",
        eos_token="<eos>",
        chat_template="{% for message in messages %}{{ message['content'] }}{% endfor %}",
    ).save_pretrained(tokenizer_dir)
    corpus = publish_colors_corpus(
        tmp_path,
        "retry-seal",
        questions=("p0", "p1", "p2", "p3"),
        trials=TrialPolicy(count=1, seed=None),
    )

    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = body["messages"][-1]["content"]
            requests.append(prompt)
            choices = (
                []
                if prompt == "p3"
                else [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "red"}}]
            )
            payload = json.dumps(
                {
                    "id": f"resp-{len(requests)}",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "fixture",
                    "choices": choices,
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    sleeps: list[float] = []
    monkeypatch.setattr(task_worker.time, "sleep", sleeps.append)
    config = run_config.model_copy(
        update={
            "concurrency": 1,
            "source_limit": None,
            "deployment": ShellboxConfig(order=(Backend.SHELLSIM,)),
            "model": run_config.model.model_copy(update={"tokenizer": str(tokenizer_dir), "tokenizer_revision": None}),
        }
    )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1"

        sealed_output = str(tmp_path / "sealed")
        task_worker.execute_with_retries(
            (corpus,),
            sealed_output,
            config,
            endpoint,
            "test-key",
            None,
            max_attempts=3,
            max_infra_failure_fraction=0.25,
        )
        assert ReadView(sealed_output).is_sealed()
        assert sleeps == [task_worker.RETRY_WAIT, task_worker.RETRY_WAIT]
        assert Counter(requests) == {"p0": 1, "p1": 1, "p2": 1, "p3": 3}
        assert sorted(row["outcome"] for row in terminal_attempts(ReadView(sealed_output)).values()) == [
            "graded",
            "graded",
            "graded",
            "infra_error",
        ]

        requests.clear()
        sleeps.clear()
        unsealed_output = str(tmp_path / "unsealed")
        with pytest.raises(EvaluationInfrastructureError):
            task_worker.execute_with_retries(
                (corpus,),
                unsealed_output,
                config,
                endpoint,
                "test-key",
                None,
                max_attempts=2,
                max_infra_failure_fraction=0.10,
            )
        assert not ReadView(unsealed_output).is_sealed()
        assert sleeps == [task_worker.RETRY_WAIT]
        assert Counter(requests) == {"p0": 1, "p1": 1, "p2": 1, "p3": 2}
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("judge_endpoint", "transient", "wait"),
    [("always-503", 3, "OUTAGE_WAIT"), ("always-400", 0, "RETRY_WAIT"), ("always-408", 0, "RETRY_WAIT")],
    indirect=["judge_endpoint"],
    ids=["judge-down", "judge-rejects", "judge-times-out"],
)
async def test_only_a_pass_whose_judge_was_down_waits_for_the_outage(
    tmp_path, run_config, judge_endpoint, transient, wait
):
    corpus = publish_policy_corpus(
        tmp_path, [{"prompt": "first"}, {"prompt": "second"}, {"prompt": "third"}], converter=convert_judged_row
    )
    _requests, connection, _kind = judge_endpoint
    config = run_config.model_copy(
        update={
            "source_limit": None,
            "judge": JudgeIdentity(deployment="fixture", models={"judge": "judge-revision"}, default_model="judge"),
        }
    )

    async def model(_request):
        return ModelTurn({"role": "assistant", "content": r"\boxed{2}"}, (), (), None, "stop", usage=TokenUsage(3, 1))

    with pytest.raises(EvaluationInfrastructureError) as failed:
        await run_evaluation((corpus,), str(tmp_path / "results"), config, model, judge_connection=connection)

    assert (failed.value.attempts, failed.value.transient_failures) == (3, transient)
    assert task_worker.pass_wait(failed.value) == getattr(task_worker, wait)


@pytest.mark.asyncio
async def test_a_pass_that_mostly_failed_transiently_waits_for_the_outage(tmp_path, run_config):
    corpus = publish_episodes(tmp_path, ("episode/a", "episode/b", "episode/c"), PiAgent())

    async def run_pi(context, complete):
        await complete(Prompt(({"role": "user", "content": "Solve."},), {}))

    async def unreachable(request):
        raise openai.APIConnectionError(request=httpx.Request("POST", "http://solver.test/v1/chat/completions"))

    _model, arguments = pi_run(run_pi)
    config = run_config.model_copy(update={"concurrency": 3, "source_limit": None, "task_machine": machine_runtime()})
    with pytest.raises(EvaluationInfrastructureError) as failed:
        await run_evaluation((corpus,), str(tmp_path / "results"), config, unreachable, **arguments)

    assert (failed.value.attempts, failed.value.transient_failures) == (3, 3)
    assert task_worker.pass_wait(failed.value) == task_worker.OUTAGE_WAIT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error_type", "message", "status_code"),
    [
        ("DaytonaError", "Failed to execute command: <!doctype html><title>Example Domain</title>", 405),
        ("DaytonaAuthenticationError", "Failed to execute command: ", 401),
    ],
    ids=["web-page", "unauthenticated"],
)
async def test_a_daytona_toolbox_lost_during_an_episode_fails_only_that_attempt(
    tmp_path, run_config, error_type, message, status_code
):
    daytona = pytest.importorskip("daytona")
    daytona_machine = pytest.importorskip("shellbox.backends.daytona.machine")
    corpus = publish_episodes(tmp_path, ("episode/solve",), PiAgent())
    toolbox_error = getattr(daytona, error_type)(message, status_code=status_code)

    class Toolbox:
        async def exec(self, command, **kwargs):
            raise toolbox_error

    async def refresh_data(request_timeout=None):
        pass

    class DaytonaFactory(ShellSimMachineFactory):
        async def create(self, spec):
            sandbox = SimpleNamespace(
                id="sandbox", state=daytona.SandboxState.STARTED, process=Toolbox(), refresh_data=refresh_data
            )
            return daytona_machine.DaytonaMachine(sandbox, spec, AsyncExitStack())

    episodes = []

    async def run_pi(context, complete):
        episodes.append(context.rollout_id)
        if len(episodes) == 1:
            # Like a terminal session, the agent's cleanup runs a command on the machine after the failure.
            context.cleanup.push("agent_session", lambda: context.machine.run(Command(("tmux", "kill-server"))))
            await context.machine.run(Command(("tmux", "send-keys", "ls")))
        await complete(Prompt(({"role": "user", "content": "Solve."},), {}))

    async def model(request):
        return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(5, 2))

    config = run_config.model_copy(update={"concurrency": 1, "source_limit": None, "task_machine": machine_runtime()})
    arguments = {
        "factory": DaytonaFactory(),
        "harnesses": {"pi": lambda _agent, _budget: AgentHarness(run_pi)},
    }
    output = str(tmp_path / "results")
    with pytest.raises(EvaluationInfrastructureError):
        await run_evaluation((corpus,), output, config, model, **arguments)
    await run_evaluation((corpus,), output, config, model, **arguments)

    outcomes = [row["outcome"] for row in ReadView(output).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert outcomes == ["infra_error", "graded"]


@pytest.mark.asyncio
async def test_a_stored_daytona_failure_keeps_its_request_sandbox_phase_and_elapsed_time(tmp_path, run_config):
    daytona = pytest.importorskip("daytona")
    daytona_machine = pytest.importorskip("shellbox.backends.daytona.machine")
    corpus = publish_episodes(tmp_path, ("episode/solve",), PiAgent())
    rejection = daytona.DaytonaValidationError(
        "Failed to execute command: https://user:token@proxy.example/",
        status_code=400,
        headers={"Content-Type": "application/json", "X-Request-Id": "req-7f3a"},
    )

    class Toolbox:
        async def exec(self, command, **kwargs):
            raise rejection

    async def refresh_data(request_timeout=None):
        pass

    class DaytonaFactory(ShellSimMachineFactory):
        async def create(self, spec):
            sandbox = SimpleNamespace(
                id="sandbox-1", state=daytona.SandboxState.STARTED, process=Toolbox(), refresh_data=refresh_data
            )
            return daytona_machine.DaytonaMachine(sandbox, spec, AsyncExitStack())

    async def run_pi(context, complete):
        await context.machine.run(Command(("ls",)))

    async def model(request):
        raise AssertionError("the episode fails before its first request")

    config = run_config.model_copy(update={"concurrency": 1, "source_limit": None, "task_machine": machine_runtime()})
    output = str(tmp_path / "results")
    with pytest.raises(EvaluationInfrastructureError):
        await run_evaluation(
            (corpus,),
            output,
            config,
            model,
            factory=DaytonaFactory(),
            harnesses={"pi": lambda _agent, _budget: AgentHarness(run_pi)},
        )

    reader = ReadView(output)
    [row] = [row for row in reader.iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    failure = json.loads(reader.read_blob(row["result_blob"]))["failure"]
    assert (failure["exception_type"], failure["cause_type"]) == ("MachineOperationFailed", "DaytonaValidationError")
    assert failure["provider_status_code"] == 400
    diagnostics = failure["diagnostics"]
    assert diagnostics["provider_elapsed"] >= 0
    assert {key: diagnostics[key] for key in diagnostics.keys() - {"provider_elapsed"}} == {
        "provider_sdk_call": "unknown",
        "provider_request_id": "req-7f3a",
        "provider_operation": "run",
        "sandbox_id": "sandbox-1",
        "sandbox_state": "started",
        "error": "Machine provider operation failed",
    }


@pytest.mark.asyncio
async def test_a_fixed_item_subset_spans_corpora_and_rejects_rows_no_corpus_has(tmp_path, published_corpora, run_config):
    requests = []

    async def model(request):
        requests.append(request)
        return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(3, 1))

    colors, paints = published_corpora
    config = run_config.model_copy(update={"source_limit": None, "source_rows": ("rows.jsonl:1",)})
    output = str(tmp_path / "subset")
    await run_evaluation((colors, paints), output, config, model)
    rows = [row for row in ReadView(output).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert {row["source_row"] for row in rows} == {"rows.jsonl:1"}
    assert len({row["dataset"] for row in rows}) == 2

    # A listed row that no corpus holds stops the run before any of the listed rows that exist is sent.
    requests.clear()
    unknown = config.model_copy(update={"source_rows": ("rows.jsonl:1", "rows.jsonl:9")})
    with pytest.raises(ExceptionGroup) as failure:
        await run_evaluation((colors, paints), str(tmp_path / "unknown"), unknown, model)
    assert failure.group_contains(KeyError, match="rows.jsonl:9")
    assert requests == []
    assert not os.path.exists(tmp_path / "unknown") or not list(
        ReadView(str(tmp_path / "unknown")).iter_rows(SELECTIONS_TABLE)
    )


class RecordingFactory(ShellSimMachineFactory):
    """ShellSim machines that record the spec each was created with."""

    def __init__(self):
        super().__init__()
        self.created: list[MachineSpec] = []

    async def create(self, spec):
        self.created.append(spec)
        return await super().create(spec)


def convert_separately_graded_episode_row(row: RawRow, context: ConversionContext):
    task = convert_episode_row(row, context)
    grader = ScriptGrader(
        argv=("sh", "-c", "true"),
        reward=ExitCodeReward(),
        placement=GraderMachine(
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.SHELL_SIMULATOR, package_spec=PackageSpec()
            )
        ),
    )
    return task.model_copy(update={"grader": grader})


@pytest.mark.asyncio
async def test_a_separate_grader_gets_the_task_s_resources(tmp_path, run_config):
    corpus = publish_episodes(tmp_path, ("episode/solve",), ShellAgent(), convert=convert_separately_graded_episode_row)

    async def model(request):
        return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(5, 2))

    factory = RecordingFactory()
    config = run_config.model_copy(
        update={
            "source_limit": None,
            "task_machine": machine_runtime(),
            "verifier_machine": machine_runtime(),
        }
    )
    output = str(tmp_path / "results")
    await run_evaluation(
        (corpus,),
        output,
        config,
        model,
        factory=factory,
        harnesses={"shell": lambda _agent, _budget: ShellHarness(command_timeout=None)},
    )

    finished = [row for row in ReadView(output).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert [row["outcome"] for row in finished] == ["graded"]
    # The episode sets 512 MB; the agent's machine denies network as the task does, the grader as the run does.
    assert [(spec.memory_mb, spec.network) for spec in factory.created] == [
        (512, NetworkPolicy.DENY),
        (512, config.verifier_machine.network),
    ]


class LostGraderFactory(ShellSimMachineFactory):
    """ShellSim machines whose first two grader machines fail to start on the provider's side.

    With one attempt at a time, each episode creates its agent's machine and then its grader's.
    """

    def __init__(self):
        super().__init__()
        self.calls = 0

    async def create(self, spec):
        self.calls += 1
        if self.calls in (2, 4):
            raise MachineTerminated("Daytona sandbox entered build_failed while starting: context canceled")
        return await super().create(spec)


@pytest.mark.asyncio
async def test_a_grader_machine_lost_while_starting_is_retried_on_resume(tmp_path, run_config):
    # Two lost graders: if MachineTerminated were not retryable, the repeated error would stop the run instead.
    corpus = publish_episodes(
        tmp_path, ("episode/solve", "episode/solve again"), ShellAgent(), convert=convert_separately_graded_episode_row
    )

    async def model(request):
        return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(5, 2))

    config = run_config.model_copy(
        update={
            "source_limit": None,
            "concurrency": 1,
            "task_machine": machine_runtime(),
            "verifier_machine": machine_runtime(),
        }
    )
    arguments = {
        "factory": LostGraderFactory(),
        "harnesses": {"shell": lambda _agent, _budget: ShellHarness(command_timeout=None)},
    }
    output = str(tmp_path / "results")
    with pytest.raises(EvaluationInfrastructureError):
        await run_evaluation((corpus,), output, config, model, **arguments)
    await run_evaluation((corpus,), output, config, model, **arguments)

    finished = [row for row in ReadView(output).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert sorted(row["outcome"] for row in finished) == ["graded", "graded", "infra_error", "infra_error"]


class FullDiskFactory(ShellSimMachineFactory):
    """ShellSim machines whose first creation finds the disk full."""

    def __init__(self):
        super().__init__()
        self.failures = 1

    async def create(self, spec):
        if self.failures:
            self.failures -= 1
            raise MachineDiskFull("The sandbox is full")
        return await super().create(spec)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent_failure", "outcomes"),
    [
        (None, ["infra_error", "graded"]),
        (MachineDiskFull("The sandbox is full"), ["submission_failure"]),
        (CommandOutputLost("Failed to measure command output: cannot open /tmp/out"), ["submission_failure"]),
    ],
    ids=["disk-full-before-the-agent", "disk-filled-by-the-agent", "output-lost-during-the-episode"],
)
async def test_a_broken_machine_is_retried_only_when_it_broke_before_the_agent_ran(
    tmp_path, run_config, agent_failure, outcomes
):
    corpus = publish_episodes(tmp_path, ("episode/solve",), PiAgent())

    async def run_pi(context, complete):
        if agent_failure is not None:
            raise agent_failure
        await complete(Prompt(({"role": "user", "content": "Solve."},), {}))

    async def model(request):
        return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(5, 2))

    config = run_config.model_copy(update={"concurrency": 1, "source_limit": None, "task_machine": machine_runtime()})
    arguments = {
        "factory": FullDiskFactory() if agent_failure is None else ShellSimMachineFactory(),
        "harnesses": {"pi": lambda _agent, _budget: AgentHarness(run_pi)},
    }
    output = str(tmp_path / "results")
    if agent_failure is None:
        with pytest.raises(EvaluationInfrastructureError):
            await run_evaluation((corpus,), output, config, model, **arguments)
    await run_evaluation((corpus,), output, config, model, **arguments)

    finished = [row for row in ReadView(output).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert [row["outcome"] for row in finished] == outcomes


def rejecting_model(rejected_request, status, command="echo", calls=None, *, message=None):
    """Answer each episode with a call that runs ``command`` and then a reply; reject the ``rejected_request``-th
    request, counting from 0, with ``status``. Also return the provider's error body."""
    provider_error = {
        "message": message or "Assistant message must have a string or a list of tool calls",
        "code": status,
    }

    async def model(request):
        observations = sum(message["role"] == "tool" for message in request.messages)
        if calls is not None:
            calls.append(observations)
        if observations == rejected_request:
            response = httpx.Response(status, request=httpx.Request("POST", "http://fixture.test/v1/chat/completions"))
            raise openai.APIStatusError("rejected", response=response, body=provider_error)
        if observations:
            return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(5, 2))
        arguments = json.dumps({"command": command})
        call = {"id": "write", "type": "function", "function": {"name": "shell", "arguments": arguments}}
        message = {"role": "assistant", "content": "", "tool_calls": [call]}
        return ModelTurn(message, (), (), None, "tool_calls", usage=TokenUsage(5, 2))

    return model, provider_error


SHELL_EPISODE_ARGUMENTS = {"harnesses": {"shell": lambda _agent, _budget: ShellHarness(command_timeout=None)}}
SCORE_PATH = "/tmp/score"


def convert_score_file_episode_row(row: RawRow, context: ConversionContext):
    task = convert_episode_row(row, context)
    grader = ScriptGrader(argv=("cat", SCORE_PATH), cwd=None, placement=AgentMachine(), answer_path=None)
    return task.model_copy(update={"grader": grader, "answer_type": AnswerType.WORKSPACE_STATE})


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 413, 422, 500])
async def test_an_episode_whose_later_request_is_rejected_is_infra_and_retryable(tmp_path, run_config, status):
    corpus = publish_episodes(tmp_path, ("episode/rejected",), ShellAgent(), convert=convert_score_file_episode_row)
    calls = []
    rejecting, provider_error = rejecting_model(1, status, f"echo 0.7 > {SCORE_PATH}", calls)
    succeeding, _ = rejecting_model(99, status, f"echo 1 > {SCORE_PATH}", calls)
    state = {"reject": True}

    async def model(request):
        return await (rejecting if state["reject"] else succeeding)(request)

    config = run_config.model_copy(update={"source_limit": None, "task_machine": machine_runtime()})
    arguments = {"factory": ShellSimMachineFactory(), **SHELL_EPISODE_ARGUMENTS}
    output = str(tmp_path / "results")
    with pytest.raises(EvaluationInfrastructureError):
        await run_evaluation((corpus,), output, config, model, **arguments)

    reader = ReadView(output)
    (failed,) = [row for row in reader.iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    raw = json.loads(reader.read_blob(failed["result_blob"]))
    assert failed["outcome"] == "infra_error"
    assert raw["grade"]["reward"] is None
    assert raw["grade"]["status"] == "infra_error"
    assert raw["failure_evidence"] == {"provider_error": provider_error}
    (sample_row,) = list(reader.iter_rows(ARCHIVE_SAMPLES_TABLE))
    sample = sample_from_archive_row(sample_row)
    assert sample.grading.score is None
    assert sample.metrics == {}

    state["reject"] = False
    await run_evaluation((corpus,), output, config, model, **arguments)

    finished = [row for row in ReadView(output).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert [row["outcome"] for row in finished] == ["infra_error", "graded"]
    final = json.loads(ReadView(output).read_blob(finished[-1]["result_blob"]))
    assert final["grade"]["reward"] == 1.0


@pytest.mark.asyncio
async def test_a_model_timeout_after_a_response_is_infra_and_retryable(tmp_path, run_config):
    corpus = publish_episodes(tmp_path, ("episode/timeout",), ShellAgent(), convert=convert_score_file_episode_row)
    succeeding, _ = rejecting_model(99, 400, f"echo 1 > {SCORE_PATH}")
    state = {"timeout": True}

    async def model(request):
        if not state["timeout"]:
            return await succeeding(request)
        observations = sum(message["role"] == "tool" for message in request.messages)
        if observations == 0:
            arguments = json.dumps({"command": f"echo 0.7 > {SCORE_PATH}"})
            call = {"id": "write", "type": "function", "function": {"name": "shell", "arguments": arguments}}
            message = {"role": "assistant", "content": "", "tool_calls": [call]}
            return ModelTurn(message, (), (), None, "tool_calls", usage=TokenUsage(5, 2))
        raise TimeoutError("model turn deadline expired")

    config = run_config.model_copy(update={"source_limit": None, "task_machine": machine_runtime()})
    arguments = {"factory": ShellSimMachineFactory(), **SHELL_EPISODE_ARGUMENTS}
    output = str(tmp_path / "results")
    with pytest.raises(EvaluationInfrastructureError):
        await run_evaluation((corpus,), output, config, model, **arguments)

    reader = ReadView(output)
    (failed,) = [row for row in reader.iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    raw = json.loads(reader.read_blob(failed["result_blob"]))
    assert failed["outcome"] == "infra_error"
    assert raw["grade"]["reward"] is None
    (sample_row,) = list(reader.iter_rows(ARCHIVE_SAMPLES_TABLE))
    sample = sample_from_archive_row(sample_row)
    assert sample.grading.score is None
    assert sample.metrics == {}

    state["timeout"] = False
    await run_evaluation((corpus,), output, config, model, **arguments)
    finished = [row for row in ReadView(output).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert [row["outcome"] for row in finished] == ["infra_error", "graded"]
    final = json.loads(ReadView(output).read_blob(finished[-1]["result_blob"]))
    assert final["grade"]["reward"] == 1.0


@pytest.mark.asyncio
async def test_vllm_serialization_error_disregards_the_grade_of_partial_agent_work(tmp_path, run_config):
    corpus = publish_episodes(tmp_path, ("episode/rejected",), ShellAgent(), convert=convert_score_file_episode_row)
    model, provider_error = rejecting_model(
        1,
        400,
        f"echo 1 > {SCORE_PATH}",
        message="cannot pickle 'pydantic_core._pydantic_core.ValidatorIterator' object",
    )
    config = run_config.model_copy(update={"source_limit": None, "task_machine": machine_runtime()})
    output = str(tmp_path / "results")

    with pytest.raises(EvaluationInfrastructureError):
        await run_evaluation(
            (corpus,), output, config, model, factory=ShellSimMachineFactory(), **SHELL_EPISODE_ARGUMENTS
        )

    reader = ReadView(output)
    (finished,) = [row for row in reader.iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    raw = json.loads(reader.read_blob(finished["result_blob"]))
    assert finished["outcome"] == "infra_error"
    assert raw["grade"]["reward"] is None
    assert raw["failure_evidence"] == {"provider_error": provider_error}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rejected_request", "status"),
    [(0, 400), (1, 401), (1, 404)],
    ids=["first-request", "authentication-after-an-answer", "not-found-after-an-answer"],
)
async def test_a_rejected_first_request_or_a_provider_error_stops_the_run(
    tmp_path, run_config, rejected_request, status
):
    corpus = publish_episodes(tmp_path, ("episode/rejected",), ShellAgent())
    model, _ = rejecting_model(rejected_request, status)
    config = run_config.model_copy(update={"source_limit": None, "task_machine": machine_runtime()})
    output = str(tmp_path / "results")
    with pytest.raises(ExceptionGroup) as stopped:
        await run_evaluation(
            (corpus,),
            output,
            config,
            model,
            factory=ShellSimMachineFactory(),
            **SHELL_EPISODE_ARGUMENTS,
        )
    assert stopped.value.subgroup(openai.APIStatusError) is not None
    terminal = [row["outcome"] for row in ReadView(output).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert terminal == ["infra_error"]


GRADER_ARGV = ("sh", "-c", "echo 1")


def convert_machine_graded_episode_row(row: RawRow, context: ConversionContext):
    task = convert_episode_row(row, context)
    grader = ScriptGrader(argv=GRADER_ARGV, cwd=None, placement=AgentMachine(), answer_path=None)
    return task.model_copy(update={"grader": grader, "answer_type": AnswerType.WORKSPACE_STATE})


class StuckGraderFactory(ShellSimMachineFactory):
    """ShellSim machines whose first grader command hangs, outlasts its timeout or loses its machine, or whose
    grading setup times out."""

    def __init__(self, failure):
        super().__init__()
        self.failure = failure

    async def create(self, spec):
        machine = await super().create(spec)
        run = machine.run

        async def grade(command):
            if self.failure == "setup-timeout" and command.argv[0] == "tar":
                self.failure = None
                return Result(None, b"", b"", False, False, ExitReason.TIMED_OUT)
            if command.argv != GRADER_ARGV or self.failure is None or self.failure == "setup-timeout":
                return await run(command)
            failure, self.failure = self.failure, None
            if failure == "hang":
                await asyncio.Future()
            if failure == "command-timeout":
                return Result(None, b"", b"", False, False, ExitReason.TIMED_OUT)
            raise MachineTerminated("The sandbox was deleted")

        machine.run = grade
        return machine


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "outcomes", "grading_failures"),
    [
        ("hang", ["submission_failure"], ["verifier_deadline"]),
        ("command-timeout", ["submission_failure"], ["grader_timeout"]),
        ("machine-lost", ["infra_error", "graded"], [None, None]),
        ("setup-timeout", ["infra_error", "graded"], ["timeout", None]),
    ],
)
async def test_a_verifier_timeout_fails_the_episode_unlike_a_lost_verifier(
    tmp_path, run_config, failure, outcomes, grading_failures
):
    corpus = publish_episodes(
        tmp_path, ("episode/solve",), ShellAgent(), convert=convert_machine_graded_episode_row, verifier_timeout=0.5
    )

    async def answer(request):
        return ModelTurn({"role": "assistant", "content": "red"}, (), (), None, "stop", usage=TokenUsage(5, 2))

    config = run_config.model_copy(update={"source_limit": None, "task_machine": machine_runtime()})
    arguments = {"factory": StuckGraderFactory(failure), **SHELL_EPISODE_ARGUMENTS}
    output = str(tmp_path / "results")
    if failure in ("machine-lost", "setup-timeout"):
        with pytest.raises(EvaluationInfrastructureError):
            await run_evaluation((corpus,), output, config, answer, **arguments)
    await run_evaluation((corpus,), output, config, answer, **arguments)

    reader = ReadView(output)
    finished = [row for row in reader.iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert [row["outcome"] for row in finished] == outcomes
    grades = [json.loads(reader.read_blob(row["result_blob"]))["grade"] for row in finished]
    assert grades[-1]["reward"] == (1.0 if failure in ("machine-lost", "setup-timeout") else 0.0)
    assert [grade["failure"] for grade in grades] == grading_failures


@pytest.mark.asyncio
async def test_a_provider_rejection_ignores_a_verifier_timeout(tmp_path, run_config):
    corpus = publish_episodes(
        tmp_path, ("episode/solve",), ShellAgent(), convert=convert_machine_graded_episode_row, verifier_timeout=0.5
    )
    model, _ = rejecting_model(1, 400)
    config = run_config.model_copy(update={"source_limit": None, "task_machine": machine_runtime()})
    arguments = {"factory": StuckGraderFactory("hang"), **SHELL_EPISODE_ARGUMENTS}
    output = str(tmp_path / "results")
    with pytest.raises(EvaluationInfrastructureError):
        await run_evaluation((corpus,), output, config, model, **arguments)

    reader = ReadView(output)
    (failed,) = [row for row in reader.iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    raw = json.loads(reader.read_blob(failed["result_blob"]))
    assert failed["outcome"] == "infra_error"
    assert raw["grade"]["reward"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("requested", "sent"), [(4096, 4096), (None, 8192), (16384, 8192)])
async def test_episode_requests_keep_a_smaller_output_limit_than_the_protocols(requested, sent):
    received = []

    async def model(request):
        received.append(request.options)

    options = {} if requested is None else {"max_tokens": requested}
    request = ModelRequest(({"role": "user", "content": "Summarize."},), {**options, "extra_body": {"a": 1}})
    await episode_turn(request, model=model, options={"max_tokens": 8192, "temperature": 0.6, "extra_body": {"b": 2}})

    assert received == [{"max_tokens": sent, "temperature": 0.6, "extra_body": {"a": 1, "b": 2}}]


def convert_ignoring_case(row: RawRow, _context: ConversionContext):
    task = exact_answer_task(row, prompt=row.data["question"], answers=("red",), ignore_case=True)
    return task.model_copy(update={"tags": ("eval",)})


COLORS = ("colors/0", "colors/1", "colors/2")


def publish_colors_corpus(
    tmp_path,
    name,
    *,
    converter=convert,
    questions=COLORS,
    trials=None,
    item=partial(chat_item, response_selection="combine"),
):
    """A colors corpus; trials default to three unseeded greedy trials, which send identical requests."""
    source = tmp_path / (name + "-source")
    source.mkdir()
    (source / "rows.jsonl").write_text("".join(json.dumps({"question": question}) + "\n" for question in questions))
    recipe = SourceRecipe(
        name="colors",
        version=name,
        source=SourceFiles("colors", "pinned", ("rows.jsonl",), SourceFormat.JSONL),
        convert=converter,
        rubric=None,
        controls=None,
        intended_use=IntendedUse.EVAL,
    )
    protocol = EvaluationProtocol(
        benchmark="colors",
        version="1",
        operation="chat_generation",
        sampling=Sampling(temperature=0, top_p=None, top_k=None, max_tokens=8, stop=(), chat_template_kwargs={}),
        trials=trials or TrialPolicy(count=3, seed=None),
        metrics=(Metric(name="accuracy", kind=MetricKind.BINARY, higher_is_better=True),),
        primary_metric="accuracy",
        summary=SummaryKind.MEAN,
    )
    output = tmp_path / (name + "-corpus")
    client = LocalClient()
    try:
        with ZephyrContext(
            client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "colors-chunks")
        ) as context:
            publish_evaluation_corpus(recipe, protocol, item, context, str(source), str(output))
    finally:
        client.shutdown()
    return str(output)


class ScriptedModel:
    """Answer each question with its message, or with the n-th of a list on the n-th request for it."""

    def __init__(self, messages):
        self.messages = messages
        self.asked = Counter()

    async def __call__(self, request):
        question = request.messages[-1]["content"]
        message = self.messages[question]
        if isinstance(message, list):
            message = message[self.asked[question]]
        self.asked[question] += 1
        message = message if isinstance(message, dict) else {"role": "assistant", "content": message}
        return ModelTurn(message, (), (), None, "stop", usage=TokenUsage(3, 1))


async def no_model(_request):
    raise ConnectionError("no endpoint")


def terminal_evidence(root):
    """The latest finished attempt row and raw evidence of each dataset, source row and trial."""
    reader = ReadView(root)
    return {
        key: (row, json.loads(reader.read_blob(row["result_blob"]))) for key, row in terminal_attempts(reader).items()
    }


def stored_run_identity(root):
    return run_identity(json.loads(ReadView(root).read_blob(RUN_OBJECT)))


def stored_text(raw):
    return raw["conversations"][0]["steps"][0]["turn"]["metadata"]["evaluation_raw_message"]["content"]


@pytest.mark.asyncio
async def test_reuse_answers_identical_requests_with_each_trial_s_own_stored_response(tmp_path, run_config):
    config = run_config.model_copy(update={"source_limit": None})
    strict = publish_colors_corpus(tmp_path, "strict")
    lenient = publish_colors_corpus(tmp_path, "lenient", converter=convert_ignoring_case)
    source, output = str(tmp_path / "stored"), str(tmp_path / "regraded")
    replies = ScriptedModel({question: ["red", "Red", "blue"] for question in COLORS})
    await run_evaluation((strict,), source, config, replies)
    refusing = ScriptedModel({})

    await run_evaluation((lenient,), output, config, refusing, reuse_from=source)

    assert not refusing.asked
    stored = {(row, trial): evidence for (_, row, trial), evidence in terminal_evidence(source).items()}
    assert Counter(stored_text(raw) for _, raw in stored.values()) == {"red": 3, "Red": 3, "blue": 3}
    for (_, source_row, trial), (attempt, raw) in terminal_evidence(output).items():
        stored_attempt, stored_raw = stored[source_row, trial]
        assert raw[REUSED_FROM_RUN] == {
            "root": source,
            "run": stored_run_identity(source),
            "result_blob": stored_attempt["result_blob"],
        }
        assert stored_text(raw) == stored_text(stored_raw)
        assert raw["grade"]["reward"] == float(stored_text(raw).lower() == "red")
        assert attempt["outcome"] == "graded"
        recorded = ("prompt_tokens", "completion_tokens", "stop_reason")
        assert [attempt[name] for name in recorded] == [stored_attempt[name] for name in recorded] == [3, 1, "stop"]


@pytest.mark.asyncio
async def test_reuse_asks_the_model_for_a_row_whose_prompt_changed(tmp_path, run_config):
    config = run_config.model_copy(update={"source_limit": None})
    strict = publish_colors_corpus(tmp_path, "strict")
    reworded = publish_colors_corpus(
        tmp_path, "reworded", converter=convert_ignoring_case, questions=("colors/0", "colors/1?", "colors/2")
    )
    source, output = str(tmp_path / "stored"), str(tmp_path / "regraded")
    await run_evaluation((strict,), source, config, ScriptedModel(dict.fromkeys(COLORS, "red")))
    model = ScriptedModel({"colors/1?": "red"})

    await run_evaluation((reworded,), output, config, model, reuse_from=source)

    assert model.asked == {"colors/1?": 3}
    evidence = terminal_evidence(output).values()
    assert {attempt["outcome"] for attempt, _ in evidence} == {"graded"}
    assert Counter(raw[REUSED_FROM_RUN] is not None for _, raw in evidence) == {True: 6, False: 3}


@pytest.mark.asyncio
async def test_reuse_reads_source_responses_concurrently_and_asks_the_model_where_none_completed(
    tmp_path, run_config, monkeypatch
):
    config = run_config.model_copy(update={"source_limit": None, "concurrency": 3})
    strict = publish_colors_corpus(tmp_path, "strict")
    lenient = publish_colors_corpus(tmp_path, "lenient", converter=convert_ignoring_case)
    source, output = str(tmp_path / "stored"), str(tmp_path / "regraded")
    replies = ScriptedModel(dict.fromkeys(COLORS, "red"))

    async def unreachable_for_one_row(request):
        if request.messages[-1]["content"] == "colors/1":
            raise ConnectionError("no endpoint")
        return await replies(request)

    with pytest.raises(EvaluationInfrastructureError):
        await run_evaluation((strict,), source, config, unreachable_for_one_row)
    model = ScriptedModel({"colors/1": "Red"})
    # Each of the 9 attempts reads one source result blob, and a read returns only once 3 reads are in flight.
    # Reads made one at a time, as on the event loop, break the barrier at its timeout and fail the run.
    barrier = threading.Barrier(config.concurrency, timeout=10)
    read_blob = ReadView.read_blob

    def read_blob_with_source_latency(view, name):
        if view.root == source and name != RUN_OBJECT:
            barrier.wait()
        return read_blob(view, name)

    with monkeypatch.context() as patch:
        patch.setattr(ReadView, "read_blob", read_blob_with_source_latency)
        await run_evaluation((lenient,), output, config, model, reuse_from=source)

    assert model.asked == {"colors/1": 3}
    evidence = terminal_evidence(output).values()
    assert {attempt["outcome"] for attempt, _ in evidence} == {"graded"}
    assert Counter(
        (stored_text(raw), raw[REUSED_FROM_RUN] is not None, attempt["completion_tokens"]) for attempt, raw in evidence
    ) == {("red", True, 1): 6, ("Red", False, 1): 3}


@pytest.mark.asyncio
async def test_reuse_asks_the_model_when_a_sampling_option_changed(tmp_path, run_config):
    config = run_config.model_copy(update={"source_limit": None})
    strict = publish_colors_corpus(tmp_path, "strict")
    lenient = publish_colors_corpus(tmp_path, "lenient", converter=convert_ignoring_case)
    source, output = str(tmp_path / "stored"), str(tmp_path / "regraded")
    await run_evaluation((strict,), source, config, ScriptedModel(dict.fromkeys(COLORS, "red")))
    seeded = config.model_copy(update={"seed": 7})
    model = ScriptedModel(dict.fromkeys(COLORS, "Red"))

    await run_evaluation((lenient,), output, seeded, model, reuse_from=source)

    assert model.asked == dict.fromkeys(COLORS, 3)
    for attempt, raw in terminal_evidence(output).values():
        assert raw[REUSED_FROM_RUN] is None
        assert (stored_text(raw), raw["grade"]["reward"], attempt["completion_tokens"]) == ("Red", 1, 1)


@pytest.mark.asyncio
async def test_reuse_records_the_source_run_outside_the_run_identity(tmp_path, run_config):
    strict = publish_colors_corpus(tmp_path, "strict")
    lenient = publish_colors_corpus(tmp_path, "lenient", converter=convert_ignoring_case)
    source, output, fresh = (str(tmp_path / name) for name in ("stored", "regraded", "fresh"))
    red = dict.fromkeys(COLORS, "red")
    await run_evaluation((strict,), source, run_config, ScriptedModel(red))
    await run_evaluation((lenient,), fresh, run_config, ScriptedModel(red))

    await run_evaluation((lenient,), output, run_config, no_model, reuse_from=source)
    # A resume that names no source keeps the record.
    await run_evaluation((lenient,), output, run_config, no_model)

    regraded = json.loads(ReadView(output).read_blob(RUN_OBJECT))
    assert regraded[RESPONSE_SOURCES] == [
        {
            "root": source,
            "run": stored_run_identity(source),
        }
    ]
    assert regraded["driver_revision"] == evaluation.EVALUATION_EXECUTION_REVISION
    assert RESPONSE_SOURCES not in json.loads(ReadView(fresh).read_blob(RUN_OBJECT))
    assert run_identity(regraded) == stored_run_identity(fresh)


@pytest.mark.asyncio
async def test_reuse_rejects_a_source_stored_by_another_execution_revision(tmp_path, run_config, monkeypatch):
    strict = publish_colors_corpus(tmp_path, "strict")
    source, output = str(tmp_path / "stored"), str(tmp_path / "regraded")
    with monkeypatch.context() as older:
        older.setattr(evaluation, "EVALUATION_EXECUTION_REVISION", "older-driver")
        await run_evaluation((strict,), source, run_config, ScriptedModel(dict.fromkeys(COLORS, "red")))

    with pytest.raises(ValueError, match="execution revision"):
        await run_evaluation((strict,), output, run_config, no_model, reuse_from=source)

    assert ReadView(output).read_blob(RUN_OBJECT) is None


@pytest.mark.asyncio
async def test_reuse_rejects_a_source_run_of_another_model(tmp_path, run_config):
    strict = publish_colors_corpus(tmp_path, "strict")
    source, output = str(tmp_path / "stored"), str(tmp_path / "regraded")
    await run_evaluation((strict,), source, run_config, ScriptedModel(dict.fromkeys(COLORS, "red")))
    other = run_config.model_copy(update={"model": run_config.model.model_copy(update={"revision": "other-commit"})})

    with pytest.raises(ValueError, match="same model identity"):
        await run_evaluation((strict,), output, other, no_model, reuse_from=source)

    assert ReadView(output).read_blob(RUN_OBJECT) is None


@pytest.mark.asyncio
async def test_reuse_selects_the_graded_text_with_the_new_corpus_response_policy(tmp_path, run_config):
    single = TrialPolicy(count=1, seed=None)
    combined = publish_colors_corpus(tmp_path, "combined", trials=single)
    final = publish_colors_corpus(
        tmp_path, "final", trials=single, item=partial(chat_item, response_selection="final_or_complete_reasoning")
    )
    source, output = str(tmp_path / "stored"), str(tmp_path / "regraded")
    message = {"role": "assistant", "content": "red", "reasoning_content": "Maybe blue."}
    await run_evaluation((combined,), source, run_config, ScriptedModel(dict.fromkeys(COLORS, message)))

    await run_evaluation((final,), output, run_config, no_model, reuse_from=source)

    assert {raw["grade"]["reward"] for _, raw in terminal_evidence(source).values()} == {0}
    assert {raw["grade"]["reward"] for _, raw in terminal_evidence(output).values()} == {1}


@pytest.mark.asyncio
async def test_mixed_reuse_regrades_generations_and_rescores_likelihoods(tmp_path, mixed_corpora, run_config):
    endpoint = MixedEndpoint()
    tokenizer = CharacterTokenizer()
    config = run_config.model_copy(
        update={"source_limit": None, "concurrency": 3, "verifier_machine": machine_runtime()}
    )
    source, output = str(tmp_path / "stored"), str(tmp_path / "regraded")
    async with openai.AsyncOpenAI(
        api_key="test",
        base_url="http://fixture.test/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(endpoint.handle)),
    ) as client:
        arguments = dict(
            factory=ShellSimMachineFactory(),
            tokenizer=tokenizer,
            completion_model=CompletionModel(client, "fixture"),
            likelihood=VllmLikelihood(client, "fixture", tokenizer, 64, 0, None),
        )
        model = ChatModel(client, "fixture", 16)
        with pytest.raises(EvaluationInfrastructureError, match="raw evidence is saved"):
            await run_evaluation(mixed_corpora, source, config, model, **arguments)
        await run_evaluation(mixed_corpora, source, config, model, **arguments)
        before = len(endpoint.requests)

        await run_evaluation(mixed_corpora, output, config, model, reuse_from=source, **arguments)

        assert endpoint.requests[before:]
        assert all(isinstance(body.get("prompt"), list) for _, body in endpoint.requests[before:])
    stored, regraded = terminal_evidence(source), terminal_evidence(output)
    assert regraded.keys() == stored.keys()
    for key, (attempt, raw) in regraded.items():
        stored_attempt, stored_raw = stored[key]
        assert attempt["outcome"] == stored_attempt["outcome"]
        if "conversations" in raw:
            assert raw[REUSED_FROM_RUN]["result_blob"] == stored_attempt["result_blob"]
            assert (raw["grade"]["status"], raw["grade"]["reward"]) == (
                stored_raw["grade"]["status"],
                stored_raw["grade"]["reward"],
            )
            assert attempt["completion_tokens"] == stored_attempt["completion_tokens"]
        else:
            assert raw.get(REUSED_FROM_RUN) is None


@pytest.mark.asyncio
async def test_judged_reuse_keeps_retried_responses_in_the_source_and_the_regrade(tmp_path, run_config, judge_endpoint):
    corpus = publish_policy_corpus(
        tmp_path,
        [{"prompt": "explicit judge", "model": "source-judge"}, {"prompt": "default judge"}],
        converter=convert_judged_row,
    )
    _, connection, _ = judge_endpoint
    config = run_config.model_copy(
        update={
            "concurrency": 1,
            "source_limit": None,
            "judge": JudgeIdentity(
                deployment="fixture-deployment",
                models={"source-judge": "source-revision", "run-default": "default-revision"},
                default_model="run-default",
            ),
        }
    )
    model_requests = []

    async def model(request):
        model_requests.append(request)
        return ModelTurn({"role": "assistant", "content": r"\boxed{4}"}, (), (), None, "stop", usage=TokenUsage(10, 1))

    source, output = str(tmp_path / "stored"), str(tmp_path / "regraded")
    with pytest.raises(EvaluationInfrastructureError):
        await run_evaluation((corpus,), source, config, model, judge_connection=connection)
    await run_evaluation((corpus,), source, config, model, judge_connection=connection)
    unreachable = JudgeConnection("http://127.0.0.1:9/v1", "unreachable-key")

    with pytest.raises(EvaluationInfrastructureError, match="2 evaluation attempts failed"):
        await run_evaluation((corpus,), output, config, no_model, judge_connection=unreachable, reuse_from=source)
    await run_evaluation((corpus,), output, config, no_model, judge_connection=connection, reuse_from=source)

    assert len(model_requests) == 2
    stored = terminal_evidence(source)
    assert sorted(attempt["retry"] for attempt, _ in stored.values()) == [0, 1]
    for key, (attempt, raw) in terminal_evidence(output).items():
        assert (attempt["outcome"], attempt["retry"], attempt["completion_tokens"]) == ("graded", 1, 1)
        assert raw["reused_response_from_retry"] == 0
        assert raw[REUSED_FROM_RUN]["result_blob"] == stored[key][0]["result_blob"]


def commit_count(root):
    return json.loads((Path(root) / "HEAD").read_text())["sequence"]


@pytest.mark.asyncio
async def test_concurrent_attempts_share_commits(tmp_path, run_config):
    questions = tuple(f"colors/{index}" for index in range(12))
    config = run_config.model_copy(update={"source_limit": None, "concurrency": len(questions)})
    corpus = publish_colors_corpus(tmp_path, "many", questions=questions)
    output = str(tmp_path / "run")

    await run_evaluation((corpus,), output, config, ScriptedModel(dict.fromkeys(questions, "red")))

    evidence = terminal_evidence(output)
    assert len(evidence) == 3 * len(questions)
    assert {attempt["outcome"] for attempt, _ in evidence.values()} == {"graded"}
    # Committed one by one, the selections, started rows and terminal evidence would take three commits per attempt.
    assert commit_count(output) < len(evidence)


def write_blob(name, data, transaction):
    transaction.write_object(name, data)


def fail_write(_transaction):
    raise ValueError("unserializable evidence")


@contextmanager
def held_writer(root, **store_options):
    """A writer whose thread stays busy until the block's writes are queued, so they share one batch."""
    release = threading.Event()
    with DataStore.open(root, **store_options) as store, ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(release.wait)
        yield evaluation._EvaluationWriter(store, executor), release.set


@pytest.mark.asyncio
async def test_a_failing_write_fails_only_its_own_caller(tmp_path):
    root = str(tmp_path / "run")
    blobs = {f"evidence/{index}.json": bytes([index]) for index in range(5)}
    with held_writer(root) as (writer, release):
        writes = [writer.commit(partial(write_blob, name, data)) for name, data in blobs.items()]
        results = asyncio.gather(*writes[:2], writer.commit(fail_write), *writes[2:], return_exceptions=True)
        await asyncio.sleep(0)
        release()
        outcomes = await results

    assert [type(outcome) for outcome in outcomes] == [type(None)] * 2 + [ValueError] + [type(None)] * 3
    reader = ReadView(root)
    assert {name: reader.read_blob(name) for name in blobs} == blobs


@pytest.mark.asyncio
async def test_writes_over_the_transaction_budget_are_all_committed(tmp_path):
    root = str(tmp_path / "run")
    # Each small blob fits the budget alone but not with another; the large one fits no bounded transaction.
    blobs = {f"evidence/{index}.json": bytes([index]) * 600 for index in range(4)} | {"evidence/large.json": b"x" * 5000}
    with held_writer(root, max_buffer_bytes=1_000) as (writer, release):
        results = asyncio.gather(*(writer.commit(partial(write_blob, name, data)) for name, data in blobs.items()))
        await asyncio.sleep(0)
        release()
        await results

    reader = ReadView(root)
    assert {name: reader.read_blob(name) for name in blobs} == blobs


@pytest.mark.asyncio
async def test_a_write_whose_caller_is_cancelled_is_committed_before_the_store_closes(tmp_path):
    root = str(tmp_path / "run")
    with held_writer(root) as (writer, release):
        caller = asyncio.create_task(writer.commit(partial(write_blob, "evidence/terminal.json", b"graded")))
        await asyncio.sleep(0)
        caller.cancel()
        await asyncio.sleep(0)
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        release()

    assert ReadView(root).read_blob("evidence/terminal.json") == b"graded"


@pytest.mark.asyncio
async def test_reuse_reads_a_source_saved_before_attempts_recorded_stop_reasons(tmp_path, run_config):
    config = run_config.model_copy(update={"source_limit": None})
    strict = publish_colors_corpus(tmp_path, "strict")
    lenient = publish_colors_corpus(tmp_path, "lenient", converter=convert_ignoring_case)
    current, earlier, output = (str(tmp_path / name) for name in ("current", "earlier", "regraded"))
    await run_evaluation((strict,), current, config, ScriptedModel(dict.fromkeys(COLORS, "Red")))
    save_before_stop_reasons(current, earlier)
    refusing = ScriptedModel({})

    await run_evaluation((lenient,), output, config, refusing, reuse_from=earlier)

    assert not refusing.asked
    evidence = terminal_evidence(output).values()
    assert {(attempt["outcome"], attempt["stop_reason"], raw["grade"]["reward"]) for attempt, raw in evidence} == {
        ("graded", "stop", 1)
    }


def test_episode_limits_extends_finite_model_turn_timeout_and_preserves_unlimited(run_config):
    base_run = RolloutLimits(
        max_turns=1,
        max_total_tokens=None,
        model_turn_timeout=7200,
        tool_turn_timeout=30,
        total_turn_timeout=7200,
        attempt_timeout=7500,
        verifier_timeout=300,
        cleanup_timeout=60,
    )
    operation = AgentEpisode(
        harness=ShellAgent(),
        limits=EpisodeLimits(
            max_turns=None,
            max_total_tokens=None,
            model_turn_timeout=600,
            total_turn_timeout=None,
            verifier_timeout=None,
            attempt_timeout=14400,
        ),
    )
    inputs = EpisodeInputs(agent_timeout=3600, verifier_timeout=600)
    config = run_config.model_copy(update={"limits": base_run})

    resolved = evaluation.episode_limits(config, operation, inputs)
    assert resolved.model_turn_timeout == 7200
    assert resolved.total_turn_timeout == 3600
    assert resolved.verifier_timeout == 600
    assert resolved.tool_turn_timeout == 30

    unlimited_task = AgentEpisode(
        harness=ShellAgent(),
        limits=operation.limits.model_copy(update={"model_turn_timeout": None}),
    )
    assert evaluation.episode_limits(config, unlimited_task, inputs).model_turn_timeout is None


class UserTurnTokenizer(CharacterTokenizer):
    def __init__(self):
        self.template_kwargs = []

    def encode(self, text, *, add_special_tokens=False):
        # Like a byte-level BPE vocabulary, a space before a letter joins it as one token, alone or in context.
        return [ord(piece[-1]) + 1000 if len(piece) == 2 else ord(piece) for piece in re.findall(r" [A-Za-z]|.", text)]

    def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt, **kwargs):
        assert not tokenize and add_generation_prompt
        self.template_kwargs.append(kwargs)
        (message,) = conversation
        return f"<{message['role']}>{message['content']}<assistant>"


@dataclass
class TableScorer:
    """Score each rendered (context, continuation) pair from a fixed probability table."""

    probabilities: dict[tuple[str, str], float]
    calls: list[tuple[str, str]] = field(default_factory=list)

    async def __call__(self, context, continuation, *, seed):
        self.calls.append((context, continuation))
        return LikelihoodScore(math.log(self.probabilities[context, continuation]), False, 1)


def rotated_choice_item(task):
    # Two option orders; the first pools the "A" and " A" spellings of option 0.
    requests = (("x", "A"), ("x", " A"), ("y", "B"), ("x", "B"), ("y", "A"))
    return EvaluationItem(
        task_id=task.id,
        source_row=task.source.row,
        operation=ChoiceLikelihood(
            choices=("first", "second"),
            requests=tuple(LikelihoodRequest(context=context, continuation=letter) for context, letter in requests),
            gold=(0,),
            context_format=LikelihoodContext.USER_TURN,
            terms=(((0, 1), (2,)), ((3,), (4,))),
        ),
    )


@pytest.fixture
def rotated_corpus(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "rows.jsonl").write_text(json.dumps({"question": "x"}) + "\n")
    recipe = SourceRecipe(
        name="rotated",
        version="1",
        source=SourceFiles("rotated", "pinned", ("rows.jsonl",), SourceFormat.JSONL),
        convert=convert,
        rubric=None,
        controls=None,
        intended_use=IntendedUse.EVAL,
    )
    protocol = EvaluationProtocol(
        benchmark="rotated",
        version="1",
        operation="choice_likelihood",
        sampling=None,
        trials=TrialPolicy(count=1, seed=None),
        metrics=(Metric(name="acc", kind=MetricKind.BINARY, higher_is_better=True),),
        primary_metric="acc",
        summary=SummaryKind.MEAN,
        likelihood_metrics=(LikelihoodMetric(name="acc", normalization=LikelihoodNormalization.RAW),),
    )
    corpus = str(tmp_path / "corpus")
    client = LocalClient()
    try:
        with ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "chunks")) as context:
            publish_evaluation_corpus(recipe, protocol, rotated_choice_item, context, str(source), corpus)
    finally:
        client.shutdown()
    return corpus


async def run_rotated(corpus, output, run_config, tokenizer, scorer, chat_template=None):
    model = run_config.model.model_copy(update={"chat_template": chat_template})
    config = run_config.model_copy(update={"chat_template_kwargs": {"enable_thinking": False}, "model": model})
    async with openai.AsyncOpenAI(api_key="test", base_url="http://fixture.test/v1") as unused:
        await run_evaluation(
            (corpus,),
            output,
            config,
            ChatModel(unused, "fixture", 16),
            tokenizer=tokenizer,
            likelihood=scorer,
        )


@pytest.mark.asyncio
async def test_user_turn_choice_terms_score_rendered_contexts_and_record_folded_choices(
    tmp_path, run_config, rotated_corpus
):
    tokenizer = UserTurnTokenizer()
    scorer = TableScorer(
        {
            ("<user>x<assistant>", "A"): 0.2,
            ("<user>x<assistant>", " A"): 0.1,
            ("<user>y<assistant>", "B"): 0.3,
            ("<user>x<assistant>", "B"): 0.4,
            ("<user>y<assistant>", "A"): 0.2,
        }
    )
    output = str(tmp_path / "results")
    await run_rotated(rotated_corpus, output, run_config, tokenizer, scorer)

    assert {context for context, _ in scorer.calls} == {"<user>x<assistant>", "<user>y<assistant>"}
    assert tokenizer.template_kwargs == [{"enable_thinking": False}] * 5
    (sample,) = [sample_from_archive_row(row) for row in ReadView(output).iter_rows(ARCHIVE_SAMPLES_TABLE)]
    # Pooling spellings lets option 0 win (0.3 * 0.3 > 0.4 * 0.2); unpooled it would lose (0.2 * 0.3).
    assert sample.metrics == {"acc": 1}
    assert sample.model_choice == 0
    assert [choice.loglikelihood for choice in sample.choices] == pytest.approx([math.log(0.09), math.log(0.08)])
    assert sample.prompt_text == "<user>x<assistant>"


class DummyPrefixTokenizer(UserTurnTokenizer):
    def encode(self, text, *, add_special_tokens=False):
        # Like SentencePiece, standalone text gains a dummy-prefix token that the same text after a context lacks.
        if len(text) == 1 and text.isalpha():
            return [ord(text) + 2000]
        return super().encode(text, add_special_tokens=add_special_tokens)


class ServedTemplateTokenizer(UserTurnTokenizer):
    def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt, chat_template=None, **kwargs):
        assert chat_template is not None
        (message,) = conversation
        return chat_template.replace("{content}", message["content"])


class SplitSpellingTokenizer(UserTurnTokenizer):
    def encode(self, text, *, add_special_tokens=False):
        # Every letter spelling takes two tokens, so no pooled alternative can be scored.
        return [0, *super().encode(text, add_special_tokens=add_special_tokens)]


@pytest.mark.asyncio
async def test_pooled_terms_without_a_single_token_spelling_are_invalid_and_send_no_requests(
    tmp_path, run_config, rotated_corpus
):
    scorer = TableScorer({})
    output = str(tmp_path / "results")

    await run_rotated(rotated_corpus, output, run_config, SplitSpellingTokenizer(), scorer)

    assert scorer.calls == []
    (attempt,) = [row for row in ReadView(output).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert attempt["outcome"] == "invalid_task"
    assert "encodes as one token" in attempt["error"]


@pytest.mark.asyncio
async def test_pooled_spellings_that_tokenize_differently_in_context_are_invalid(tmp_path, run_config, rotated_corpus):
    scorer = TableScorer({})
    output = str(tmp_path / "results")

    await run_rotated(rotated_corpus, output, run_config, DummyPrefixTokenizer(), scorer)

    assert scorer.calls == []
    (attempt,) = [row for row in ReadView(output).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert attempt["outcome"] == "invalid_task"
    assert "tokenizes differently after its context" in attempt["error"]


@pytest.mark.asyncio
async def test_user_turns_render_with_the_serving_chat_template_override(tmp_path, run_config, rotated_corpus):
    contexts = {"x": "[served]x[reply]", "y": "[served]y[reply]"}
    scorer = TableScorer(
        {
            (contexts["x"], "A"): 0.2,
            (contexts["x"], " A"): 0.1,
            (contexts["y"], "B"): 0.3,
            (contexts["x"], "B"): 0.4,
            (contexts["y"], "A"): 0.2,
        }
    )
    output = str(tmp_path / "results")

    await run_rotated(
        rotated_corpus, output, run_config, ServedTemplateTokenizer(), scorer, chat_template="[served]{content}[reply]"
    )

    assert {context for context, _ in scorer.calls} == set(contexts.values())
