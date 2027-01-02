# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The seed-task shard driver keeps the pool's environment and resumes only unwritten task ids."""

import asyncio
import base64
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from marin.rollouts import shards
from marin.rollouts.evaluation import EvaluationRunConfig, ModelIdentity, agent_extra_body_turn, generation_options
from rolloutengine.models import ModelRequest, ModelTurn, RolloutLimits, TokenUsage
from shellbox.context import ShellboxContext
from shellbox.deployment import ShellboxConfig
from shellbox.image import DOCKERFILE, DockerBuildContext, InlineFile
from shellbox.machine import Backend, CommandSemantics, NetworkPolicy
from taskcompendium.evaluation.corpus import EvaluationCorpus
from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    ImageInput,
    NoGrader,
    PlainText,
    Source,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
)
from taskcompendium.submission import require_submission_compatibility
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast
from verifyit.spec import ExactSpec, MathSpec, NumericSpec, StructuredExactSpec

CHAT_SOURCE = "MBZUAI/medix-rl-data"
AGENTIC_SOURCE = "math_tir"
POOL_COLUMNS = [
    "POOL_TASK_KEY",
    "TASK",
    "SOURCE",
    "MODE",
    "MODE_BASIS",
    "MODEL",
    "HARNESS",
    "RESPONSE",
    "GRADER",
    "LICENSE",
    "TASK_ID",
    "BACKEND",
    "REVISION",
    "ENVIRONMENT",
    "ENVIRONMENT_FILES",
    "WORKDIR",
    "VERIFIER_RESOURCES",
    "OUTPUT_PATHS",
    "ANSWER_TYPE",
]
DOCKERFILE_ENVIRONMENT = {
    "type": "dockerfile",
    "image": "python:3.12-slim",
    "dockerfile": "FROM python:3.12-slim\nWORKDIR /app\n",
    "notes": "synthesized",
}
IMAGE_ENVIRONMENT = {
    "type": "image",
    "image": "docker.io/library/python@sha256:" + "5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016",
}


def pool_row(
    task_id: str,
    *,
    environment: object = "",
    files: object = "",
    harness: str = "",
    task_key: str | None = None,
    mode: str = "chat",
) -> dict:
    return {
        "POOL_TASK_KEY": task_key or task_id,
        "TASK": f"Question for {task_id}",
        "SOURCE": AGENTIC_SOURCE if mode == "agentic" else CHAT_SOURCE,
        "MODE": mode,
        "MODE_BASIS": "row_environment" if mode == "agentic" else "no_executor",
        "MODEL": "",
        "HARNESS": harness,
        "RESPONSE": "",
        "GRADER": "exact-match verifier",
        "LICENSE": "cc-by-4.0",
        "TASK_ID": task_id,
        "BACKEND": "daytona:data" if harness else "chat",
        "REVISION": "fixture/repo@0000000",
        "ENVIRONMENT": json.dumps(environment) if isinstance(environment, dict) else environment,
        "ENVIRONMENT_FILES": json.dumps(files) if isinstance(files, dict) else files,
        "WORKDIR": "/app" if environment else "",
    }


def write_pool(path: Path, rows: list[dict]) -> str:
    table = pa.Table.from_pylist(rows, schema=pa.schema([(name, pa.string()) for name in POOL_COLUMNS]))
    pq.write_table(table, path)
    return str(path)


def shard(
    pool: str,
    task_keys: tuple[str, ...],
    *,
    task_ids: tuple[str, ...] | None = None,
    agentic: bool = False,
    harness: str = "chat",
) -> shards.ShardRow:
    return shards.ShardRow(
        shard_id="fixture-source-1",
        source="fixture/source",
        teacher="fixture-teacher",
        teacher_repo="fixture/teacher-repo",
        teacher_revision="teacher-pin",
        teacher_license="apache-2.0",
        region="rno2a",
        agentic=agentic,
        harness=harness,
        task_ids=task_ids or task_keys,
        task_keys=task_keys,
        atlas_source_id="atlas-fixture",
        license_lineage='{"verdict": "permitted"}',
        sandbox_org="data" if agentic else None,
        pool=pool,
        pool_revision="pool-mode-pin",
    )


def run_config(
    *,
    context_window: int = 4096,
    pi_thinking_format: str | None = None,
    tokenizer: str = "fixture",
    trust_remote_code: bool = False,
) -> EvaluationRunConfig:
    return EvaluationRunConfig(
        model=ModelIdentity(
            name="fixture-teacher",
            revision="teacher-pin",
            tokenizer=tokenizer,
            tokenizer_revision="tokenizer-pin",
            trust_remote_code=trust_remote_code,
            context_window=context_window,
            serving={"backend": "constant-reply"},
        ),
        max_tokens=16,
        concurrency=2,
        pi_thinking_format=pi_thinking_format,
        limits=RolloutLimits(
            max_turns=2,
            max_total_tokens=None,
            model_turn_timeout=10,
            tool_turn_timeout=10,
            total_turn_timeout=20,
            attempt_timeout=30,
            verifier_timeout=10,
            cleanup_timeout=10,
        ),
    )


def test_agentic_shard_omits_empty_chat_template_kwargs():
    seed_shard = shard("fixture.parquet", ("task",), agentic=True, harness="conversational-tool-use")
    protocol = shards.shard_protocol(seed_shard)

    options = generation_options(protocol, run_config(), trial=0)

    # Serving uses the native Mistral tokenizer, which rejects even an empty override.
    assert "chat_template_kwargs" not in options["extra_body"]


def test_environment_keeps_a_dockerfile_and_its_setup_files():
    requirements = shards.environment_requirements(
        json.dumps(DOCKERFILE_ENVIRONMENT),
        json.dumps({"setup_files/data.txt": "base64:" + "aGVsbG8=", "setup_files/run.sh": "#!/bin/sh\necho hi\n"}),
        "/app",
    )

    assert requirements.network is NetworkPolicy.ALLOW
    assert requirements.command_semantics is CommandSemantics.LINUX_PROCESS
    assert requirements.working_directory == "/app"
    build = requirements.docker_build
    assert isinstance(build, DockerBuildContext)
    paths = [resource.path for resource in build.files]
    assert paths == [DOCKERFILE, "setup_files/data.txt", "setup_files/run.sh"]
    decoded = {resource.path: base64.b64decode(resource.source.content_base64) for resource in build.files}
    assert decoded["setup_files/data.txt"] == b"hello"
    assert decoded["setup_files/run.sh"] == b"#!/bin/sh\necho hi\n"


def test_environment_keeps_a_pinned_image_and_its_resources():
    requirements = shards.environment_requirements(
        json.dumps({**IMAGE_ENVIRONMENT, "cpus": 4, "memory_mb": 8192, "storage_mb": 16384}), None, None
    )

    assert requirements.docker_image == IMAGE_ENVIRONMENT["image"]
    assert (requirements.cpus, requirements.memory_mb, requirements.storage_mb) == (4, 8192, 16384)
    assert requirements.docker_build is None


def test_an_environment_document_states_its_network_workspace_and_setup():
    requirements = shards.environment_requirements(
        json.dumps(
            {
                **IMAGE_ENVIRONMENT,
                "network": "deny",
                "working_directory": "/work",
                "setup_commands": ["mkdir -p /work", "printf x > /work/Main.lean"],
                "environment_variables": {"PATH": "/tmp/lean-shims:/usr/bin"},
            }
        ),
        None,
        "/workspace",
    )

    assert requirements.network is NetworkPolicy.DENY
    assert requirements.working_directory == "/work"
    assert requirements.setup_commands == ("mkdir -p /work", "printf x > /work/Main.lean")
    assert requirements.environment_variables == {"PATH": "/tmp/lean-shims:/usr/bin"}


def test_an_environment_document_without_a_network_allows_it():
    requirements = shards.environment_requirements(json.dumps(IMAGE_ENVIRONMENT), None, None)
    assert requirements.network is NetworkPolicy.ALLOW


def test_absolute_setup_files_become_machine_resources(tmp_path):
    files = json.dumps({"/workspace/brief.docx": "base64:" + "aGVsbG8=", "context.py": "print(1)\n"})
    pool = write_pool(
        tmp_path / "pool.parquet",
        [pool_row("fixture:a", environment=DOCKERFILE_ENVIRONMENT, files=files, harness="pi", mode="agentic")],
    )
    rows = shards.read_seed_rows(pool, ["fixture:a"])
    task = shards.seed_task_spec(
        rows["fixture:a"], shard=shard(pool, ("fixture:a",), agentic=True, harness="pi"), source_row="s:0"
    )

    build = task.environment_requirements.docker_build
    assert isinstance(build, DockerBuildContext)
    assert [resource.path for resource in build.files] == [DOCKERFILE, "context.py"]
    assert [resource.path for resource in task.resources.worker] == ["workspace/brief.docx"]


def test_a_tag_pinned_image_becomes_a_dockerfile_over_the_same_base():
    requirements = shards.environment_requirements(
        json.dumps({"type": "image", "image": "python:3.12-slim"}), None, None
    )

    build = requirements.docker_build
    assert isinstance(build, DockerBuildContext)
    dockerfile = next(resource for resource in build.files if resource.path == DOCKERFILE)
    assert base64.b64decode(dockerfile.source.content_base64) == b"FROM python:3.12-slim\n"
    assert requirements.docker_image is None


def test_declared_pool_resources_are_preserved():
    environment = json.dumps({**DOCKERFILE_ENVIRONMENT, "storage_mb": 32768, "cpus": 8, "memory_mb": 16384})
    requirements = shards.environment_requirements(environment, None, "/app")

    assert (requirements.cpus, requirements.memory_mb, requirements.storage_mb) == (8, 16384, 32768)
    assert shards.disk_gb(environment) == (32, 32)
    assert shards.disk_gb(json.dumps(DOCKERFILE_ENVIRONMENT)) == (None, 10)


def test_environment_accepts_a_raw_dockerfile_and_rejects_a_missing_one():
    raw = "FROM node:22-bookworm\nRUN true\n"
    assert shards.environment_requirements(raw, None, None).docker_build is not None
    with pytest.raises(ValueError, match="runnable environment"):
        shards.environment_requirements(json.dumps({"type": "missing", "notes": "no image"}), None, None)
    with pytest.raises(ValueError, match="requires an environment"):
        shards.environment_requirements("", None, None)


def test_seed_task_carries_the_pools_provenance_and_no_grader(tmp_path):
    pool = write_pool(
        tmp_path / "pool.parquet",
        [pool_row("fixture:a", environment=DOCKERFILE_ENVIRONMENT, harness="pi", mode="agentic")],
    )
    rows = shards.read_seed_rows(pool, ["fixture:a"])
    task = shards.seed_task_spec(
        rows["fixture:a"], shard=shard(pool, ("fixture:a",), agentic=True, harness="pi"), source_row="s:0"
    )

    assert task.tags == ("eval",)
    assert task.labels["task_license"] == "cc-by-4.0"
    assert task.labels["atlas_source_id"] == "atlas-fixture"
    assert task.labels["license_lineage"] == '{"verdict": "permitted"}'
    assert task.labels["harness"] == "pi"
    assert task.source.dataset == pool
    assert task.source.revision == "pool-mode-pin"
    assert task.source.row == "s:0"
    assert isinstance(task.grader, NoGrader)
    assert task.grader.contract == {"grader": "exact-match verifier"}
    assert task.environment_requirements.docker_build is not None


def test_an_agentic_corpus_binds_its_harness_and_limits(tmp_path):
    pool = write_pool(
        tmp_path / "pool.parquet",
        [pool_row("fixture:a", environment=DOCKERFILE_ENVIRONMENT, harness="pi", mode="agentic")],
    )
    fixture = shard(pool, ("fixture:a",), agentic=True, harness="pi")
    rows = shards.read_seed_rows(pool, fixture.task_keys)
    config = run_config(pi_thinking_format="chat-template")
    cases = shards.build_cases(fixture, rows, config=config, task_keys=fixture.task_keys)
    protocol = shards.shard_protocol(fixture)
    root = str(tmp_path / "corpus")

    shards.publish_shard_corpus(root, cases, protocol, shard=fixture)

    (case,) = list(EvaluationCorpus(root).cases())
    assert case.item.operation.kind == "agent_episode"
    assert case.item.operation.harness.kind == "pi"
    assert case.item.episode is not None
    assert protocol.operation == "agent_episode"
    assert protocol.sampling is not None


def test_a_chat_task_carries_no_environment(tmp_path):
    pool = write_pool(tmp_path / "pool.parquet", [pool_row("fixture:a")])
    rows = shards.read_seed_rows(pool, ["fixture:a"])
    task = shards.seed_task_spec(rows["fixture:a"], shard=shard(pool, ("fixture:a",)), source_row="s:0")

    assert task.environment_requirements.docker_build is None
    assert task.environment_requirements.docker_image is None


def test_shard_corpus_round_trips_through_the_published_reader(tmp_path):
    pool = write_pool(tmp_path / "pool.parquet", [pool_row("fixture:a"), pool_row("fixture:b")])
    fixture = shard(pool, ("fixture:a", "fixture:b"))
    rows = shards.read_seed_rows(pool, fixture.task_keys)
    config = run_config()
    cases = shards.build_cases(fixture, rows, config=config, task_keys=fixture.task_keys)
    protocol = shards.shard_protocol(fixture)
    root = str(tmp_path / "corpus")

    shards.publish_shard_corpus(root, cases, protocol, shard=fixture)

    corpus = EvaluationCorpus(root)
    assert corpus.protocol == protocol
    loaded = list(corpus.cases())
    assert [case.task.id for case in loaded] == ["fixture:a", "fixture:b"]
    assert [case.item.operation.kind for case in loaded] == ["text_generation", "text_generation"]
    assert shards.shard_corpus(root, cases, protocol, shard=fixture) == root
    other = shards.build_cases(fixture, rows, config=config, task_keys=["fixture:a"])
    with pytest.raises(ValueError, match="different task set"):
        shards.shard_corpus(root, other, protocol, shard=fixture)


def test_written_task_keys_exclude_infrastructure_failures(tmp_path):
    path = str(tmp_path / "shard.parquet")
    rows = [
        {**dict.fromkeys(shards.ROLLOUT_COLUMN_NAMES), "pool_task_key": "a", "outcome": "graded"},
        {**dict.fromkeys(shards.ROLLOUT_COLUMN_NAMES), "pool_task_key": "b", "outcome": "infra_error"},
        {**dict.fromkeys(shards.ROLLOUT_COLUMN_NAMES), "pool_task_key": "c", "outcome": "unavailable"},
        {**dict.fromkeys(shards.ROLLOUT_COLUMN_NAMES), "pool_task_key": "d", "outcome": "invalid_task"},
        {**dict.fromkeys(shards.ROLLOUT_COLUMN_NAMES), "pool_task_key": "e", "outcome": "submission_failure"},
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=shards.ROLLOUT_SCHEMA), path)

    assert shards.written_task_keys(path) == {"a", "d", "e"}
    assert shards.written_task_keys(str(tmp_path / "absent.parquet")) == frozenset()


def test_a_rollout_merge_keeps_rows_whose_pool_task_keys_share_a_task_id(tmp_path):
    path = str(tmp_path / "shard.parquet")
    written = {**dict.fromkeys(shards.ROLLOUT_COLUMN_NAMES), "task_id": "fixture:a", "outcome": "graded"}
    shards.write_rollout_parquet(path, [{**written, "pool_task_key": "first"}, {**written, "pool_task_key": "second"}])

    merged = shards.merge_rollout_rows(path, [{**written, "pool_task_key": "second", "outcome": "invalid_task"}])

    assert sorted((row["pool_task_key"], row["outcome"]) for row in merged) == [
        ("first", "graded"),
        ("second", "invalid_task"),
    ]


@pytest.mark.parametrize(
    ("outcome", "exception_type", "archived_reward", "packed_outcome", "packed_grade"),
    [
        ("infra_error", "APIConnectionError", 1.0, "infra_error", None),
        ("graded", "RemoteProtocolError", 1.0, "infra_error", None),
        ("graded", None, 1.0, "graded", 1.0),
        ("submission_failure", None, 0.0, "submission_failure", 0.0),
    ],
)
def test_packed_grades_require_a_terminal_evaluation(
    outcome, exception_type, archived_reward, packed_outcome, packed_grade
):
    attempt = {"outcome": outcome, "task_id": "fixture:a", "completion_tokens": 340}
    evidence = {"grade": {"reward": archived_reward}, "failure": {"exception_type": exception_type}}
    fixture = shard("s3://bucket/pool.parquet", ("fixture:a",))

    row = shards.rollout_row(attempt, evidence, pool_row("fixture:a"), shard=fixture, run_id="run")

    assert row["grade"] == packed_grade
    assert row["outcome"] == packed_outcome
    assert row["error_class"] == exception_type
    assert evidence["grade"]["reward"] == archived_reward


@pytest.mark.parametrize(
    "failure",
    [
        {"exception_type": "BadRequestError", "operation": "model", "provider_status_code": 400},
        {"exception_type": "APIStatusError", "operation": "model", "provider_status_code": 500},
        {"exception_type": "TimeoutError", "operation": "model"},
    ],
    ids=["http-400", "http-500", "timeout"],
)
def test_packed_provider_transport_failures_are_infra_and_ungraded(failure):
    attempt = {"outcome": "graded", "task_id": "fixture:a", "completion_tokens": 340}
    evidence = {"grade": {"reward": 0.35}, "failure": failure}
    fixture = shard("s3://bucket/pool.parquet", ("fixture:a",))

    row = shards.rollout_row(attempt, evidence, pool_row("fixture:a"), shard=fixture, run_id="run")

    assert row["outcome"] == "infra_error"
    assert row["grade"] is None
    assert row["error_class"] == failure["exception_type"]


def test_a_rollout_row_measures_the_attempt(tmp_path):
    attempt = {
        "task_id": "fixture:a",
        "outcome": "graded",
        "prompt_tokens": 120,
        "completion_tokens": 340,
        "stop_reason": "stop",
    }
    network = [
        {
            "requested": "closed",
            "observed": "open",
            "runner_id": "fixture-runner",
            "sandbox_id": "fixture-sandbox",
            "phase": "startup",
        }
    ]
    raw = {
        "sandbox_network": network,
        "task": {"labels": {"declared_disk_gb": "32", "applied_disk_gb": "10"}},
        "conversations": [
            {
                "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
                "steps": [{"turn": {}}, {"turn": {}}],
            }
        ],
        "rollout_metrics": {"timing/attempt": 12.5},
        "grade": {"reward": None},
        "failure": None,
        "stop_reason": "stop",
    }
    fixture = shard("s3://bucket/pool.parquet", ("fixture:a",))
    row = shards.rollout_row(attempt, raw, pool_row("fixture:a"), shard=fixture, run_id="run")

    assert (row["prompt_tokens"], row["completion_tokens"], row["turns"]) == (120, 340, 2)
    assert row["wall_seconds"] == 12.5
    path = str(tmp_path / "rollouts.parquet")
    shards.write_rollout_parquet(path, [row])
    assert shards.merge_rollout_rows(path, [])[0]["sandbox_network"] == network
    assert (row["error_class"], row["outcome"]) == (None, "graded")
    assert (row["declared_disk_gb"], row["applied_disk_gb"]) == (32, 10)
    assert json.loads(row["transcript"])[1] == {"role": "assistant", "content": "hello"}
    assert row["task_id"] == "fixture:a"
    assert row["pool_task_key"] == "fixture:a"
    assert row["task_license"] == "cc-by-4.0"
    assert row["teacher_repo"] == "fixture/teacher-repo"
    assert row["shard_id"] == "fixture-source-1"


async def constant_reply(_request):
    return ModelTurn(
        message={"role": "assistant", "content": "hello"},
        prompt_token_ids=(),
        response_token_ids=(),
        logprobs=None,
        stop_reason="stop",
    )


@pytest.mark.asyncio
async def test_vision_chat_shard_sends_and_archives_its_image_with_a_native_grade(tmp_path):
    image = ImageInput(media_type="image/png", file=InlineFile(content_base64="aW1hZ2U="))
    task = TaskSpec(
        id="figure",
        source=Source(dataset="fixture/figures", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Read the figure.", image_inputs=(image,)),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(ExactSpec(expected=("hello",))).grader,
    )
    pool = tmp_path / "pool.parquet"
    pq.write_table(pa.Table.from_pylist([{**pool_row("figure"), "task_spec": task.model_dump_json()}]), pool)
    fixture = shard(str(pool), ("figure",), harness=shards.HARNESS_VISION_CHAT)
    output = str(tmp_path / "rollouts" / "figure.parquet")
    seen = []

    async def record(request):
        seen.extend(request.messages)
        return await constant_reply(request)

    async with ShellboxContext(()) as machines:
        await shards.run_shard(
            fixture,
            corpus_root=str(tmp_path / "corpus"),
            archive_root=str(tmp_path / "archive"),
            rollout_parquet=output,
            config=run_config(),
            model=record,
            machines=machines,
        )

    [summary] = pq.read_table(output).to_pylist()
    assert (summary["outcome"], summary["grade"]) == ("graded", 1.0)
    assert seen == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Read the figure."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2U="}},
            ],
        }
    ]
    assert json.loads(summary["transcript"])[0] == seen[0]


@pytest.mark.asyncio
async def test_text_chat_shard_grades_the_final_answer_separately_from_reasoning(tmp_path):
    grader = verifyit_package(NumericSpec("2.5", tolerance_abs=0.0, tolerance_rel=0.0)).grader
    pool = write_pool(tmp_path / "pool.parquet", [pool_row("numeric") | {"GRADER": grader.model_dump_json()}])
    fixture = shard(pool, ("numeric",), harness=shards.HARNESS_CHAT_GENERATION)
    output = str(tmp_path / "rollouts" / "numeric.parquet")

    async def reply(request):
        assert request.messages == ({"role": "user", "content": "Question for numeric"},)
        return ModelTurn(
            message={"role": "assistant", "content": "2.5", "reasoning_content": "Average the two endpoints."},
            prompt_token_ids=(),
            response_token_ids=(),
            logprobs=None,
            stop_reason="stop",
        )

    async with ShellboxContext(()) as machines:
        await shards.run_shard(
            fixture,
            corpus_root=str(tmp_path / "corpus"),
            archive_root=str(tmp_path / "archive"),
            rollout_parquet=output,
            config=run_config(),
            model=reply,
            machines=machines,
        )

    [summary] = pq.read_table(output).to_pylist()
    assert (summary["outcome"], summary["grade"]) == ("graded", 1.0)


@pytest.mark.asyncio
async def test_a_text_shard_writes_its_parquet_and_skips_written_ids(tmp_path):
    pool = write_pool(tmp_path / "pool.parquet", [pool_row("fixture:a"), pool_row("fixture:b")])
    fixture = shard(pool, ("fixture:a", "fixture:b"))
    output = str(tmp_path / "rollouts" / "fixture-source-1.parquet")

    async with ShellboxContext(()) as machines:
        await shards.run_shard(
            fixture,
            corpus_root=str(tmp_path / "corpus"),
            archive_root=str(tmp_path / "archive"),
            rollout_parquet=output,
            config=run_config(),
            model=constant_reply,
            machines=machines,
            completion_model=constant_reply,
        )

    rows = pq.read_table(output).to_pylist()
    assert [row["task_id"] for row in rows] == ["fixture:a", "fixture:b"]
    assert {row["stop_reason"] for row in rows} == {"stop"}
    assert all(row["harness"] == "chat" for row in rows)

    evidence = shards.evidence_path(str(tmp_path / "archive"), fixture)
    packed = pq.read_table(evidence).to_pylist()
    assert [(row["pool_task_key"], row["task_id"], row["outcome"]) for row in packed] == [
        ("fixture:a", "fixture:a", "graded"),
        ("fixture:b", "fixture:b", "graded"),
    ]
    assert all({"conversations", "grade", "task"} <= set(json.loads(row["evidence"])) for row in packed)
    # The packed object replaces the per-attempt archive, so a shard leaves one evidence file behind.
    assert [path.name for path in (tmp_path / "archive").iterdir()] == ["fixture-source-1"]

    extended = shard(
        write_pool(tmp_path / "pool.parquet", [pool_row("fixture:a"), pool_row("fixture:b"), pool_row("fixture:c")]),
        ("fixture:a", "fixture:b", "fixture:c"),
    )
    async with ShellboxContext(()) as machines:
        await shards.run_shard(
            extended,
            corpus_root=str(tmp_path / "corpus"),
            archive_root=str(tmp_path / "archive"),
            rollout_parquet=output,
            config=run_config(),
            model=constant_reply,
            machines=machines,
            completion_model=constant_reply,
        )

    assert len(pq.read_table(output).to_pylist()) == 3
    assert [row["pool_task_key"] for row in pq.read_table(evidence).to_pylist()] == [
        "fixture:a",
        "fixture:b",
        "fixture:c",
    ]
    assert [path.name for path in (tmp_path / "archive").iterdir()] == ["fixture-source-1"]


@pytest.mark.asyncio
async def test_continuous_shard_recovers_finished_key_after_claimant_width_changes(tmp_path):
    grader = verifyit_package(ExactSpec(expected=("hello",))).grader.model_dump_json()
    pool = write_pool(
        tmp_path / "pool.parquet", [pool_row(key) | {"GRADER": grader} for key in ("fixture:a", "fixture:b")]
    )
    fixture = shard(pool, ("fixture:a", "fixture:b"))
    output = str(tmp_path / "rollouts" / "fixture-source-1.parquet")
    archive = str(tmp_path / "archive")
    corpus = str(tmp_path / "corpus")
    committed = asyncio.Event()
    unfinished = asyncio.Event()

    @asynccontextmanager
    async def scope(_key):
        yield

    async def count(pending):
        if pending == 1:
            committed.set()

    async def first_model(request):
        if "fixture:b" in request.messages[-1]["content"]:
            await unfinished.wait()
        return await constant_reply(request)

    async with ShellboxContext(()) as machines:
        first = asyncio.create_task(
            shards.run_shard(
                fixture,
                corpus_root=corpus,
                archive_root=archive,
                rollout_parquet=output,
                config=run_config().model_copy(update={"concurrency": 1}),
                model=first_model,
                machines=machines,
                completion_model=first_model,
                trial_scope=scope,
                report_pending_trials=count,
            )
        )
        await committed.wait()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
    assert not Path(output).exists()
    sent = []

    async def replacement_model(request):
        sent.append(request.messages[-1]["content"])
        return await constant_reply(request)

    async with ShellboxContext(()) as machines:
        await shards.run_shard(
            fixture,
            corpus_root=corpus,
            archive_root=archive,
            rollout_parquet=output,
            config=run_config().model_copy(update={"concurrency": 2}),
            model=replacement_model,
            machines=machines,
            completion_model=replacement_model,
            trial_scope=scope,
        )
    assert len(sent) == 1 and "fixture:b" in sent[0]
    assert [(row["pool_task_key"], row["grade"]) for row in pq.read_table(output).to_pylist()] == [
        ("fixture:a", 1.0),
        ("fixture:b", 1.0),
    ]
    evidence = pq.read_table(shards.evidence_path(archive, fixture)).to_pylist()
    assert sorted(row["pool_task_key"] for row in evidence) == ["fixture:a", "fixture:b"]


@pytest.mark.asyncio
async def test_a_shard_records_finished_tasks_when_one_fails(tmp_path):
    pool = write_pool(tmp_path / "pool.parquet", [pool_row("fixture:a"), pool_row("fixture:b")])
    fixture = shard(pool, ("fixture:a", "fixture:b"))
    output = str(tmp_path / "rollouts" / "fixture-source-1.parquet")

    async def model(request):
        if "fixture:b" in request.messages[-1]["content"]:
            raise RuntimeError("provider broke")
        return await constant_reply(request)

    async with ShellboxContext(()) as machines:
        with pytest.raises(shards.EvaluationInfrastructureError):
            await shards.run_shard(
                fixture,
                corpus_root=str(tmp_path / "corpus"),
                archive_root=str(tmp_path / "archive"),
                rollout_parquet=output,
                config=run_config(),
                model=model,
                machines=machines,
                completion_model=model,
            )

    rows = pq.read_table(output).to_pylist()
    assert [(row["task_id"], row["outcome"]) for row in rows] == [("fixture:a", "graded"), ("fixture:b", "infra_error")]
    assert shards.written_task_keys(output) == {"fixture:a"}


@pytest.mark.asyncio
async def test_a_shard_for_another_teacher_is_rejected(tmp_path):
    pool = write_pool(tmp_path / "pool.parquet", [pool_row("fixture:a")])
    fixture = shard(pool, ("fixture:a",))
    base = run_config()
    other = base.model_copy(update={"model": base.model.model_copy(update={"revision": "other-revision"})})

    async with ShellboxContext(()) as machines:
        with pytest.raises(ValueError, match="assigns teacher"):
            await shards.run_shard(
                fixture,
                corpus_root=str(tmp_path / "corpus"),
                archive_root=str(tmp_path / "archive"),
                rollout_parquet=str(tmp_path / "out.parquet"),
                config=other,
                model=constant_reply,
                machines=machines,
                completion_model=constant_reply,
            )


def test_the_rollout_summary_reports_lengths_and_failure_rate():
    rows = [
        {"prompt_tokens": 10, "completion_tokens": 20, "turns": 1, "wall_seconds": 2.0, "outcome": "graded"},
        {"prompt_tokens": 30, "completion_tokens": 40, "turns": 3, "wall_seconds": 4.0, "outcome": "infra_error"},
    ]

    summary = shards.rollout_summary(rows)

    assert summary.rollouts == 2
    assert summary.mean_completion_tokens == 30
    assert summary.mean_turns == 2
    assert summary.failure_rate == 0.5
    assert summary.completion_tokens_per_second == pytest.approx(60 / 6)


def test_main_reports_a_dry_run(tmp_path, monkeypatch, capsys):
    pool = write_pool(tmp_path / "pool.parquet", [pool_row("fixture:a")])
    manifest = str(tmp_path / "manifest.parquet")
    table = pa.Table.from_pylist([shard(pool, ("fixture:a",)).model_dump(mode="json")])
    pq.write_table(table, manifest)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "shards",
            "--shard",
            "fixture-source-1",
            "--manifest",
            manifest,
            "--corpus-root",
            str(tmp_path / "corpus"),
            "--archive-root",
            str(tmp_path / "archive"),
            "--rollout-parquet",
            str(tmp_path / "rollouts.parquet"),
            "--config",
            str(tmp_path / "config.json"),
            "--dry-run",
        ],
    )

    shards.main()

    assert json.loads(capsys.readouterr().out) == {"shard": "fixture-source-1", "tasks": 1, "written": 0, "pending": 1}


def test_a_row_carries_its_verifier_resources_output_paths_and_answer_type(tmp_path):
    verifier = [
        {
            "path": "config.json",
            "source": {"kind": "inline_file", "content_base64": "eyJhIjogMX0="},
        }
    ]
    row = pool_row("fixture:lean-1", environment=IMAGE_ENVIRONMENT, harness="pi", mode="agentic")
    row.update(
        {
            "VERIFIER_RESOURCES": json.dumps(verifier),
            "OUTPUT_PATHS": json.dumps(["/work/Main.lean"]),
            "ANSWER_TYPE": "file",
        }
    )
    pool = write_pool(
        tmp_path / "pool.parquet",
        [
            {
                **row,
                "VERIFIER_RESOURCES": json.dumps(verifier),
                "OUTPUT_PATHS": json.dumps(["/work/Main.lean"]),
                "ANSWER_TYPE": "file",
            }
        ],
    )
    rows = shards.read_seed_rows(pool, ["fixture:lean-1"])
    task = shards.seed_task_spec(
        rows["fixture:lean-1"],
        shard=shard(pool, ("fixture:lean-1",), agentic=True, harness="pi"),
        source_row="s:0",
    )

    assert [resource.path for resource in task.resources.verifier] == ["config.json"]
    assert task.output_paths == ("/work/Main.lean",)
    assert task.answer_type is AnswerType.FILE


def test_canonical_atlas_task_spec_preserves_grader_and_context(tmp_path):
    pkg = verifyit_package(MathSpec(expected="42"))
    canonical = TaskSpec(
        id="atlas-math-1",
        source=Source(dataset="open-athena/math-tir", revision="rev1", row="0", importer_revision="1"),
        context=ConversationInput(
            events=(
                TextMessage(role="system", content="Use Python to verify."),
                TextMessage(role="user", content="Compute 6 * 7."),
            )
        ),
        environment_requirements=EnvironmentRequirements(storage_mb=20 * 1024),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=pkg.grader,
    )
    row = {**pool_row("fixture:atlas-1", mode="agentic"), "task_spec": canonical.model_dump_json()}
    fixture = shard(str(tmp_path / "pool.parquet"), ("fixture:atlas-1",), agentic=True, harness="shell")

    built = shards.seed_task_spec(row, shard=fixture, source_row="fixture-source-1:0")

    assert isinstance(built.grader, VerifyitGrader)
    assert built.grader.mode == "math"
    assert [e.role for e in built.context.events] == ["system", "user"]
    assert built.environment_requirements.storage_mb == 20 * 1024
    case = shards.seed_case(built, shard=fixture, config=run_config())
    assert case.item.operation.harness.kind == "shell"
    corpus_root = str(tmp_path / "atlas-corpus")
    shards.publish_shard_corpus(corpus_root, [case], shards.shard_protocol(fixture), shard=fixture)
    loaded = EvaluationCorpus(corpus_root).rows()
    assert len(loaded) == 1
    assert loaded[0].task_id == "fixture:atlas-1"
    loaded_cases = list(EvaluationCorpus(corpus_root).cases())
    assert len(loaded_cases) == 1
    assert loaded_cases[0].task.id == "fixture:atlas-1"


@pytest.mark.parametrize(
    ("source", "resources", "episode_resources"),
    [
        ("fixture", {}, (1, 2048, 2048)),
        ("fixture", {"cpus": 2}, (None, None, None)),
        ("fixture", {"storage_mb": 4096}, (None, None, None)),
        ("SWE-Rebench v2.1", {}, (1, 4096, 2048)),
        ("SWE-Rebench v2.1", {"memory_mb": 8192}, (None, None, None)),
        ("SWE-Rebench v2.1", {"storage_mb": 4096}, (None, None, None)),
    ],
)
def test_daytona_seed_episode_defaults_only_without_declared_resources(tmp_path, source, resources, episode_resources):
    key = "fixture:agentic-sizing"
    row = pool_row(key, environment={**DOCKERFILE_ENVIRONMENT, **resources}, mode="agentic")
    fixture = shard(str(tmp_path / "pool.parquet"), (key,), agentic=True, harness="shell").model_copy(
        update={"source": source}
    )
    task = shards.seed_task_spec(row, shard=fixture, source_row="fixture-sizing:0")
    config = run_config().model_copy(update={"deployment": ShellboxConfig(order=(Backend.DAYTONA,))})

    case = shards.seed_case(task, shard=fixture, config=config)

    assert case.item.episode is not None
    episode = case.item.episode
    assert (episode.cpus, episode.memory_mb, episode.storage_mb) == episode_resources
    assert case.task.environment_requirements.model_dump(include=set(resources)) == resources
    assert shards.shard_protocol(fixture).version == task.source.importer_revision


def test_json_pool_row_supplies_the_structured_verifier_envelope(tmp_path):
    key = "fixture:json-1"
    grader = verifyit_package(StructuredExactSpec(expected={"width": 100})).grader
    row = {
        **pool_row(key, environment="FROM python:3.12-slim\n", mode="agentic"),
        "ANSWER_TYPE": "json",
        "GRADER": grader.model_dump_json(),
    }
    fixture = shard(str(tmp_path / "pool.parquet"), (key,), agentic=True, harness="shell")
    task = shards.seed_task_spec(row, shard=fixture, source_row=key)

    require_submission_compatibility(task)
    assert task.answer_type is AnswerType.JSON


def test_serialized_grader_column_is_deserialized_inline(tmp_path):
    pkg = verifyit_package(MathSpec(expected="42"))
    row = {**pool_row("fixture:graded-1"), "GRADER": pkg.grader.model_dump_json()}
    fixture = shard(str(tmp_path / "pool.parquet"), ("fixture:graded-1",))

    built = shards.seed_task_spec(row, shard=fixture, source_row="fixture-source-1:0")

    assert isinstance(built.grader, VerifyitGrader)
    assert built.grader.mode == "math"
    assert built.grader.parameters["expected"] == "42"


@pytest.mark.asyncio
async def test_agent_extra_body_turn_injects_defaults_without_overriding_harness_fields():
    seen: list[ModelRequest] = []

    async def capture(request: ModelRequest) -> ModelTurn:
        seen.append(request)
        return ModelTurn({"role": "assistant", "content": "ok"}, (), (), None, "stop", usage=TokenUsage(1, 1))

    await agent_extra_body_turn(
        ModelRequest(messages=({"role": "user", "content": "hi"},), options={"max_tokens": 1024}),
        model=capture,
        extra_body={"reasoning_effort": "max", "chat_template_kwargs": {"enable_thinking": True}},
    )
    assert seen[-1].options["max_tokens"] == 1024
    assert seen[-1].options["extra_body"] == {
        "reasoning_effort": "max",
        "chat_template_kwargs": {"enable_thinking": True},
    }

    await agent_extra_body_turn(
        ModelRequest(
            messages=({"role": "user", "content": "hi"},),
            options={"reasoning_effort": "low", "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
        ),
        model=capture,
        extra_body={"reasoning_effort": "max", "chat_template_kwargs": {"enable_thinking": True}},
    )
    assert seen[-1].options["reasoning_effort"] == "low"
    assert seen[-1].options["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def custom_code_tokenizer(root: Path) -> tuple[Path, Path]:
    """Save a tokenizer whose config points at custom code, and the file that code writes when it runs."""
    directory = root / "custom-tokenizer"
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "<s>": 1, "a": 2}, unk_token="<unk>")), bos_token="<s>"
    ).save_pretrained(directory)
    marker = root / "custom-code-ran"
    (directory / "custom_tokenizer.py").write_text(
        "import pathlib\n"
        "from transformers import PreTrainedTokenizerFast\n"
        f"pathlib.Path({str(marker)!r}).write_text('ran')\n"
        "class CustomTokenizer(PreTrainedTokenizerFast):\n"
        "    pass\n"
    )
    config_path = directory / "tokenizer_config.json"
    tokenizer_config = json.loads(config_path.read_text())
    tokenizer_config["auto_map"] = {"AutoTokenizer": ["custom_tokenizer.CustomTokenizer", None]}
    config_path.write_text(json.dumps(tokenizer_config))
    return directory, marker


def test_execute_shard_runs_a_teachers_tokenizer_code_only_when_its_model_declares_it(tmp_path, monkeypatch):
    directory, marker = custom_code_tokenizer(tmp_path)
    loaded: list[object] = []

    async def record_run(_shard, **arguments):
        loaded.append(arguments["tokenizer"])

    @asynccontextmanager
    async def unused_client(*_arguments, **_keywords):
        yield object()

    monkeypatch.setattr(shards, "run_shard", record_run)
    monkeypatch.setattr(shards, "model_client", unused_client)
    row = shard(write_pool(tmp_path / "pool.parquet", [pool_row("fixture:a")]), ("fixture:a",))
    paths = {
        "corpus_root": str(tmp_path / "corpus"),
        "archive_root": str(tmp_path / "archive"),
        "rollout_parquet": str(tmp_path / "rollouts.parquet"),
        "endpoint": "http://solver.test/v1",
        "api_key": "unused",
    }

    shards.execute_shard(row, config=run_config(tokenizer=str(directory)), **paths)

    assert not marker.exists()
    assert type(loaded[0]).__name__ != "CustomTokenizer"

    shards.execute_shard(row, config=run_config(tokenizer=str(directory), trust_remote_code=True), **paths)

    assert marker.exists()
    assert type(loaded[1]).__name__ == "CustomTokenizer"
