# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The seed-task shard driver keeps the pool's environment and resumes only unwritten task ids."""

import base64
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from marin.rollouts import shards
from marin.rollouts.evaluation import EvaluationRunConfig, ModelIdentity
from rolloutengine.models import ModelTurn, RolloutLimits
from shellbox.context import ShellboxContext
from shellbox.image import DOCKERFILE, DockerBuildContext
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.evaluation.corpus import EvaluationCorpus
from taskcompendium.models import NoGrader, VerifyitGrader
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

POOL_COLUMNS = [
    "POOL_TASK_KEY",
    "TASK",
    "SOURCE",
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
    grader: str = "exact-match verifier",
) -> dict:
    return {
        "POOL_TASK_KEY": task_key or task_id,
        "TASK": f"Question for {task_id}",
        "SOURCE": "fixture/source",
        "MODEL": "",
        "HARNESS": harness,
        "RESPONSE": "",
        "GRADER": grader,
        "LICENSE": "cc-by-4.0",
        "TASK_ID": task_id,
        "BACKEND": "daytona:data" if harness else "chat",
        "REVISION": "fixture/repo@0000000",
        "ENVIRONMENT": json.dumps(environment) if isinstance(environment, dict) else environment,
        "ENVIRONMENT_FILES": json.dumps(files) if isinstance(files, dict) else files,
        "WORKDIR": "/app" if environment else "",
    }


def write_pool(path: Path, rows: list[dict]) -> str:
    extra = [k for k in dict.fromkeys(k for r in rows for k in r) if k not in POOL_COLUMNS]
    table = pa.Table.from_pylist(rows, schema=pa.schema([(name, pa.string()) for name in (*POOL_COLUMNS, *extra)]))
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
        pool_revision="pool-pin",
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
    assert (requirements.cpus, requirements.memory_mb, requirements.storage_mb) == (4, 8192, 10240)
    assert requirements.docker_build is None


def test_absolute_setup_files_become_machine_resources(tmp_path):
    files = json.dumps({"/workspace/brief.docx": "base64:" + "aGVsbG8=", "context.py": "print(1)\n"})
    pool = write_pool(
        tmp_path / "pool.parquet",
        [pool_row("fixture:a", environment=DOCKERFILE_ENVIRONMENT, files=files, harness="pi")],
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


def test_a_large_declared_disk_is_capped_and_recorded():
    environment = json.dumps({**DOCKERFILE_ENVIRONMENT, "storage_mb": 32768, "cpus": 8, "memory_mb": 16384})
    requirements = shards.environment_requirements(environment, None, "/app")

    assert (requirements.cpus, requirements.memory_mb, requirements.storage_mb) == (8, 16384, 10240)
    assert shards.disk_gb(environment) == (32, 10)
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
        [pool_row("fixture:a", environment=DOCKERFILE_ENVIRONMENT, harness="pi")],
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
    assert task.source.revision == "pool-pin"
    assert task.source.row == "s:0"
    assert isinstance(task.grader, NoGrader)
    assert task.grader.contract == {"grader": "exact-match verifier"}
    assert task.environment_requirements.docker_build is not None


def test_an_agentic_corpus_binds_its_harness_and_limits(tmp_path):
    pool = write_pool(
        tmp_path / "pool.parquet",
        [pool_row("fixture:a", environment=DOCKERFILE_ENVIRONMENT, harness="pi")],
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
    assert [case.item.operation.kind for case in loaded] == ["chat_generation", "chat_generation"]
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


def test_a_rollout_row_measures_the_attempt(tmp_path):
    attempt = {
        "task_id": "fixture:a",
        "outcome": "graded",
        "prompt_tokens": 120,
        "completion_tokens": 340,
        "stop_reason": "stop",
    }
    raw = {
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
        metadata={"reasoning": "thinking through the answer"},
    )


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
    assert all(json.loads(row["transcript"])[-1]["reasoning"] == "thinking through the answer" for row in rows)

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


def test_declared_verifyit_grader_and_per_task_mode_are_used(tmp_path):
    declared = json.dumps({"kind": "verifyit", "mode": "exact", "parameters": {"expected": ["hello"]}})
    row = {**pool_row("fixture:g", grader=declared), "MODE": "chat", "MODE_BASIS": "no_executor"}
    task = shards.seed_task_spec(row, shard=shard("s3://bucket/pool.parquet", ("fixture:g",)), source_row="s:0")
    assert isinstance(task.grader, VerifyitGrader)
    assert task.grader.mode == "exact"
    assert task.labels["mode"] == "chat"
    assert task.labels["mode_basis"] == "no_executor"

    wrong_mode = {**row, "MODE": "agentic"}
    with pytest.raises(ValueError, match="disagrees with shard"):
        shards.seed_task_spec(wrong_mode, shard=shard("s3://bucket/pool.parquet", ("fixture:g",)), source_row="s:0")


@pytest.mark.asyncio
async def test_chat_shard_forwards_config_chat_template_kwargs_and_grades_declared_grader(tmp_path):
    declared = json.dumps({"kind": "verifyit", "mode": "exact", "parameters": {"expected": ["hello"]}})
    pool = write_pool(tmp_path / "pool.parquet", [pool_row("fixture:a", grader=declared)])
    fixture = shard(pool, ("fixture:a",))
    seen_extra: list[dict] = []

    async def capture_model(request):
        seen_extra.append(dict(request.options.get("extra_body", {})))
        return await constant_reply(request)

    cfg_with = run_config().model_copy(update={"chat_template_kwargs": {"reasoning_effort": "max"}})
    out = str(tmp_path / "r1.parquet")
    async with ShellboxContext(()) as machines:
        await shards.run_shard(
            fixture,
            corpus_root=str(tmp_path / "c1"),
            archive_root=str(tmp_path / "a1"),
            rollout_parquet=out,
            config=cfg_with,
            model=capture_model,
            machines=machines,
        )

    cfg_mistral = run_config().model_copy(
        update={"chat_template_kwargs": {}, "generation_extra_body": {"reasoning_effort": "max"}}
    )
    async with ShellboxContext(()) as machines:
        await shards.run_shard(
            fixture,
            corpus_root=str(tmp_path / "c2"),
            archive_root=str(tmp_path / "a2"),
            rollout_parquet=str(tmp_path / "r2.parquet"),
            config=cfg_mistral,
            model=capture_model,
            machines=machines,
        )

    assert seen_extra[0] == {"chat_template_kwargs": {"reasoning_effort": "max"}}
    assert seen_extra[1] == {"reasoning_effort": "max"}
    assert "chat_template_kwargs" not in seen_extra[1]
    (row,) = pq.read_table(out).to_pylist()
    assert row["grade"] == 1.0
    assert row["grader_version"] == "verifyit:exact"
    assert json.loads(row["transcript"])[-1]["reasoning"] == "thinking through the answer"


@pytest.mark.asyncio
async def test_chat_shard_skips_multimodal_rows_for_text_only_teachers_and_runs_them_for_vision(tmp_path):
    declared = json.dumps({"kind": "verifyit", "mode": "exact", "parameters": {"expected": ["hello"]}})
    rows = [
        {**pool_row("fixture:text", grader=declared), "MODALITIES": "text"},
        {**pool_row("fixture:img", grader=declared), "MODALITIES": "text,image"},
    ]
    pool = write_pool(tmp_path / "pool.parquet", rows)
    fixture = shard(pool, ("fixture:text", "fixture:img"))

    text_only_model = run_config().model.model_copy(update={"serving": {"limit_mm_per_prompt": '{"image":0}'}})
    text_only_cfg = run_config().model_copy(update={"model": text_only_model})
    out_text = str(tmp_path / "text_only.parquet")
    async with ShellboxContext(()) as machines:
        await shards.run_shard(
            fixture,
            corpus_root=str(tmp_path / "ct"),
            archive_root=str(tmp_path / "at"),
            rollout_parquet=out_text,
            config=text_only_cfg,
            model=constant_reply,
            machines=machines,
        )
    assert [r["pool_task_key"] for r in pq.read_table(out_text).to_pylist()] == ["fixture:text"]

    vision_model = run_config().model.model_copy(update={"serving": {"limit_mm_per_prompt": '{"image":1}'}})
    vision_cfg = run_config().model_copy(update={"model": vision_model})
    out_vision = str(tmp_path / "vision.parquet")
    async with ShellboxContext(()) as machines:
        await shards.run_shard(
            fixture,
            corpus_root=str(tmp_path / "cv"),
            archive_root=str(tmp_path / "av"),
            rollout_parquet=out_vision,
            config=vision_cfg,
            model=constant_reply,
            machines=machines,
        )
    assert sorted(r["pool_task_key"] for r in pq.read_table(out_vision).to_pylist()) == ["fixture:img", "fixture:text"]
