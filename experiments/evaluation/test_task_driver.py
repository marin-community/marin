# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise driver recovery through HTTP, FineStore, and Iris RPC boundaries."""

import json
import os
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from inspect import signature
from types import SimpleNamespace

import httpx
import openai
import pytest
from evalrecords.records import JudgeIdentity
from evalrecords.rollout_attempts import ATTEMPTS_TABLE
from finestore.reader import ReadView
from fray.local_backend import LocalClient
from iris.client.client import IrisClient, IrisContext, Job, iris_ctx_scope
from iris.cluster.client import remote_client
from iris.cluster.secrets import task_secret_values, write_task_secrets
from iris.cluster.types import Entrypoint, ResourceSpec
from iris.rpc import controller_pb2, job_pb2
from marin.evaluation import task_worker
from marin.rollouts.evaluation import EvaluationInfrastructureError, EvaluationRunConfig, ModelIdentity
from rigging.secrets import SECRETS_DIR_ENV
from rolloutengine.models import RolloutLimits
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend, CommandSemantics, NetworkPolicy, PackageSpec
from shellbox.requirements import MachineRuntimeSpec
from taskcompendium.convert.answers import exact_answer_task
from taskcompendium.evaluation.corpus import chat_item
from taskcompendium.evaluation.spec import (
    AgentEpisode,
    EpisodeInputs,
    EpisodeLimits,
    EvaluationItem,
    EvaluationProtocol,
    Metric,
    MetricKind,
    OperationKind,
    Sampling,
    ShellAgent,
    SummaryKind,
    TrialPolicy,
)
from taskcompendium.models import (
    AgentMachine,
    EnvironmentRequirements,
    ExitCodeReward,
    GraderMachine,
    ScriptGrader,
    TaskSpec,
)
from taskcompendium.pipeline.evaluation import publish_evaluation_corpus
from taskcompendium.pipeline.inputs import SourceFiles, SourceFormat
from taskcompendium.pipeline.models import IntendedUse, SourceRecipe
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast
from zephyr.context import ZephyrContext

from experiments.evals import served_qwen3
from experiments.evaluation import task_driver
from experiments.evaluation.task_driver import SOLVER_API_KEY, SOLVER_ENDPOINT, execute_with_retries, submit_evaluation


@pytest.fixture
def driver_config():
    return EvaluationRunConfig(
        model=ModelIdentity(
            name="solver",
            revision="model-pin",
            tokenizer="solver",
            tokenizer_revision="tokenizer-pin",
            context_window=1024,
            serving={"backend": "fixture"},
        ),
        max_tokens=16,
        concurrency=1,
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


def recovery_task(row, _context):
    task = exact_answer_task(row, prompt=row.data["question"], answers=("red",), ignore_case=False)
    return task.model_copy(update={"tags": ("eval",)})


@pytest.fixture
def recovery_corpora(tmp_path):
    client = LocalClient()
    roots = []
    try:
        with ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "chunks")) as context:
            for name in ("colors", "paints"):
                source = tmp_path / name
                source.mkdir()
                (source / "rows.jsonl").write_text(
                    "".join(json.dumps({"question": f"{name}/{index}"}) + "\n" for index in range(2))
                )
                recipe = SourceRecipe(
                    name=name,
                    version="1",
                    source=SourceFiles(name, "pinned", ("rows.jsonl",), SourceFormat.JSONL),
                    convert=recovery_task,
                    rubric=None,
                    controls=None,
                    intended_use=IntendedUse.EVAL,
                )
                protocol = EvaluationProtocol(
                    benchmark=name,
                    version="1",
                    operation="chat_generation",
                    sampling=Sampling(
                        temperature=0, top_p=None, top_k=None, max_tokens=8, stop=(), chat_template_kwargs={}
                    ),
                    trials=TrialPolicy(count=2, seed=7),
                    metrics=(Metric(name="accuracy", kind=MetricKind.BINARY, higher_is_better=True),),
                    primary_metric="accuracy",
                    summary=SummaryKind.MEAN,
                )
                output = tmp_path / (name + "-published")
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


@dataclass
class RecoveryEndpoint:
    failures_remaining: int
    status: int = 503
    requests: list[dict] = field(default_factory=list)

    def handle(self, request):
        payload = json.loads(request.content)
        self.requests.append(payload)
        question = payload["messages"][-1]["content"]
        if question == "colors/0" and payload["seed"] == 7 and self.failures_remaining:
            self.failures_remaining -= 1
            # The client retries a transient failure after the endpoint's requested delay.
            return httpx.Response(
                self.status, json={"error": {"message": "temporary fixture failure"}}, headers={"retry-after-ms": "1"}
            )
        content = "blue" if question == "paints/1" else "red"
        return httpx.Response(
            200,
            json={
                "id": f"response-{len(self.requests)}",
                "object": "chat.completion",
                "created": 0,
                "model": "solver",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            },
        )


@pytest.fixture
def recovery_endpoint(monkeypatch):
    # One logical request fails: the client's first request and each of its retries.
    endpoint = RecoveryEndpoint(failures_remaining=task_worker.MODEL_REQUEST_RETRIES + 1)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[BOS]": 0, "[UNK]": 1}, unk_token="[UNK]")),
        bos_token="[BOS]",
        unk_token="[UNK]",
        chat_template="{% for message in messages %}{{ message['content'] }} {% endfor %}",
    )
    monkeypatch.setattr(task_worker, "load_tokenizer", lambda *_args, **_kwargs: tokenizer)

    def client(**kwargs):
        return openai.AsyncOpenAI(
            **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(endpoint.handle))
        )

    monkeypatch.setattr(task_worker, "AsyncOpenAI", client)
    monkeypatch.setattr("rigging.timing.time.sleep", lambda _delay: None)
    return endpoint


def test_retry_drains_later_corpora_and_resumes_only_failed_attempt_with_same_seed(
    tmp_path, recovery_corpora, recovery_endpoint, driver_config
):
    output = str(tmp_path / "results")
    execute_with_retries(recovery_corpora, output, driver_config, "http://fixture.test/v1", "unused", None)
    terminal = [row for row in ReadView(output).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    failed = [row for row in terminal if row["outcome"] == "infra_error"]
    graded = [row for row in terminal if row["outcome"] == "graded"]
    assert len(failed) == 1 and len(graded) == 8
    assert [(row["task_id"], row["retry"], row["seed"]) for row in graded if row["retry"]] == [
        (failed[0]["task_id"], 1, 7)
    ]
    assert recovery_endpoint.requests[-1] == recovery_endpoint.requests[0]
    assert {(r["messages"][-1]["content"], r["seed"]) for r in recovery_endpoint.requests[:-1]} == {
        (f"{name}/{index}", seed) for name in ("colors", "paints") for index in range(2) for seed in (7, 8)
    }
    reader = ReadView(output)
    assert sum(dict(row["metrics"]).get("accuracy", 0) for row in reader.iter_rows("samples")) == 6
    assert (
        json.loads(reader.read_blob(failed[0]["result_blob"]))["failure_evidence"]["provider_error"]["message"]
        == "temporary fixture failure"
    )


def test_retry_exhaustion_preserves_all_failed_physical_attempts_and_later_grades(
    tmp_path, recovery_corpora, recovery_endpoint, driver_config
):
    recovery_endpoint.failures_remaining = task_worker.DEFAULT_MAX_ATTEMPTS * (task_worker.MODEL_REQUEST_RETRIES + 1)
    output = str(tmp_path / "results")
    with pytest.raises(EvaluationInfrastructureError):
        execute_with_retries(recovery_corpora, output, driver_config, "http://fixture.test/v1", "unused", None)
    terminal = [row for row in ReadView(output).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert sorted(row["retry"] for row in terminal if row["outcome"] == "infra_error") == list(
        range(task_worker.DEFAULT_MAX_ATTEMPTS)
    )
    assert len([row for row in terminal if row["outcome"] == "graded"]) == 7


def test_in_process_graded_runs_without_bubblewrap(
    tmp_path, recovery_corpora, recovery_endpoint, driver_config, monkeypatch
):
    recovery_endpoint.failures_remaining = 0

    monkeypatch.setattr(
        "shellbox.deployment.LocalMachineFactory",
        lambda cgroup_parent=None: LocalMachineFactory(bwrap=tmp_path / "missing-bwrap", cgroup_parent=cgroup_parent),
    )
    output = str(tmp_path / "results")
    execute_with_retries(recovery_corpora, output, driver_config, "http://fixture.test/v1", "unused", None)
    terminal = [row for row in ReadView(output).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert [row["outcome"] for row in terminal] == ["graded"] * 8


@pytest.mark.parametrize(
    "status,error_type", [(400, openai.BadRequestError), (401, openai.AuthenticationError), (404, openai.NotFoundError)]
)
def test_permanent_endpoint_errors_propagate_without_retry(
    tmp_path, recovery_corpora, recovery_endpoint, driver_config, status, error_type
):
    recovery_endpoint.failures_remaining = 10
    recovery_endpoint.status = status
    output = str(tmp_path / "results")
    with pytest.raises(ExceptionGroup) as error:
        execute_with_retries(recovery_corpora, output, driver_config, "http://fixture.test/v1", "unused", None)
    assert error.value.subgroup(error_type) is not None
    terminal = [row for row in ReadView(output).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert [(row["retry"], row["outcome"]) for row in terminal] == [(0, "infra_error")]


@pytest.fixture
def iris_submission(monkeypatch):
    requests = []

    def launch(request, **_kwargs):
        requests.append(request)
        return controller_pb2.Controller.LaunchJobResponse(job_id=request.name)

    monkeypatch.setattr(
        remote_client,
        "ControllerServiceClientSync",
        lambda **_kwargs: SimpleNamespace(launch_job=launch, close=lambda: None),
    )
    with IrisClient.remote("http://controller.invalid") as client:
        yield client, requests


def test_submission_serializes_iris_timeout_and_separates_connection_secrets(iris_submission, driver_config):
    client, requests = iris_submission
    connections = {SOLVER_ENDPOINT: "https://solver.invalid/scoped/secret-token", SOLVER_API_KEY: "secret-solver-key"}
    job = submit_evaluation(
        client,
        ("s3://fixture/corpus",),
        "s3://fixture/results",
        driver_config,
        name="evaluation",
        resources=ResourceSpec(cpu=2, memory="4g", disk="8g"),
        timeout=73,
        secrets=connections,
    )
    (request,) = requests
    assert job.job_id.to_wire() == request.name
    assert request.timeout.milliseconds == 73_000
    assert request.container_profile == job_pb2.CONTAINER_PROFILE_PRIVILEGED
    assert request.tags == job_pb2.JobTags(category="evaluation")
    assert not request.resources.HasField("device")
    for name, value in connections.items():
        assert request.environment.secrets[name] == value
        assert value.encode() not in request.entrypoint.SerializeToString()


def test_worker_regrades_a_responses_root_without_asking_the_endpoint_again(
    tmp_path, recovery_corpora, recovery_endpoint, driver_config, monkeypatch
):
    recovery_endpoint.failures_remaining = 0
    source, output = str(tmp_path / "results"), str(tmp_path / "regraded")
    execute_with_retries(recovery_corpora, source, driver_config, "http://fixture.test/v1", "unused", None)
    asked = len(recovery_endpoint.requests)
    monkeypatch.setenv(SOLVER_ENDPOINT, "http://fixture.test/v1")
    monkeypatch.setenv(SOLVER_API_KEY, "unused")

    task_worker.run_worker(recovery_corpora, output, driver_config, 1, source)

    assert len(recovery_endpoint.requests) == asked == 8
    terminal = [row for row in ReadView(output).iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert [(row["outcome"], row["completion_tokens"]) for row in terminal] == [("graded", 1)] * 8
    assert sum(dict(row["metrics"]).get("accuracy", 0) for row in ReadView(output).iter_rows("samples")) == 6


def test_cli_sends_the_responses_root_to_the_iris_worker(tmp_path, iris_submission, driver_config, monkeypatch):
    client, requests = iris_submission
    config_path = tmp_path / "run.json"
    config_path.write_text(driver_config.model_dump_json())
    monkeypatch.setenv("OPENAI_API_KEY", "secret-solver-key")
    monkeypatch.setattr(task_driver, "open_iris_client", lambda **_kwargs: nullcontext(client))
    monkeypatch.setattr(
        "sys.argv",
        [
            "task_driver",
            "--config",
            str(config_path),
            "--endpoint",
            "https://solver.invalid/v1",
            "--dataset",
            "s3://fixture/corpus",
            "--output",
            "s3://fixture/regraded",
            "--responses-from",
            "s3://fixture/results",
            "--no-wait",
        ],
    )

    task_driver.main()

    (request,) = requests
    worker, arguments, options = Entrypoint.from_proto(request.entrypoint).resolve()
    assert worker is task_worker.run_worker
    assert signature(worker).bind(*arguments, **options).arguments["responses_from"] == "s3://fixture/results"


@pytest.mark.parametrize("credential", ["EVAL_KEY", None])
def test_cli_uses_only_the_declared_daytona_account(tmp_path, iris_submission, driver_config, monkeypatch, credential):
    client, requests = iris_submission
    deployment = ShellboxConfig(
        order=(Backend.DAYTONA,),
        options={Backend.DAYTONA: {"api_key_env": credential}} if credential is not None else {},
    )
    config_path = tmp_path / "run.json"
    config_path.write_text(driver_config.model_copy(update={"deployment": deployment}).model_dump_json())
    monkeypatch.setenv("DAYTONA_API_KEY", "generic-account-key")
    monkeypatch.setenv("EVAL_KEY", "eval-account-key")
    monkeypatch.setenv("OPENAI_API_KEY", "solver-key")
    monkeypatch.setattr(task_driver, "open_iris_client", lambda **_kwargs: nullcontext(client))
    monkeypatch.setattr(
        "sys.argv",
        [
            "task_driver",
            "--config",
            str(config_path),
            "--endpoint",
            "https://solver.invalid/v1",
            "--dataset",
            "s3://fixture/corpus",
            "--output",
            "s3://fixture/results",
            "--no-wait",
        ],
    )

    if credential is None:
        with pytest.raises(ValueError, match="api_key_env"):
            task_driver.main()
        assert not requests
    else:
        task_driver.main()
        (request,) = requests
        assert request.environment.secrets["EVAL_KEY"] == "eval-account-key"
        assert "DAYTONA_API_KEY" not in request.environment.secrets


TASK_TOKEN = "fixture-task-token"


def secret_task(row, _context):
    """The row names the machine that reads the run's task secret; its grader passes only when it holds the value."""
    task = exact_answer_task(row, prompt=row.data["question"], answers=("red",), ignore_case=False)
    shell = EnvironmentRequirements(
        command_semantics=CommandSemantics.SHELL_SIMULATOR, package_spec=PackageSpec(), capabilities=("shell",)
    )
    reads_secret = shell.model_copy(update={"environment_variables": {"TASK_TOKEN": "${FIXTURE_TASK_TOKEN}"}})
    if row.data["question"] == "task machine":
        environment, placement = reads_secret, AgentMachine()
    else:
        environment, placement = shell, GraderMachine(environment=reads_secret)
    grader = ScriptGrader(
        argv=("sh", "-c", f'test "$TASK_TOKEN" = {TASK_TOKEN}'),
        cwd=None,
        placement=placement,
        answer_path=None,
        reward=ExitCodeReward(),
    )
    return TaskSpec.model_validate(
        {**dict(task), "tags": ("eval",), "environment_requirements": environment, "grader": grader}
    )


def shell_episode(task):
    limits = EpisodeLimits(
        max_turns=1,
        max_total_tokens=None,
        model_turn_timeout=10,
        total_turn_timeout=10,
        verifier_timeout=10,
        attempt_timeout=30,
    )
    return EvaluationItem(
        task_id=task.id,
        source_row=task.source.row,
        operation=AgentEpisode(harness=ShellAgent(), limits=limits),
        episode=EpisodeInputs(network=NetworkPolicy.DENY),
    )


@pytest.fixture
def secret_corpus(tmp_path):
    """Agent episodes whose task machine, or whose fresh grader machine, reads the run's task secret."""
    source = tmp_path / "secrets"
    source.mkdir()
    rows = ({"question": "task machine"}, {"question": "grader machine"})
    (source / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    recipe = SourceRecipe(
        name="secrets",
        version="1",
        source=SourceFiles("secrets", "pinned", ("rows.jsonl",), SourceFormat.JSONL),
        convert=secret_task,
        rubric=None,
        controls=None,
        intended_use=IntendedUse.EVAL,
    )
    protocol = EvaluationProtocol(
        benchmark="secrets",
        version="1",
        operation=OperationKind.AGENT_EPISODE,
        sampling=Sampling(temperature=0, top_p=None, top_k=None, max_tokens=8, stop=(), chat_template_kwargs={}),
        trials=TrialPolicy(count=1, seed=None),
        metrics=(Metric(name="accuracy", kind=MetricKind.BINARY, higher_is_better=True),),
        primary_metric="accuracy",
        summary=SummaryKind.MEAN,
    )
    output = tmp_path / "secrets-published"
    client = LocalClient()
    try:
        with ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "chunks")) as context:
            publish_evaluation_corpus(recipe, protocol, shell_episode, context, str(source), str(output))
    finally:
        client.shutdown()
    return str(output)


def test_iris_worker_grades_tasks_whose_machines_read_the_run_task_secrets(
    tmp_path, secret_corpus, recovery_endpoint, iris_submission, driver_config, monkeypatch
):
    client, requests = iris_submission
    task_machine = MachineRuntimeSpec(
        network=NetworkPolicy.DENY,
        cpus=None,
        memory_mb=None,
        storage_mb=None,
        gpus=0,
        startup_timeout=60,
        cleanup_timeout=10,
    )
    config = driver_config.model_copy(
        update={
            "task_secrets": ("FIXTURE_TASK_TOKEN",),
            "task_machine": task_machine,
            # ShellSim machines stand in for local ones, which need a host sandbox.
            "deployment": ShellboxConfig(order=(Backend.SHELLSIM,)),
        }
    )
    config_path = tmp_path / "run.json"
    config_path.write_text(config.model_dump_json())
    monkeypatch.setenv("OPENAI_API_KEY", "secret-solver-key")
    monkeypatch.setenv("FIXTURE_TASK_TOKEN", TASK_TOKEN)
    monkeypatch.setattr(task_driver, "open_iris_client", lambda **_kwargs: nullcontext(client))
    monkeypatch.setattr(
        "sys.argv",
        [
            "task_driver",
            "--config",
            str(config_path),
            "--endpoint",
            "http://fixture.test/v1",
            "--dataset",
            "s3://fixture/corpus",
            "--output",
            "s3://fixture/results",
            "--no-wait",
        ],
    )
    task_driver.main()

    (request,) = requests
    assert TASK_TOKEN.encode() not in request.entrypoint.SerializeToString()
    # An Iris worker receives the job's secrets only as files.
    secrets = tmp_path / "worker-secrets"
    write_task_secrets(task_secret_values(request.environment), secrets, uid=os.getuid(), gid=os.getgid())
    monkeypatch.setenv(SECRETS_DIR_ENV, str(secrets))
    for name in request.environment.secrets:
        monkeypatch.delenv(name, raising=False)
    worker, arguments, options = Entrypoint.from_proto(request.entrypoint).resolve()
    run = signature(worker).bind(*arguments, **options)
    # Local directories stand in for the submitted object-storage roots.
    output = str(tmp_path / "results")
    run.arguments.update(datasets=(secret_corpus,), output=output)
    worker(*run.args, **run.kwargs)

    reader = ReadView(output)
    terminal = [row for row in reader.iter_rows(ATTEMPTS_TABLE) if row["phase"] == "finished"]
    assert [row["outcome"] for row in terminal] == ["graded", "graded"]
    # Each grader passed, so the machine it ran in held the secret's value.
    assert [dict(row["metrics"])["accuracy"] for row in reader.iter_rows("samples")] == [1, 1]


def test_served_cli_submits_through_task_client_with_private_judge_connection(
    tmp_path, monkeypatch, iris_submission, driver_config
):
    client, requests = iris_submission
    config = driver_config.model_copy(
        update={"judge": JudgeIdentity(deployment="judge-pin", models={"judge": "revision"}, default_model="judge")}
    )
    config_path = tmp_path / "run.json"
    config_path.write_text(config.model_dump_json())
    endpoint = SimpleNamespace(base_url="http://solver.invalid/scoped/private-token", api_key="private-solver-key")
    monkeypatch.setattr(
        served_qwen3,
        "remote_inference",
        lambda _config: nullcontext(SimpleNamespace(model=SimpleNamespace(endpoint=endpoint))),
    )
    monkeypatch.setattr(Job, "wait", lambda *_args, **_kwargs: None)
    monkeypatch.setenv("TEST_EVALUATION_JUDGE_KEY", "private-judge-key")
    monkeypatch.setattr(
        "sys.argv",
        [
            "served_qwen3",
            "--config",
            str(config_path),
            "--dataset",
            "s3://fixture/corpus",
            "--output",
            "s3://fixture/results",
            "--judge-endpoint",
            "http://judge.invalid/private-token",
            "--judge-api-key-env",
            "TEST_EVALUATION_JUDGE_KEY",
        ],
    )
    with iris_ctx_scope(IrisContext(job_id=None, client=client)):
        served_qwen3.main()
    (request,) = requests
    expected_secrets = {
        SOLVER_ENDPOINT: endpoint.base_url,
        SOLVER_API_KEY: endpoint.api_key,
        task_driver.JUDGE_ENDPOINT: "http://judge.invalid/private-token",
        task_driver.JUDGE_API_KEY: "private-judge-key",
    }
    for name, secret in expected_secrets.items():
        assert request.environment.secrets[name] == secret
        assert secret.encode() not in request.entrypoint.SerializeToString()
