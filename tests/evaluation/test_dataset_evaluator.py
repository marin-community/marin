# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Model admission follows the running server's context limit."""

from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from evalrecords.records import (
    CuratedAgentRef,
    CuratedSettings,
    TaskMachineSettings,
)
from iris.client.client import IrisClient, IrisContext, Job, iris_ctx_scope
from iris.cluster.client import remote_client
from iris.cluster.types import JobName
from iris.rpc import controller_pb2, job_pb2
from marin.evaluation.dataset_evaluator import CURATED_IMAGE_BACKENDS, DatasetEvaluator, runtime_config
from marin.evaluation.eval_env import DAYTONA_EVAL_API_KEY_ENV
from marin.evaluation.hardware import Platform
from marin.evaluation.model_config import AgentConfig, GenerationConfig, ModelConfig, ServeConfig, load_model_config
from marin.evaluation.task_worker import (
    HF_TOKEN_SECRET,
    JUDGE_API_KEY,
    JUDGE_ENDPOINT,
    SOLVER_API_KEY,
    SOLVER_ENDPOINT,
)
from marin.inference.types import InferenceBackendState
from openai import OpenAI
from rigging.secrets import COREWEAVE_SECRET_NAMES, SECRETS_DIR_ENV
from rolloutengine.agents.mini_swe.agent import MiniSweModelFormat
from shellbox.deployment import DAYTONA_EGRESS
from shellbox.machine import Backend

from experiments.evaluation.evals import resolve_evaluations
from experiments.evaluation.launch import LaunchSpec, prepare_evaluation_batch

SERVED_CONTEXT = 4096
MODEL = ModelConfig(
    name="solver",
    location="example/solver",
    revision="pinned",
    tokenizer_revision="tokenizer-pin",
    serve=ServeConfig(max_model_len=8192),
    generation=GenerationConfig(max_gen_toks=8192),
)
SESSION = SimpleNamespace(
    model=SimpleNamespace(endpoint=SimpleNamespace(base_url="http://server/v1", api_key=None, model="served-alias"))
)
AGENT = CuratedAgentRef(harness="terminus-2", revision="1", max_input_tokens=4096, max_output_tokens=2048)


@pytest.fixture
def created(monkeypatch) -> list[int]:
    """Serve a model list whose creation timestamp the test can change."""
    created = [100]

    def endpoint(request):
        assert request.url.path == "/v1/models"
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {
                        "id": "served-alias",
                        "object": "model",
                        "created": created[0],
                        "owned_by": "vllm",
                        "max_model_len": SERVED_CONTEXT,
                    }
                ],
            },
        )

    def client(**kwargs):
        return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(endpoint)))

    monkeypatch.setattr("marin.evaluation.dataset_evaluator.OpenAI", client)
    return created


@pytest.fixture
def submitted(monkeypatch) -> dict:
    """Capture the evaluation worker submission and finish it immediately."""
    request: dict = {}

    class Client:
        def submit(self, **kwargs):
            request.update(kwargs)
            return SimpleNamespace(job_id="/test/eval", wait=lambda **_kwargs: None)

    monkeypatch.setattr("marin.evaluation.dataset_evaluator.iris_ctx", lambda: SimpleNamespace(client=Client()))
    return request


@pytest.mark.parametrize("track", ["frontierscience-olympiad", "frontierscience-research"])
def test_frontierscience_worker_receives_named_judge(track, tmp_path, created, submitted):
    spec = LaunchSpec(
        model=MODEL,
        evals=resolve_evaluations(track),
        platform=Platform.GPU,
        accelerator="H100x1",
        limit=1,
        records_prefix=str(tmp_path),
        submission_cluster="marin",
        federated_cluster="cw-rno2a",
        priority_band=0,
    )
    (evaluation,) = prepare_evaluation_batch(spec).evaluations
    evaluation.executor(
        SESSION, str(tmp_path), {JUDGE_API_KEY: "fixture-key"}, backend_state=lambda: InferenceBackendState.READY
    )

    _, (datasets, _, config, _), _ = submitted["entrypoint"].resolve()
    assert len(datasets) == 1
    assert evaluation.identity.eval_ref.name == track
    assert submitted["environment"].secrets[JUDGE_API_KEY] == "fixture-key"
    assert submitted["environment"].secrets[JUDGE_ENDPOINT] == "https://api.together.xyz/v1"
    assert config.judge.default_model == "openai/gpt-oss-120b"
    assert submitted["container_profile"] == job_pb2.CONTAINER_PROFILE_USERNS


def test_context_admission_uses_server_limit_and_resume_identity_ignores_server_timestamp(created):
    model = replace(MODEL, evaluation_request_timeout=21600)
    settings = CuratedSettings(max_tokens=8192, source_limit=2, seed=42, judge=None)
    first = runtime_config(model, settings, SESSION)
    assert first.model.context_window == SERVED_CONTEXT
    assert first.max_tokens == SERVED_CONTEXT - 1
    # Long-context requests must survive both the turn and enclosing attempt deadlines.
    assert first.limits.attempt_timeout > first.limits.model_turn_timeout >= 21600
    created[0] += 100
    assert runtime_config(model, settings, SESSION) == first


@pytest.mark.parametrize(
    ("agent_kwargs", "model_format"),
    [({}, MiniSweModelFormat.OPENAI), ({"model_format": "k2_horizon"}, MiniSweModelFormat.K2_HORIZON)],
)
def test_runs_take_mini_swe_agents_history_format_from_the_models_agent_arguments(created, agent_kwargs, model_format):
    model = replace(MODEL, agent=AgentConfig(agent_kwargs=agent_kwargs))

    config = runtime_config(model, CuratedSettings(), SESSION)

    assert config.mini_swe_model_format is model_format
    # The default format leaves the identity of runs that predate the setting unchanged.
    assert ("mini_swe_model_format" in config.model_dump(mode="json")) is (model_format is MiniSweModelFormat.K2_HORIZON)


@pytest.mark.parametrize(("agent_arguments", "interleaved"), [("{}", False), ("{interleaved_thinking: true}", True)])
def test_runs_take_terminus_reasoning_replay_from_the_models_catalog_entry(
    created, tmp_path, agent_arguments, interleaved
):
    entry = tmp_path / "model.yaml"
    entry.write_text(f"name: solver\nlocation: example/solver\nagent:\n  agent_kwargs: {agent_arguments}\n")
    model = replace(load_model_config(entry), revision="pinned", tokenizer_revision="tokenizer-pin")

    config = runtime_config(model, CuratedSettings(), SESSION)

    assert config.terminus_interleaved_thinking is interleaved
    # Runs of models that do not replay reasoning keep their identity.
    assert ("terminus_interleaved_thinking" in config.model_dump(mode="json")) is interleaved


@pytest.mark.parametrize("backend", CURATED_IMAGE_BACKENDS)
def test_agent_worker_runs_planned_task_machines_with_daytona_credentials_only_for_daytona(created, submitted, backend):
    model = replace(MODEL, serve=ServeConfig(max_model_len=SERVED_CONTEXT))
    settings = CuratedSettings(task_machine=TaskMachineSettings(backend=backend, cpus=2, memory_mb=4096))
    evaluator = DatasetEvaluator(("s3://corpora/agent",), model, settings, agent=AGENT)
    daytona = backend is Backend.DAYTONA
    # The launcher grants the eval-org key only to Daytona evaluations.
    env_vars = {DAYTONA_EVAL_API_KEY_ENV: "eval-org-key"} if daytona else {}

    evaluator(SESSION, "s3://results/agent", env_vars, backend_state=lambda: InferenceBackendState.READY)

    _, args, _ = submitted["entrypoint"].resolve()
    task_machine = args[2].task_machine
    assert (args[2].deployment.order[0], task_machine.cpus, task_machine.memory_mb) == (backend, 2, 4096)
    assert submitted["tags"] == job_pb2.JobTags(category="evaluation")
    environment = submitted["environment"]
    assert (environment.secrets.get(DAYTONA_EVAL_API_KEY_ENV) == "eval-org-key") is daytona
    assert (tuple(submitted["egress_allow"]) == DAYTONA_EGRESS) is daytona
    assert ("daytona" in environment.setup_scripts[0]) is daytona
    assert submitted["container_profile"] == job_pb2.CONTAINER_PROFILE_USERNS


def test_agent_worker_receives_task_secrets_as_secrets_its_run_may_resolve(created, submitted):
    model = replace(MODEL, serve=ServeConfig(max_model_len=SERVED_CONTEXT))
    settings = CuratedSettings(task_machine=TaskMachineSettings(backend=Backend.LOCAL))
    evaluator = DatasetEvaluator(
        ("s3://corpora/agent",), model, settings, agent=AGENT, task_secrets=("SEC_EDGAR_API_KEY",)
    )

    evaluator(
        SESSION,
        "s3://results/agent",
        {"SEC_EDGAR_API_KEY": "edgar-key"},
        backend_state=lambda: InferenceBackendState.READY,
    )

    _, args, _ = submitted["entrypoint"].resolve()
    assert args[2].task_secrets == ("SEC_EDGAR_API_KEY",)
    environment = submitted["environment"]
    assert environment.secrets["SEC_EDGAR_API_KEY"] == "edgar-key"


def test_agent_worker_rejects_a_server_window_other_than_the_planned_one(created, submitted):
    settings = CuratedSettings(task_machine=TaskMachineSettings())
    evaluator = DatasetEvaluator(("s3://corpora/agent",), MODEL, settings, agent=AGENT)

    with pytest.raises(ValueError, match="planned agent window"):
        evaluator(SESSION, "s3://results/agent", {}, backend_state=lambda: InferenceBackendState.READY)
    assert submitted == {}


def test_runs_carry_the_serving_chat_template_override_without_changing_runs_that_have_none(created):
    template = "{% for message in messages %}{{ message['content'] }}{% endfor %}"
    model = replace(MODEL, serve=replace(MODEL.serve, chat_template=template))

    assert runtime_config(model, CuratedSettings(), SESSION).model.chat_template == template
    assert "chat_template" not in runtime_config(MODEL, CuratedSettings(), SESSION).model.model_dump(mode="json")


@pytest.fixture
def wire_requests(monkeypatch):
    """Capture LaunchJobRequests serialized by a real IrisClient inside a parent job."""
    requests: list[controller_pb2.Controller.LaunchJobRequest] = []

    def launch(request, **_kwargs):
        requests.append(request)
        return controller_pb2.Controller.LaunchJobResponse(job_id=request.name)

    monkeypatch.setattr(
        remote_client,
        "ControllerServiceClientSync",
        lambda **_kwargs: SimpleNamespace(launch_job=launch, close=lambda: None),
    )
    monkeypatch.setattr(Job, "wait", lambda *_args, **_kwargs: None)
    with IrisClient.remote("http://controller.invalid") as client:
        with iris_ctx_scope(IrisContext(job_id=JobName.root("test-user", "eval-orchestrator"), client=client)):
            yield requests


def test_worker_isolates_parent_secrets_and_forwards_only_required_credentials(
    created, wire_requests, tmp_path, monkeypatch
):
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    for name, value in {
        "CW_KEY_ID": "minted-cw-id",
        "CW_KEY_SECRET": "minted-cw-secret",
        HF_TOKEN_SECRET: "hf-token",
        "WANDB_API_KEY": "parent-wandb",
        DAYTONA_EVAL_API_KEY_ENV: "other-eval-daytona",
        "OPENAI_API_KEY": "parent-openai",
        "OTHER_BENCHMARK_SECRET": "other-eval-secret",
    }.items():
        (secrets_dir / name).write_text(value)
    monkeypatch.setenv(SECRETS_DIR_ENV, str(secrets_dir))
    monkeypatch.setenv("WANDB_API_KEY", "env-wandb")

    evaluator = DatasetEvaluator(("s3://corpora/ifbench",), MODEL, CuratedSettings())
    evaluator(SESSION, "s3://results/ifbench", {}, backend_state=lambda: InferenceBackendState.READY)

    (request,) = wire_requests
    assert dict(request.environment.secrets) == {
        SOLVER_ENDPOINT: "http://server/v1",
        SOLVER_API_KEY: "local-endpoint",
        "CW_KEY_ID": "minted-cw-id",
        "CW_KEY_SECRET": "minted-cw-secret",
        HF_TOKEN_SECRET: "hf-token",
    }


def test_worker_explicit_secrets_override_unreadable_ambient_files(created, wire_requests, tmp_path, monkeypatch):
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / HF_TOKEN_SECRET).write_bytes(b"\xff\xfe")
    monkeypatch.setenv(SECRETS_DIR_ENV, str(secrets_dir))

    evaluator = DatasetEvaluator(("s3://corpora/ifbench",), MODEL, CuratedSettings(), task_secrets=(HF_TOKEN_SECRET,))
    evaluator(
        SESSION,
        "s3://results/ifbench",
        {HF_TOKEN_SECRET: "explicit-hf"},
        backend_state=lambda: InferenceBackendState.READY,
    )

    (request,) = wire_requests
    assert dict(request.environment.secrets) == {
        SOLVER_ENDPOINT: "http://server/v1",
        SOLVER_API_KEY: "local-endpoint",
        HF_TOKEN_SECRET: "explicit-hf",
    }


def test_worker_does_not_forward_ambient_shell_coreweave_keys(created, wire_requests, tmp_path, monkeypatch):
    secrets_dir = tmp_path / "empty-secrets"
    secrets_dir.mkdir()
    monkeypatch.setenv(SECRETS_DIR_ENV, str(secrets_dir))
    monkeypatch.delenv(HF_TOKEN_SECRET, raising=False)
    for name in COREWEAVE_SECRET_NAMES:
        monkeypatch.setenv(name, f"shell-{name}")

    evaluator = DatasetEvaluator(("s3://corpora/ifbench",), MODEL, CuratedSettings())
    evaluator(SESSION, "s3://results/ifbench", {}, backend_state=lambda: InferenceBackendState.READY)

    (request,) = wire_requests
    assert dict(request.environment.secrets) == {
        SOLVER_ENDPOINT: "http://server/v1",
        SOLVER_API_KEY: "local-endpoint",
    }
