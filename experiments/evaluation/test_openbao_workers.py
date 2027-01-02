# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""End-to-end OpenBao secret-ref preflight and worker resolution for curated evaluations."""

import json
import threading
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from evalrecords.records import (
    EvaluationOverrides,
    EvaluationSelection,
    JudgeIdentity,
    RunStatus,
    TaskMachineSettings,
    read_record,
    record_path,
)
from evalrecords.rollout_results import score_curated_record
from fray.local_backend import LocalClient
from iris.cluster.types import SecretBehavior
from iris.rpc import job_pb2
from marin.evaluation import dataset_evaluator
from marin.evaluation import runner as evaluation_runner
from marin.evaluation.hardware import Platform
from marin.evaluation.runner import run_evaluation_steps
from marin.evaluation.task_worker import JUDGE_API_KEY
from marin.inference.types import InferenceBackendState
from rigging.secrets import SECRETS_DIR_ENV, SecretResolutionError
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.context import ShellboxContext
from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend, CommandSemantics, MachineSpec, PackageSpec
from taskcompendium.convert.answers import answer_task
from taskcompendium.evaluation.spec import (
    AgentEpisode,
    EpisodeInputs,
    EpisodeLimits,
    EvaluationItem,
    EvaluationProtocol,
    Metric,
    MetricKind,
    Sampling,
    ShellAgent,
    SummaryKind,
    TrialPolicy,
)
from taskcompendium.models import EnvironmentRequirements
from taskcompendium.pipeline.evaluation import publish_evaluation_corpus
from taskcompendium.pipeline.inputs import ConversionContext, SourceFiles, SourceFormat
from taskcompendium.pipeline.models import IntendedUse, RawRow, SourceRecipe
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast
from verifyit.spec import JudgeCompletionPolicy, JudgeSpec
from zephyr.context import ZephyrContext

from experiments.evaluation import launch as evaluation_launch
from experiments.evaluation.launch import (
    EVALUATION_CONTROLLER_CLUSTER,
    LaunchSpec,
    build_evaluation_steps,
    prepare_evaluation_batch,
)
from experiments.evaluation.models import models


def _save_tokenizer(path: Path) -> str:
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<bos>": 0, "<eos>": 1, "a": 2}, unk_token="<eos>")),
        bos_token="<bos>",
        eos_token="<eos>",
        chat_template="{% for message in messages %}{{ message['content'] }}{% endfor %}",
    ).save_pretrained(path)
    return str(path)


def _convert_secret_and_judge_row(row: RawRow, _context: ConversionContext):
    judge = JudgeSpec(
        references=("red",),
        model="",
        rubric="labels",
        transport_attempts=1,
        parse_attempts=1,
        exact_gate=False,
        prompt_template="Reference: {reference}\nCandidate: {candidate}",
        label_scores={"A": 1, "B": 0},
        label_metrics={"A": {"accuracy": 1}, "B": {"accuracy": 0}},
        label_scan="whole",
        label_case="upper",
        completion_policy=JudgeCompletionPolicy.CONTENT,
        transport_budget=30.0,
    )
    return answer_task(row, prompt=row.data["question"], spec=judge).model_copy(
        update={
            "tags": ("eval",),
            "environment_requirements": EnvironmentRequirements(
                command_semantics=CommandSemantics.SHELL_SIMULATOR,
                package_spec=PackageSpec(),
                environment_variables={"API_KEY": "${API_KEY}"},
            ),
        }
    )


def _episode_item(task) -> EvaluationItem:
    return EvaluationItem(
        task_id=task.id,
        source_row=task.source.row,
        operation=AgentEpisode(
            harness=ShellAgent(),
            limits=EpisodeLimits(
                max_turns=2,
                max_total_tokens=None,
                model_turn_timeout=20,
                total_turn_timeout=20,
                verifier_timeout=10,
                attempt_timeout=60,
            ),
        ),
        episode=EpisodeInputs(),
    )


def _publish_corpus(tmp_path: Path) -> str:
    source = tmp_path / "source"
    source.mkdir()
    (source / "rows.jsonl").write_text(json.dumps({"question": "q-secret-and-judge"}) + "\n")
    recipe = SourceRecipe(
        name="secret_and_judge",
        version="1",
        source=SourceFiles("secret_and_judge", "pinned", ("rows.jsonl",), SourceFormat.JSONL),
        convert=_convert_secret_and_judge_row,
        rubric=None,
        controls=None,
        intended_use=IntendedUse.EVAL,
    )
    protocol = EvaluationProtocol(
        benchmark="secret_and_judge",
        version="1",
        operation="agent_episode",
        sampling=Sampling(temperature=0, top_p=None, top_k=None, max_tokens=8, stop=(), chat_template_kwargs={}),
        trials=TrialPolicy(count=1, seed=None),
        metrics=(Metric(name="accuracy", kind=MetricKind.BINARY, higher_is_better=True),),
        primary_metric="accuracy",
        summary=SummaryKind.MEAN,
    )
    output = tmp_path / "corpus"
    client = LocalClient()
    try:
        with ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "chunks")) as ctx:
            publish_evaluation_corpus(recipe, protocol, _episode_item, ctx, str(source), str(output))
    finally:
        client.shutdown()
    return str(output)


@contextmanager
def _provider_server(model_name: str, context_window: int):
    judge_auth_headers: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload = json.dumps(
                {"object": "list", "data": [{"id": model_name, "object": "model", "max_model_len": context_window}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            if self.path.startswith("/judge/"):
                judge_auth_headers.append(self.headers.get("Authorization"))
                reply = "A"
            else:
                reply = "red"
            payload = json.dumps(
                {
                    "id": "resp",
                    "object": "chat.completion",
                    "created": 0,
                    "model": model_name,
                    "choices": [
                        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": reply}}
                    ],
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

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        yield f"http://127.0.0.1:{port}/v1", f"http://127.0.0.1:{port}/judge/v1", judge_auth_headers
    finally:
        server.shutdown()
        server.server_close()


def _batch_for_openbao_test(model, records: str, judge_url: str):
    selection = EvaluationSelection(
        label="ds-1000-openbao",
        benchmark="ds-1000",
        protocol="terminus-2",
        run=EvaluationOverrides(
            judge=JudgeIdentity(
                deployment="together",
                models={"openai/gpt-oss-120b": "provider-managed:openai/gpt-oss-120b"},
                default_model="openai/gpt-oss-120b",
            ),
            judge_endpoint=judge_url,
            judge_api_key=("secret:TOGETHER_API_KEY",),
            task_machine=TaskMachineSettings(backend=Backend.LOCAL),
            task_secrets={"API_KEY": ("secret:PROVIDER_KEY",)},
        ),
    )
    return prepare_evaluation_batch(
        LaunchSpec(
            model=model,
            evals=(selection,),
            platform=Platform.GPU,
            accelerator=None,
            limit=None,
            submission_cluster=EVALUATION_CONTROLLER_CLUSTER,
            federated_cluster="cw-us-east-02a",
            priority_band=job_pb2.PRIORITY_BAND_BATCH,
            records_prefix=records,
            secret_refs=("secret/tasks/users/me/evals",),
        )
    )


def test_openbao_preflight_rejects_missing_or_empty_secrets_before_serving(tmp_path, monkeypatch):
    model = replace(models()["qwen3.6-35b-a3b"], tokenizer=_save_tokenizer(tmp_path / "tokenizer"))
    batch = _batch_for_openbao_test(model, str(tmp_path / "records"), "http://127.0.0.1:1/judge/v1")

    orchestrator_secrets = tmp_path / "orchestrator_secrets"
    orchestrator_secrets.mkdir()
    monkeypatch.setenv(SECRETS_DIR_ENV, str(orchestrator_secrets))
    for key in (JUDGE_API_KEY, "TOGETHER_API_KEY", "API_KEY", "PROVIDER_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(evaluation_runner, "configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(evaluation_runner, "iris_ctx", lambda: SimpleNamespace(job_id="orchestrator-test"))
    monkeypatch.setattr(
        evaluation_runner,
        "_prepare_all",
        lambda _configs: (_ for _ in ()).throw(AssertionError("serving should not start when secrets fail preflight")),
    )

    with pytest.raises(SecretResolutionError):
        run_evaluation_steps(batch, partial(build_evaluation_steps, batch), str(tmp_path / "missing"))
    (orchestrator_secrets / "TOGETHER_API_KEY").write_text("   \n")
    (orchestrator_secrets / "PROVIDER_KEY").write_text("openbao-provider-key\n")
    with pytest.raises(SecretResolutionError):
        run_evaluation_steps(batch, partial(build_evaluation_steps, batch), str(tmp_path / "empty"))


def test_openbao_curated_worker_resolves_mapped_judge_and_task_secrets_without_plaintext_copy(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    model = replace(models()["qwen3.6-35b-a3b"], tokenizer=_save_tokenizer(tmp_path / "tokenizer"))
    context_window = model.serve.max_model_len
    assert context_window is not None
    records = str(tmp_path / "records")
    corpus = _publish_corpus(tmp_path)

    orchestrator_secrets = tmp_path / "orchestrator_secrets"
    orchestrator_secrets.mkdir()
    (orchestrator_secrets / "TOGETHER_API_KEY").write_text("openbao-together-key\n")
    (orchestrator_secrets / "PROVIDER_KEY").write_text("openbao-provider-key\n")
    monkeypatch.setenv(SECRETS_DIR_ENV, str(orchestrator_secrets))
    for key in (JUDGE_API_KEY, "TOGETHER_API_KEY", "API_KEY", "PROVIDER_KEY"):
        monkeypatch.delenv(key, raising=False)

    openbao_bundle = {
        "TOGETHER_API_KEY": "openbao-together-key\n",
        JUDGE_API_KEY: "unrelated-bundle-judge-key\n",
        "PROVIDER_KEY": "openbao-provider-key\n",
    }
    worker_secrets = tmp_path / "worker_secrets"
    worker_secrets.mkdir()
    created_machines: list[MachineSpec] = []

    class RecordingFactory(ShellSimMachineFactory):
        def matches(self, spec: MachineSpec) -> bool:
            return isinstance(spec.source, PackageSpec)

        async def create(self, spec: MachineSpec):
            created_machines.append(spec)
            return await super().create(replace(spec, cpus=None, gpus=0))

    monkeypatch.setattr(ShellboxConfig, "context", lambda _self, **_kwargs: ShellboxContext((RecordingFactory(),)))
    monkeypatch.setattr(evaluation_runner, "configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(evaluation_runner, "iris_ctx", lambda: SimpleNamespace(job_id="orchestrator-test"))
    monkeypatch.setattr(evaluation_runner, "_prepare_all", lambda configs: configs)
    monkeypatch.setattr(evaluation_runner, "_local_endpoint_session", lambda active: active)
    monkeypatch.setattr(
        evaluation_launch,
        "corpus_steps",
        lambda _selection, _runtime: (SimpleNamespace(lower=lambda: SimpleNamespace(output_path=corpus)),),
    )

    submitted: list[object] = []

    class FakeWorkerClient:
        def submit(self, *, entrypoint, environment, **_kwargs):
            submitted.append(environment)
            for name, value in environment.secrets.items():
                (worker_secrets / name).write_text(value)
            if environment.secret_behavior != SecretBehavior.ISOLATE:
                for name, value in openbao_bundle.items():
                    (worker_secrets / name).write_text(value)
            fn, args, kwargs = entrypoint.resolve()

            class Job:
                job_id = "/test/curated-eval"

                def wait(self, **_wait_kwargs):
                    with monkeypatch.context() as worker_env_ctx:
                        worker_env_ctx.setenv(SECRETS_DIR_ENV, str(worker_secrets))
                        fn(*args, **kwargs)

            return Job()

    monkeypatch.setattr(dataset_evaluator, "iris_ctx", lambda: SimpleNamespace(client=FakeWorkerClient()))

    with _provider_server(model.name, context_window) as (base_url, judge_url, judge_auth_headers):
        batch = _batch_for_openbao_test(model, records, judge_url)
        session = SimpleNamespace(
            model=SimpleNamespace(
                name=model.name,
                endpoint=SimpleNamespace(base_url=base_url, api_key="ephemeral-solver-key", model=model.name),
            ),
            metrics_url=None,
            effective_serving=None,
            check_alive=lambda: None,
            backend_state=lambda: InferenceBackendState.READY,
            preemption_count=lambda: 0,
            jobs=(),
        )
        monkeypatch.setattr(evaluation_runner, "_open_sessions", lambda _stack, _prepared: (session, None))
        run_evaluation_steps(batch, partial(build_evaluation_steps, batch), str(tmp_path / "group-ok"))

    (worker_env,) = submitted
    assert worker_env.secret_behavior != SecretBehavior.ISOLATE
    for forbidden_key in (JUDGE_API_KEY, "TOGETHER_API_KEY", "API_KEY", "PROVIDER_KEY"):
        assert forbidden_key not in worker_env.secrets
        assert forbidden_key not in worker_env.env_vars
    for forbidden_value in ("openbao-together-key", "openbao-provider-key"):
        assert forbidden_value not in worker_env.secrets.values()
        assert forbidden_value not in worker_env.env_vars.values()
    assert judge_auth_headers == ["Bearer openbao-together-key"]
    assert [spec.env.get("API_KEY") for spec in created_machines] == ["openbao-provider-key"]
    record = read_record(record_path(records, batch.evaluations[0].identity.run_id))
    assert record.status == RunStatus.SUCCEEDED
    assert score_curated_record(record).metrics["secret_and_judge"]["accuracy"] == 1.0
