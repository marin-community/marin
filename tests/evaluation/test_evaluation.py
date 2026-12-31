# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior of the endpoint-oriented evaluation loop and durable records."""

import hashlib
import json
import threading
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import click
import pytest
from click.testing import CliRunner
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from evalrecords.records import (
    EVALCHEMY_INFRASTRUCTURE_ERROR,
    BenchmarkMetadataRef,
    BenchmarkMetricRef,
    EvalRef,
    EvaluationSelection,
    MetricKind,
    RunStatus,
    TaskCoverage,
    read_record,
    record_path,
)
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp
from iris.resources.state import JobState, TaskState
from iris.rpc import job_pb2
from marin.evaluation.harbor.driver_config import (
    HarborDatasetKind,
    HarborErrorTaxonomy,
    ValidatedHarborConfig,
)
from marin.evaluation.hardware import AcceleratorChoice, Platform
from marin.evaluation.model_config import GenerationConfig, ModelConfig, ResourceHint, ServeBackend, ServeConfig
from marin.evaluation.runner import (
    EndpointRoute,
    Evaluation,
    EvaluationBatch,
    EvaluationError,
    EvaluationIdentity,
    EvaluationOutcome,
    HostedJudge,
    InferenceBackendFinished,
    LaunchProvenance,
    SubmittedEvaluation,
    run_with_inference_recovery,
)
from marin.evaluation.serving_config import inference_config_for_model
from marin.execution.fingerprint import canonical_json
from marin.execution.step_status import StatusFile
from marin.inference.config import (
    EffectiveServing,
    LevanterEngineConfig,
    ResolvedModelLocator,
    SpeculativeMethod,
    SpeculativeServingConfig,
)
from marin.inference.iris import (
    InferenceStartupPhase,
    PreparedInference,
    RemoteInferenceSession,
    RemoteInferenceStartupError,
    _effective_serving,
)
from marin.inference.types import InferenceBackendState, OpenAIEndpoint, RunningModel
from prometheus_client.parser import text_string_to_metric_families
from rigging.filesystem.cluster_config import marin_temp_bucket
from rigging.filesystem.step_status import STATUS_FAILED, STATUS_SUCCESS
from rigging.filesystem.storage_path import StoragePath
from rigging.provenance import launch_provenance

from experiments.evaluation.cli import cli, resolve_model_config
from experiments.evaluation.evals import (
    EVALS,
    HarborDefinition,
    resolve_evaluations,
)
from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from experiments.evaluation.launch import (
    LaunchSpec,
    build_evaluation_batch,
    launch_group,
    run_evaluation_group,
)
from experiments.evaluation.models import models
from experiments.evaluation.pipeline import (
    EVALUATION_SUBMISSION_FILE,
    EvalStepConfig,
    run_eval_pipeline_step,
)

# Stand-in agent limits the fake driver reports back. They match neither Harbor's defaults nor any
# model in these tests, so an assertion on them can only be satisfied by the preflight result.
_PREFLIGHT_MAX_INPUT_TOKENS = 262144
_PREFLIGHT_MAX_OUTPUT_TOKENS = 65536


def _install_fake_harbor_preflight(
    monkeypatch: pytest.MonkeyPatch,
    *,
    verifier_env_keys: tuple[str, ...] = (),
) -> list[Mapping[str, object]]:
    received: list[Mapping[str, object]] = []

    def preflight(requests, *, judge_model):
        configs = []
        for path, model_agent_kwargs in requests:
            received.append(model_agent_kwargs)
            policy = json.dumps({"source": path.name}, separators=(",", ":"))
            configs.append(
                ValidatedHarborConfig(
                    stable_policy_json=policy,
                    digest=f"sha256:{hashlib.sha256(policy.encode()).hexdigest()}",
                    dataset_kind=HarborDatasetKind.HARBOR_REGISTRY,
                    dataset_selector="aime",
                    dataset_revision="1.0",
                    workspace_dataset_path=None,
                    agent="opencode",
                    environment="daytona",
                    verifier_env_keys=verifier_env_keys,
                    error_taxonomy=HarborErrorTaxonomy(
                        infrastructure=frozenset({"InfrastructureError"}),
                        agent=frozenset({"AgentError"}),
                        passthrough=frozenset({"PassthroughError"}),
                        undecided=frozenset({"VerifierTimeoutError"}),
                    ),
                    max_input_tokens=_PREFLIGHT_MAX_INPUT_TOKENS,
                    max_output_tokens=_PREFLIGHT_MAX_OUTPUT_TOKENS,
                    benchmark=BenchmarkMetadataRef(
                        schema_version=1,
                        task="aime",
                        primary_metric="reward",
                        metric_kind=MetricKind.CONTINUOUS,
                        metrics=(
                            BenchmarkMetricRef(
                                name="reward",
                                source_name="reward",
                                kind=MetricKind.CONTINUOUS,
                                higher_is_better=True,
                            ),
                        ),
                        n_benchmark=1,
                        n_attempted=1,
                    ),
                    trials_per_task=1,
                )
            )
        return tuple(configs)

    monkeypatch.setattr("experiments.evaluation.launch.preflight_harbor_configs", preflight)
    return received


def _write_harbor_config(path: Path) -> Path:
    path.write_text("{}")
    return path


def test_harbor_cache_reuses_launch_tree_and_invalidates_changed_provenance(tmp_path, monkeypatch):
    _install_fake_harbor_preflight(monkeypatch)
    spec = LaunchSpec(
        evals=(HarborDefinition("test", _write_harbor_config(tmp_path / "policy.yaml")),),
        model=models()["qwen3-8b"],
        platform=Platform.GPU,
        accelerator="H100x8",
        limit=1,
        records_prefix="memory://records",
        submission_cluster="marin",
        federated_cluster=None,
        priority_band=job_pb2.PRIORITY_BAND_INHERIT,
        cache_key="same-pipeline",
    )
    provenance = LaunchProvenance(git_sha="abc", launch_host="host")
    before = build_evaluation_batch(spec, provenance, "tester").evaluations[0].identity.run_id
    unchanged = build_evaluation_batch(spec, provenance, "tester").evaluations[0].identity.run_id
    assert unchanged == before
    captured = launch_provenance()
    monkeypatch.setattr(
        "marin.evaluation.harbor.driver_config.launch_provenance", lambda: replace(captured, tree_hash="changed-tree")
    )
    changed = build_evaluation_batch(spec, provenance, "tester").evaluations[0].identity.run_id
    assert changed != before


def _write_model_config(path: Path) -> Path:
    path.write_text(
        """\
name: fresh-rl-checkpoint
location: s3://marin-us-east-02a/marin/exports/rl/fresh-checkpoint/
tokenizer: Qwen/Qwen3-8B
resource_hint:
  gpu:
    H100: 8
serve:
  tensor_parallel_size: 1
  data_parallel_size: 8
  auto_overrides: false
"""
    )
    return path


def _successful_evaluation(
    session: RemoteInferenceSession,
    output_dir: str,
    _env_vars: Mapping[str, str],
    *,
    backend_state: Callable[[], InferenceBackendState],
    judge: RemoteInferenceSession | None = None,
) -> EvaluationOutcome:
    output = StoragePath(output_dir)
    output.mkdirs()
    (output / "endpoint.txt").write_text(session.model.endpoint.base_url)
    return EvaluationOutcome(metrics={"task": {"accuracy": 0.75}}, jobs={"eval": "/eval/success"})


def _failed_evaluation(
    _session: RemoteInferenceSession,
    _output_dir: str,
    _env_vars: Mapping[str, str],
    *,
    backend_state: Callable[[], InferenceBackendState],
    judge: RemoteInferenceSession | None = None,
) -> EvaluationOutcome:
    raise EvaluationError(
        "evaluation failed",
        status=RunStatus.FAILED,
        jobs={"eval": "/eval/failure"},
        log_tails={"eval": ("failure detail",)},
    )


def _evaluation(root: Path, name: str, executor, endpoint_route: EndpointRoute = EndpointRoute.CAPABILITY) -> Evaluation:
    return Evaluation(
        identity=EvaluationIdentity(
            run_id=f"run-{name}",
            created_at="2026-07-24T00:00:00+00:00",
            output_dir=str(root / name),
            eval_ref=EvalRef(name=name, mechanism="test"),
            eval_runtime="test-runtime",
        ),
        executor=executor,
        endpoint_route=endpoint_route,
    )


def _remote_session(endpoint: str = "https://inference.example/v1") -> RemoteInferenceSession:
    return RemoteInferenceSession(
        model=RunningModel(
            endpoint=OpenAIEndpoint(base_url=endpoint, model="model"),
            tokenizer="tokenizer",
        ),
        jobs=(),
        endpoint_name="/serve/test",
        endpoint_health_timeout_seconds=1800.0,
        streaming=True,
        tensor_parallel_size=1,
        backend_name="vllm",
    )


def _patch_inference_runtime(monkeypatch: pytest.MonkeyPatch, remote) -> None:
    """Point the batch runner at a fake inference runtime with ``remote`` as its session factory."""
    monkeypatch.setattr("marin.evaluation.runner.configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(
        "marin.evaluation.runner.iris_ctx",
        lambda: SimpleNamespace(
            job_id="/orchestrator",
            client=SimpleNamespace(
                list_endpoint_instances=lambda _name: [SimpleNamespace(address="http://10.0.0.1:8000")]
            ),
        ),
    )
    # The routing probe would otherwise make an HTTP call per evaluation; these tests assert selection.
    monkeypatch.setattr("marin.inference.routing._fetch_metrics", lambda _timeout: lambda _address: "")
    monkeypatch.setattr("marin.evaluation.runner.prepare_inference", PreparedInference)
    monkeypatch.setattr("marin.evaluation.runner.serve_inference", lambda prepared: remote(prepared.config))
    monkeypatch.setattr(
        "marin.evaluation.runner.inference_config_for_model",
        lambda model, *_args, **_kwargs: SimpleNamespace(
            model=SimpleNamespace(model_id=model.name), iris=SimpleNamespace(max_retries_failure=1)
        ),
    )


def _hosted_judge_batch(tmp_path, evaluations: tuple[Evaluation, ...]) -> EvaluationBatch:
    """One GPU batch with a co-hosted judge session beside the candidate model."""
    accelerator = AcceleratorChoice(platform=Platform.GPU, gpu_type="H100", gpu_count=1, target_cluster="cw-rno2a")
    return EvaluationBatch(
        group_id="group",
        user="tester",
        version=None,
        description=None,
        records_prefix=str(tmp_path / "records"),
        model=ModelConfig(name="candidate", location="org/candidate", resource_hint=ResourceHint(hbm_gb=3)),
        accelerator=accelerator,
        priority_band=job_pb2.PRIORITY_BAND_INHERIT,
        capability_origin="https://iris.example",
        api_model="candidate",
        evaluations=evaluations,
        provenance=LaunchProvenance(git_sha="abc", launch_host="host"),
        submission_cluster="marin",
        max_concurrent=8,
        judge=HostedJudge(
            model=ModelConfig(name="judge", location="org/judge", resource_hint=ResourceHint(hbm_gb=3)),
            accelerator=accelerator,
            api_model="judge",
        ),
    )


def _run_test_batch(batch: EvaluationBatch) -> list[str]:
    run_evaluation_group(batch)
    return [record_path(batch.records_prefix, evaluation.identity.run_id) for evaluation in batch.evaluations]


def _step_status(batch: EvaluationBatch, index: int) -> str | None:
    return StatusFile(
        str(Path(batch.records_prefix) / batch.evaluations[index].identity.run_id), worker_id="test"
    ).status


def _evaluate_with_session(
    batch: EvaluationBatch, session: RemoteInferenceSession, orchestrator_job_id: str
) -> list[str]:
    context = SimpleNamespace(
        job_id=orchestrator_job_id,
        client=SimpleNamespace(list_endpoint_instances=lambda _name: [SimpleNamespace(address="http://10.0.0.1:8000")]),
    )
    with (
        patch("marin.evaluation.runner.configure_coreweave_s3", lambda: None),
        patch("marin.evaluation.runner.iris_ctx", lambda: context),
        patch("marin.evaluation.runner.prepare_inference", PreparedInference),
        patch("marin.evaluation.runner.serve_inference", lambda _prepared: nullcontext(session)),
        patch(
            "marin.evaluation.runner.inference_config_for_model",
            lambda model, *_args, **_kwargs: SimpleNamespace(
                model=SimpleNamespace(model_id=model.name), iris=SimpleNamespace(max_retries_failure=1)
            ),
        ),
    ):
        return _run_test_batch(batch)


def test_evaluation_steps_share_candidate_and_judge(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "stepspec-test-secret-do-not-persist")
    opened_models: list[str] = []
    observed_candidates: list[RemoteInferenceSession] = []
    observed_judges: list[RemoteInferenceSession | None] = []

    class InferenceContext:
        def __init__(self, session: RemoteInferenceSession):
            self.session = session

        def __enter__(self) -> RemoteInferenceSession:
            return self.session

        def __exit__(self, *_args) -> None:
            return None

    def remote(config):
        model = config.model.model_id
        opened_models.append(model)
        return InferenceContext(_remote_session(f"https://{model}.example/v1"))

    def executor(
        session: RemoteInferenceSession,
        _output_dir: str,
        _env_vars: Mapping[str, str],
        *,
        backend_state: Callable[[], InferenceBackendState],
        judge: RemoteInferenceSession | None = None,
    ) -> EvaluationOutcome:
        observed_candidates.append(session)
        observed_judges.append(judge)
        return EvaluationOutcome(metrics={"task": {"accuracy": 1.0}})

    _patch_inference_runtime(monkeypatch, remote)
    batch = _hosted_judge_batch(
        tmp_path,
        (_evaluation(tmp_path, "one", executor), _evaluation(tmp_path, "two", executor)),
    )

    _run_test_batch(batch)

    assert opened_models == ["candidate", "judge"]
    assert all(candidate.model.endpoint.base_url == "https://candidate.example/v1" for candidate in observed_candidates)
    assert observed_candidates[0] is observed_candidates[1]
    assert len(observed_judges) == 2
    assert observed_judges[0] is observed_judges[1]
    assert observed_judges[0] is not None
    assert observed_judges[0].model.endpoint.base_url == "https://judge.example/v1"
    record = read_record(str(tmp_path / "records" / "run-one" / "record.json"))
    assert record.judge is not None
    assert record.judge.model.name == "judge"
    assert record.judge.hardware.accelerator == "H100x1"
    for evaluation in batch.evaluations:
        metadata = json.loads((tmp_path / "records" / evaluation.identity.run_id / ".executor_info").read_text())
        assert "https://candidate.example/v1" not in metadata["fn_name"]
        assert "https://judge.example/v1" not in metadata["fn_name"]
        assert "stepspec-test-secret-do-not-persist" not in metadata["fn_name"]


def test_evaluation_restart_skips_completed_step_without_serving(tmp_path, monkeypatch):
    evaluation = _evaluation(tmp_path, "finished", _successful_evaluation)
    batch = replace(_hosted_judge_batch(tmp_path, (evaluation,)), judge=None)
    monkeypatch.setattr("marin.evaluation.runner.record_rollout_run", lambda _record: None)
    path = _evaluate_with_session(batch, _remote_session(), orchestrator_job_id="/first")[0]
    original = Path(path).read_bytes()

    _patch_inference_runtime(monkeypatch, lambda _config: pytest.fail("completed eval started serving again"))

    assert _run_test_batch(batch) == [path]
    assert Path(path).read_bytes() == original
    assert _step_status(batch, 0) == STATUS_SUCCESS


def test_evaluation_restart_only_runs_unfinished_evals(tmp_path, monkeypatch):
    executed: list[str] = []

    def executor(_session, output_dir, _env_vars, *, backend_state, judge=None):
        executed.append(output_dir)
        return EvaluationOutcome(metrics={"task": {"accuracy": 0.5}})

    finished = _evaluation(tmp_path, "finished", executor)
    pending = _evaluation(tmp_path, "pending", executor)
    batch = replace(_hosted_judge_batch(tmp_path, (finished, pending)), judge=None)
    monkeypatch.setattr("marin.evaluation.runner.record_rollout_run", lambda _record: None)
    _evaluate_with_session(replace(batch, evaluations=(finished,)), _remote_session(), orchestrator_job_id="/first")
    executed.clear()
    _patch_inference_runtime(monkeypatch, lambda _config: nullcontext(_remote_session()))

    paths = _run_test_batch(batch)

    assert executed == [pending.identity.output_dir]
    assert paths == [
        str(tmp_path / "records" / "run-finished" / "record.json"),
        str(tmp_path / "records" / "run-pending" / "record.json"),
    ]
    assert read_record(paths[0]).jobs["orchestrator"] == "/first"
    assert read_record(paths[1]).jobs["orchestrator"] == "/orchestrator"
    assert _step_status(batch, 0) == STATUS_SUCCESS
    assert _step_status(batch, 1) == STATUS_SUCCESS


def test_evaluation_steps_refresh_direct_endpoint_between_evaluations(tmp_path, monkeypatch):
    observed_urls: list[str] = []
    addresses = iter(("http://10.0.0.1:8000", "http://10.0.0.2:8000"))

    def executor(
        session: RemoteInferenceSession,
        _output_dir: str,
        _env_vars: Mapping[str, str],
        *,
        backend_state: Callable[[], InferenceBackendState],
        judge: RemoteInferenceSession | None = None,
    ) -> EvaluationOutcome:
        observed_urls.append(session.model.endpoint.base_url)
        return EvaluationOutcome(metrics={"task": {"accuracy": 1.0}})

    _patch_inference_runtime(
        monkeypatch,
        lambda _config: nullcontext(_remote_session()),
    )
    monkeypatch.setattr(
        "marin.evaluation.runner.iris_ctx",
        lambda: SimpleNamespace(
            job_id="/orchestrator",
            client=SimpleNamespace(list_endpoint_instances=lambda _name: [SimpleNamespace(address=next(addresses))]),
        ),
    )
    monkeypatch.setattr("marin.inference.routing._fetch_metrics", lambda _timeout: lambda _address: "")
    batch = replace(
        _hosted_judge_batch(
            tmp_path,
            (
                _evaluation(tmp_path, "one", executor, EndpointRoute.DIRECT),
                _evaluation(tmp_path, "two", executor, EndpointRoute.DIRECT),
            ),
        ),
        judge=None,
    )

    _run_test_batch(batch)

    assert set(observed_urls) == {"http://10.0.0.1:8000/v1", "http://10.0.0.2:8000/v1"}


def test_evaluation_steps_record_each_hosted_judge_startup_failure(tmp_path, monkeypatch):
    class InferenceContext:
        def __init__(self, model_name: str):
            self.model_name = model_name

        def __enter__(self) -> RemoteInferenceSession:
            if self.model_name == "judge":
                raise RemoteInferenceStartupError("judge did not become ready", jobs=())
            return _remote_session("https://candidate.example/v1")

        def __exit__(self, *_args) -> None:
            return None

    evaluations = (
        _evaluation(tmp_path, "one", _successful_evaluation),
        _evaluation(tmp_path, "two", _successful_evaluation),
    )
    batch = _hosted_judge_batch(tmp_path, evaluations)
    _patch_inference_runtime(monkeypatch, lambda config: InferenceContext(config.model.model_id))

    with pytest.raises(RuntimeError, match=r"1 step\(s\) failed"):
        _run_test_batch(batch)

    for index, evaluation in enumerate(evaluations):
        record = read_record(str(tmp_path / "records" / evaluation.identity.run_id / "record.json"))
        assert record.status is RunStatus.INFRA_FAILED
        assert _step_status(batch, index) == STATUS_FAILED
        assert record.jobs == {"orchestrator": "/orchestrator"}
        assert "judge did not become ready" in (record.error or "")

    _patch_inference_runtime(monkeypatch, lambda _config: nullcontext(_remote_session()))
    monkeypatch.setattr("marin.evaluation.runner.record_rollout_run", lambda _record: None)
    _run_test_batch(batch)

    for index, evaluation in enumerate(evaluations):
        record = read_record(str(tmp_path / "records" / evaluation.identity.run_id / "record.json"))
        assert record.status is RunStatus.SUCCEEDED
        assert _step_status(batch, index) == STATUS_SUCCESS


def test_evaluation_steps_prepare_evaluation_judges_with_the_candidate_and_serve_only_the_candidate(
    tmp_path, monkeypatch
):
    events: list[str] = []
    judge_prepare_started = threading.Event()

    def prepare(config):
        model = config.model.model_id
        if model == "policy-judge":
            judge_prepare_started.set()
        else:
            assert judge_prepare_started.wait(timeout=5)
        events.append(f"prepared {model}")
        return PreparedInference(config)

    def serve(prepared):
        events.append(f"serve {prepared.config.model.model_id}")
        return nullcontext(_remote_session(f"https://{prepared.config.model.model_id}.example/v1"))

    _patch_inference_runtime(monkeypatch, lambda _config: pytest.fail("serve_inference is patched below"))
    monkeypatch.setattr("marin.evaluation.runner.prepare_inference", prepare)
    monkeypatch.setattr("marin.evaluation.runner.serve_inference", serve)
    monkeypatch.setattr("marin.evaluation.runner.record_rollout_run", lambda _record: None)
    hosted = _hosted_judge_batch(tmp_path, (_evaluation(tmp_path, "one", _successful_evaluation),))
    policy_judge = HostedJudge(
        model=ModelConfig(name="policy-judge", location="org/policy-judge", resource_hint=ResourceHint(hbm_gb=3)),
        accelerator=hosted.accelerator,
        api_model="org/policy-judge",
    )
    batch = replace(hosted, judge=None, prepared_judges=(policy_judge,))

    _run_test_batch(batch)

    assert sorted(events[:2]) == ["prepared candidate", "prepared policy-judge"]
    assert events[2:] == ["serve candidate"]


@dataclass(frozen=True)
class _PrepareJob:
    job_id: str

    def logs(self, max_lines: int) -> tuple[str, ...]:
        return ("snapshot download failed",)


def test_judge_prepare_failure_submits_no_serving_job(tmp_path, monkeypatch):
    def prepare(config):
        if config.model.model_id == "judge":
            raise RemoteInferenceStartupError(
                "Model cache preparation failed",
                jobs=(_PrepareJob("/prepare/judge"),),
                phase=InferenceStartupPhase.PREPARATION,
            )
        return PreparedInference(config)

    _patch_inference_runtime(monkeypatch, lambda _config: pytest.fail("no model may be served"))
    monkeypatch.setattr("marin.evaluation.runner.prepare_inference", prepare)
    evaluations = (
        _evaluation(tmp_path, "one", _successful_evaluation),
        _evaluation(tmp_path, "two", _successful_evaluation),
    )
    batch = _hosted_judge_batch(tmp_path, evaluations)

    with pytest.raises(RuntimeError, match=r"step\(s\) failed"):
        _run_test_batch(batch)

    for index, evaluation in enumerate(evaluations):
        record = read_record(str(tmp_path / "records" / evaluation.identity.run_id / "record.json"))
        assert record.status is RunStatus.INFRA_FAILED
        assert _step_status(batch, index) == STATUS_FAILED
        assert record.jobs == {"orchestrator": "/orchestrator", "judge": "/prepare/judge"}
        assert record.log_tails == {"judge": ("snapshot download failed",)}
        assert "Model cache preparation failed" in (record.error or "")


def test_startup_failure_records_every_task_of_a_server_spanning_tasks(tmp_path, monkeypatch):
    def prepare(config):
        raise RemoteInferenceStartupError("model did not become ready", jobs=())

    _patch_inference_runtime(monkeypatch, lambda _config: pytest.fail("no model may be served"))
    monkeypatch.setattr("marin.evaluation.runner.prepare_inference", prepare)
    model = ModelConfig(
        name="candidate",
        location="org/candidate",
        resource_hint=ResourceHint(gpu={"GB200": 4}),
        serve=ServeConfig(tensor_parallel_size=1, data_parallel_size=16, auto_overrides=False),
    )
    hosted = _hosted_judge_batch(tmp_path, (_evaluation(tmp_path, "one", _successful_evaluation),))
    batch = replace(
        hosted, judge=None, model=model, accelerator=MARIN_EVAL_HARDWARE.select(model, Platform.GPU, override=None)
    )

    with pytest.raises(RuntimeError, match=r"step\(s\) failed"):
        _run_test_batch(batch)

    record = read_record(str(tmp_path / "records" / batch.evaluations[0].identity.run_id / "record.json"))
    assert record.status is RunStatus.INFRA_FAILED
    assert record.serving is not None
    assert record.serving.task_count == 4


def test_evaluation_steps_record_failures_without_blocking_other_steps(tmp_path, monkeypatch):
    records = tmp_path / "records"
    endpoint = "https://iris.example/proxy/t/token/inference/v1"
    session = _remote_session(endpoint)
    session = replace(session, effective_serving=EffectiveServing(2, 1, 1, 1, 4096))
    batch = EvaluationBatch(
        group_id="group",
        user="tester",
        version="v1",
        description=None,
        records_prefix=str(records),
        model=ModelConfig(
            name="model",
            location="org/model",
            tokenizer="tokenizer",
            resource_hint=ResourceHint(hbm_gb=3),
        ),
        accelerator=AcceleratorChoice(platform=Platform.TPU, tpu_type="v6e-4", region="us-central1"),
        priority_band=job_pb2.PRIORITY_BAND_INHERIT,
        capability_origin="https://iris.example",
        api_model="model",
        evaluations=(
            _evaluation(tmp_path, "failure", _failed_evaluation),
            _evaluation(tmp_path, "success", _successful_evaluation),
        ),
        provenance=LaunchProvenance(git_sha="abc", launch_host="host"),
        submission_cluster="marin",
        max_concurrent=8,
    )
    catalog_rows = []
    monkeypatch.setattr("marin.evaluation.runner.record_rollout_run", catalog_rows.append)

    with pytest.raises(RuntimeError, match="1 step"):
        _evaluate_with_session(batch, session, orchestrator_job_id="/orchestrator")

    failed = read_record(str(records / "run-failure" / "record.json"))
    succeeded = read_record(str(records / "run-success" / "record.json"))
    assert failed.status is RunStatus.FAILED
    assert _step_status(batch, 0) == STATUS_FAILED
    assert failed.jobs == {"orchestrator": "/orchestrator", "eval": "/eval/failure"}
    assert failed.log_tails == {"eval": ("failure detail",)}
    assert succeeded.status is RunStatus.SUCCEEDED
    assert _step_status(batch, 1) == STATUS_SUCCESS
    assert succeeded.metrics == {"task": {"accuracy": 0.75}}
    assert succeeded.serving is not None
    assert succeeded.serving.effective
    assert succeeded.serving.tensor_parallel_size == 2
    assert succeeded.serving.max_model_len == 4096
    assert failed.serving == succeeded.serving
    assert succeeded.provenance.eval_runtime == "test-runtime"
    assert succeeded.model.config is not None
    expected_config = json.loads(json.dumps(asdict(batch.model)))
    # Omit unset serving options that would otherwise change earlier record digests.
    del expected_config["serve"]["vllm_use_nccl_symm_mem"]
    del expected_config["serve"]["vllm_nightly"]
    del expected_config["serve"]["vllm_release_path"]
    del expected_config["serve"]["pipeline_layer_partition"]
    del expected_config["serve"]["levanter_config"]
    assert succeeded.model.config.model_dump(mode="json") == expected_config
    assert "levanter_config" not in json.loads(canonical_json(batch.model))["serve"]
    assert (tmp_path / "success" / "endpoint.txt").read_text() == endpoint
    assert {(row.run_id, row.status) for row in catalog_rows} == {
        ("run-failure", "failed"),
        ("run-success", "succeeded"),
    }
    assert all(row.storage_format == "finestore" for row in catalog_rows)


@pytest.mark.parametrize(("expert_parallel_size", "data_parallel_size"), [(1, 4), (2, 2)])
def test_evaluation_records_effective_levanter_mesh(tmp_path, monkeypatch, expert_parallel_size, data_parallel_size):
    monkeypatch.setattr("marin.evaluation.runner.record_rollout_run", lambda _record: None)
    batch = _hosted_judge_batch(tmp_path, (_evaluation(tmp_path, "mesh", _successful_evaluation),))
    model = replace(
        batch.model,
        resource_hint=replace(batch.model.resource_hint, memory="128g"),
        serve=ServeConfig(
            backend=ServeBackend.LEVANTER,
            tensor_parallel_size=2,
            levanter_config=LevanterEngineConfig(expert_parallel_size=expert_parallel_size),
            auto_overrides=False,
        ),
    )
    accelerator = replace(batch.accelerator, gpu_count=8)
    batch = replace(batch, model=model, accelerator=accelerator, judge=None)
    inference = inference_config_for_model(model, accelerator, env_vars={}, priority=0)
    session = replace(
        _remote_session(),
        tensor_parallel_size=2,
        backend_name="levanter",
        effective_serving=_effective_serving(inference.model, inference.engine, inference.iris, 2),
    )

    (path,) = _evaluate_with_session(batch, session, orchestrator_job_id="/orchestrator")
    record = read_record(path)
    assert record.model.config is not None
    assert record.model.config.serve.levanter_config == asdict(
        LevanterEngineConfig(expert_parallel_size=expert_parallel_size)
    )
    serving = record.serving
    assert serving is not None and serving.effective
    assert serving.tensor_parallel_size == 2
    assert serving.expert_parallel_size == expert_parallel_size
    assert serving.data_parallel_size == data_parallel_size


@pytest.mark.parametrize("n_scored, expected_status", [(9, RunStatus.SUCCEEDED), (8, RunStatus.INFRA_FAILED)])
def test_evaluation_step_gates_transport_failure_coverage(tmp_path, monkeypatch, n_scored, expected_status):
    def executor(
        _session: RemoteInferenceSession,
        _output_dir: str,
        _env_vars: Mapping[str, str],
        *,
        backend_state: Callable[[], InferenceBackendState],
        judge: RemoteInferenceSession | None = None,
    ) -> EvaluationOutcome:
        return EvaluationOutcome(
            metrics={"math500": {"accuracy,none": 1.0}},
            coverage={
                "math500": TaskCoverage(
                    n_attempted=10,
                    n_scored=n_scored,
                    errors={EVALCHEMY_INFRASTRUCTURE_ERROR: 10 - n_scored},
                )
            },
        )

    batch = replace(_hosted_judge_batch(tmp_path, (_evaluation(tmp_path, "math500", executor),)), judge=None)
    monkeypatch.setattr("marin.evaluation.runner.record_rollout_run", lambda _record: None)

    if expected_status is RunStatus.INFRA_FAILED:
        with pytest.raises(RuntimeError, match="1 step"):
            _evaluate_with_session(batch, _remote_session(), orchestrator_job_id="/orchestrator")
    else:
        _evaluate_with_session(batch, _remote_session(), orchestrator_job_id="/orchestrator")

    record = read_record(str(tmp_path / "records" / "run-math500" / "record.json"))
    assert record.status is expected_status
    assert record.metrics["math500"]["accuracy,none"] == 1.0
    assert record.coverage["math500"].n_scored == n_scored


def test_inference_recovery_stops_when_judge_fails_while_model_is_rebuilding(monkeypatch):
    judge_failed = False

    def job_status(job_id):
        is_judge = str(job_id) == "/test/judge"
        return SimpleNamespace(
            state=JobState.FAILED if is_judge and judge_failed else JobState.RUNNING,
            task_count=1,
            task_state_counts={TaskState.RUNNING: int(is_judge)},
        )

    def advance_recovery(_seconds):
        nonlocal judge_failed
        judge_failed = True

    client = SimpleNamespace(job_status=job_status, list_endpoint_instances=lambda _name: [object()])
    monkeypatch.setattr("marin.inference.iris.iris_ctx", lambda: SimpleNamespace(client=client))
    monkeypatch.setattr("marin.inference.iris.time", SimpleNamespace(sleep=advance_recovery))
    sessions = tuple(
        replace(_remote_session(), jobs=(SimpleNamespace(job_id=f"/test/{name}"),)) for name in ("model", "judge")
    )

    def attempt(_attempt_number):
        pytest.fail("evaluation must not start against an unavailable model")

    with pytest.raises(InferenceBackendFinished):
        run_with_inference_recovery(attempt, sessions)


@pytest.mark.parametrize("max_concurrent", [1, 2])
def test_evaluation_step_persists_run_scoped_speculative_metrics(tmp_path, monkeypatch, max_concurrent):
    def scrape(prompt: int, generated: int, drafts: int, draft_tokens: int, accepted: int):
        return tuple(
            text_string_to_metric_families(
                f"""
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total {prompt}
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total {generated}
# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total {drafts}
# TYPE vllm:spec_decode_num_draft_tokens_total counter
vllm:spec_decode_num_draft_tokens_total {draft_tokens}
# TYPE vllm:spec_decode_num_accepted_tokens_total counter
vllm:spec_decode_num_accepted_tokens_total {accepted}
"""
            )
        )

    scrapes = [scrape(10, 20, 3, 9, 4), scrape(30, 120, 13, 39, 19)]
    monkeypatch.setattr(
        "marin.evaluation.inference_metrics.PrometheusScraper.scrape",
        lambda _self: scrapes.pop(0),
    )
    clock = iter((10.0, 12.0))
    monkeypatch.setattr("marin.evaluation.inference_metrics.time", SimpleNamespace(monotonic=lambda: next(clock)))
    monkeypatch.setattr("marin.evaluation.runner.record_rollout_run", lambda _row: None)
    monkeypatch.setattr(
        "marin.evaluation.runner.iris_ctx",
        lambda: SimpleNamespace(
            client=SimpleNamespace(
                list_endpoint_instances=lambda _name: [SimpleNamespace(address="http://10.0.0.1:8000")]
            )
        ),
    )
    monkeypatch.setattr("marin.inference.routing._fetch_metrics", lambda _timeout: lambda _address: "")
    speculative = SpeculativeServingConfig(
        method=SpeculativeMethod.EAGLE3,
        model=ResolvedModelLocator(uri="s3://models/draft", identity="draft@2026.09.23:abc123"),
        num_speculative_tokens=3,
    )
    batch = EvaluationBatch(
        group_id="group",
        user="tester",
        version="v1",
        description=None,
        records_prefix=str(tmp_path / "records"),
        model=ModelConfig(
            name="model",
            location="s3://models/target",
            identity="target@2026.09.23:def456",
            tokenizer="org/tokenizer",
            tokenizer_revision="tokenizer-revision",
            resource_hint=ResourceHint(gpu={"H100": 1}),
            serve=ServeConfig(speculative=speculative),
        ),
        accelerator=AcceleratorChoice(platform=Platform.GPU, gpu_type="H100", gpu_count=1),
        priority_band=job_pb2.PRIORITY_BAND_INHERIT,
        capability_origin="https://iris.example",
        api_model="model",
        evaluations=(_evaluation(tmp_path, "measured", _successful_evaluation),),
        provenance=LaunchProvenance(git_sha="abc", launch_host="host"),
        submission_cluster="marin",
        max_concurrent=max_concurrent,
    )
    session = replace(_remote_session(), metrics_url="https://inference.example/metrics")

    _evaluate_with_session(batch, session, orchestrator_job_id="/orchestrator")

    record = read_record(str(tmp_path / "records" / "run-measured" / "record.json"))
    assert record.model.config is not None
    assert record.model.config.identity == "target@2026.09.23:def456"
    if max_concurrent > 1:
        assert record.inference_metrics is None
        assert len(scrapes) == 2
        return
    assert record.inference_metrics is not None
    assert record.inference_metrics.prompt_tokens == 20
    assert record.inference_metrics.generation_tokens == 100
    assert record.inference_metrics.wall_time_seconds == 2.0
    assert record.inference_metrics.generation_tokens_per_second == 50.0
    assert record.inference_metrics.speculative_decoding is not None
    assert record.inference_metrics.speculative_decoding.model_dump() == {
        "drafts": 10,
        "draft_tokens": 30,
        "accepted_tokens": 15,
        "mean_acceptance_length": 2.5,
        "draft_acceptance_rate": 0.5,
    }
    assert record.model.config.serve.speculative is not None
    assert record.model.config.serve.speculative.model.identity == "draft@2026.09.23:abc123"


def test_speculative_pipeline_launch_selects_gpu(tmp_path, monkeypatch):
    model = ModelConfig(
        name="target",
        location="s3://models/target",
        tokenizer="org/tokenizer",
        resource_hint=ResourceHint(hbm_gb=40),
    )
    speculative = SpeculativeServingConfig(
        method=SpeculativeMethod.EAGLE3,
        model=ResolvedModelLocator(uri="s3://models/draft", identity="draft@2026.09.23:abc123"),
        num_speculative_tokens=3,
    )
    control_config = EvalStepConfig(
        model=model,
        evals=resolve_evaluations("gsm8k-smoke"),
        limit=1,
        max_concurrent=1,
        artifact_path=str(tmp_path / "control"),
        accelerator=None,
        submission_cluster="marin",
        federated_cluster=None,
        version="2026.09.23",
    )
    drafted_config = replace(
        control_config,
        model=replace(model, serve=replace(model.serve, speculative=speculative)),
        version="2026.09.23.1",
    )

    submitted_batches: list[EvaluationBatch] = []

    def launch(batch: EvaluationBatch, _client: object):
        submitted_batches.append(batch)
        return SimpleNamespace(
            group_id=batch.group_id,
            records_prefix=batch.records_prefix,
            evaluations=tuple(
                SubmittedEvaluation(evaluation.identity.run_id, evaluation.identity.eval_ref.name)
                for evaluation in batch.evaluations
            ),
            job=SimpleNamespace(wait=lambda *, timeout: None),
        )

    monkeypatch.setattr("experiments.evaluation.launch._capability_origin", lambda _cluster: "https://iris.example")
    monkeypatch.setattr("experiments.evaluation.pipeline.launch_group", launch)
    monkeypatch.setattr(
        "experiments.evaluation.pipeline.iris_ctx",
        lambda: SimpleNamespace(client=object()),
    )
    monkeypatch.setattr(
        "experiments.evaluation.pipeline.read_record",
        lambda path: SimpleNamespace(results_path=f"{path.removesuffix('/record.json')}/results"),
    )

    run_eval_pipeline_step(control_config)
    run_eval_pipeline_step(drafted_config)

    assert submitted_batches[0].accelerator.platform is Platform.TPU
    assert submitted_batches[1].accelerator.platform is Platform.GPU


@pytest.mark.parametrize(
    ("version", "retry_limit", "reuse_completed"),
    [("test", 1, True), ("dev", 1, False), ("test", 2, False)],
)
def test_pipeline_retry_preserves_completed_evaluations(tmp_path, monkeypatch, version, retry_limit, reuse_completed):
    completed: list[str] = []
    attempts: list[str] = []
    cancelled: list[str] = []

    def successful(session, output_dir, env_vars, *, backend_state, judge=None):
        completed.append(output_dir)
        return _successful_evaluation(session, output_dir, env_vars, backend_state=backend_state, judge=judge)

    def interrupted(session, output_dir, env_vars, *, backend_state, judge=None):
        attempts.append(output_dir)
        if len(attempts) == 1:
            raise EvaluationError("interrupted evaluation", status=RunStatus.INFRA_FAILED)
        return _successful_evaluation(session, output_dir, env_vars, backend_state=backend_state, judge=judge)

    def launch(batch, _client):
        executions = (successful, interrupted)
        evaluations = tuple(
            replace(evaluation, executor=executor)
            for evaluation, executor in zip(batch.evaluations, executions, strict=True)
        )

        def wait(*, timeout):
            try:
                _run_test_batch(replace(batch, evaluations=evaluations))
            except RuntimeError as error:
                if reuse_completed:
                    raise TimeoutError("evaluation deadline") from error
                raise

        return SimpleNamespace(
            group_id=batch.group_id,
            records_prefix=batch.records_prefix,
            evaluations=tuple(
                SubmittedEvaluation(evaluation.identity.run_id, evaluation.identity.eval_ref.name)
                for evaluation in evaluations
            ),
            job=SimpleNamespace(wait=wait, cancel=lambda: cancelled.append(batch.group_id)),
        )

    monkeypatch.setattr("experiments.evaluation.launch.DEFAULT_RECORDS_PREFIX", str(tmp_path / "records"))
    monkeypatch.setattr("experiments.evaluation.launch._capability_origin", lambda _cluster: "https://iris.example")
    monkeypatch.setattr("experiments.evaluation.pipeline.iris_ctx", lambda: SimpleNamespace(client=object()))
    monkeypatch.setattr("experiments.evaluation.pipeline.launch_group", launch)
    monkeypatch.setattr("marin.evaluation.runner.record_rollout_run", lambda _record: None)
    _patch_inference_runtime(monkeypatch, lambda _config: nullcontext(_remote_session()))
    config = EvalStepConfig(
        model=models()["qwen3-8b"],
        evals=resolve_evaluations("smoke"),
        limit=1,
        max_concurrent=1,
        artifact_path=str(tmp_path / "pipeline"),
        accelerator=None,
        submission_cluster="marin",
        federated_cluster=None,
        version=version,
    )

    failure = (
        pytest.raises(TimeoutError, match="evaluation deadline")
        if reuse_completed
        else pytest.raises(RuntimeError, match="1 step")
    )
    with failure:
        run_eval_pipeline_step(config, timeout=1)
    receipt = Path(config.artifact_path) / EVALUATION_SUBMISSION_FILE
    submitted = json.loads(receipt.read_text()) if reuse_completed else None
    result = run_eval_pipeline_step(replace(config, limit=retry_limit))

    if submitted is not None:
        assert submitted["run_ids"] == list(result.run_ids)
        assert submitted["eval_names"] == result.eval_names
        assert cancelled == [submitted["group_id"]]
    assert len(completed) == (1 if reuse_completed else 2)
    assert (attempts[0] == attempts[1]) == reuse_completed
    assert len(result.run_ids) == 2


def test_launch_group_resolves_declared_secrets_outside_the_pickled_batch(tmp_path, monkeypatch):
    captured: dict = {}
    resolved_value = "resolved-evaluation-secret"
    runtime_values = {"WANDB_PROJECT": "test-project"}
    for name, value in runtime_values.items():
        monkeypatch.setenv(name, value)

    received_secrets = []

    def executor(session, output_dir, env_vars, *, backend_state, judge=None):
        received_secrets.append(env_vars["DAYTONA_API_KEY"])
        assert {name: env_vars[name] for name in runtime_values} == runtime_values
        return _successful_evaluation(session, output_dir, env_vars, backend_state=backend_state, judge=judge)

    class Client:
        def submit(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(job_id="/eval/job")

    monkeypatch.setenv("MARIN_TEST_EVAL_SECRET", resolved_value)
    evaluation = Evaluation(
        identity=EvaluationIdentity(
            run_id="run-secret",
            created_at="2026-07-24T00:00:00+00:00",
            output_dir=str(tmp_path / "secret"),
            eval_ref=EvalRef(name="secret", mechanism="test"),
            eval_runtime="test-runtime",
        ),
        executor=executor,
        secret_env_keys=("DAYTONA_API_KEY",),
        endpoint_route=EndpointRoute.CAPABILITY,
    )
    batch = EvaluationBatch(
        group_id="group",
        user="tester",
        version=None,
        description=None,
        records_prefix=str(tmp_path / "records"),
        model=ModelConfig(
            name="model",
            location="org/model",
            tokenizer="tokenizer",
            resource_hint=ResourceHint(hbm_gb=3),
        ),
        accelerator=AcceleratorChoice(platform=Platform.TPU, tpu_type="v6e-4", region="us-central1"),
        priority_band=job_pb2.PRIORITY_BAND_INHERIT,
        capability_origin="https://iris.example",
        api_model="model",
        evaluations=(evaluation,),
        provenance=LaunchProvenance(git_sha="abc", launch_host="host"),
        submission_cluster="marin",
        max_concurrent=8,
        secret_env={"DAYTONA_API_KEY": ("env:MARIN_TEST_EVAL_SECRET",)},
    )

    launch_group(batch, Client())

    assert captured["environment"].secrets["DAYTONA_API_KEY"] == resolved_value
    assert "DAYTONA_API_KEY" not in captured["environment"].env_vars
    (tmp_path / "DAYTONA_API_KEY").write_text(resolved_value)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))
    assert {name: captured["environment"].env_vars[name] for name in runtime_values} == runtime_values
    assert resolved_value.encode() not in captured["entrypoint"].workdir_files["_callable.pkl"]
    for name, value in captured["environment"].env_vars.items():
        monkeypatch.setenv(name, value)
    _evaluate_with_session(batch, _remote_session(), "/orchestrator")
    assert received_secrets == [resolved_value]
    assert (tmp_path / "secret" / "endpoint.txt").is_file()


@pytest.mark.parametrize(
    ("submission_cluster", "expects_federation"),
    (("cw-us-east-08a", False), ("marin", True)),
)
def test_launch_group_only_federates_to_a_different_cluster(tmp_path, submission_cluster, expects_federation):
    captured: dict = {}

    class Client:
        def submit(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(job_id="/eval/job")

    batch = EvaluationBatch(
        group_id="group",
        user="tester",
        version=None,
        description=None,
        records_prefix=str(tmp_path / "records"),
        model=ModelConfig(name="model", location="org/model", tokenizer="tokenizer"),
        accelerator=AcceleratorChoice(
            platform=Platform.GPU,
            gpu_type="GB200",
            gpu_count=1,
            target_cluster="cw-us-east-08a",
        ),
        priority_band=job_pb2.PRIORITY_BAND_INHERIT,
        capability_origin="https://iris.example",
        api_model="model",
        evaluations=(_evaluation(tmp_path, "eval", _successful_evaluation),),
        provenance=LaunchProvenance(git_sha="abc", launch_host="host"),
        submission_cluster=submission_cluster,
        max_concurrent=8,
    )

    launch_group(batch, Client())

    constraints = captured["constraints"]
    if expects_federation:
        assert constraints[0].key == "cluster"
    else:
        assert constraints is None


def test_launch_group_uses_resolved_federated_cluster_and_priority(monkeypatch):
    captured: dict = {}
    monkeypatch.setenv("MARIN_PREFIX", "s3://marin-rno2a/marin")
    monkeypatch.setenv("MARIN_TEMP_PREFIX", "s3://marin-rno2a")

    class Client:
        def submit(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(job_id="/eval/job")

    monkeypatch.setattr("experiments.evaluation.launch._capability_origin", lambda _cluster: "https://iris.example")
    spec = LaunchSpec(
        evals=resolve_evaluations("mmlu-smoke"),
        model=models()["qwen3-32b"],
        platform=Platform.GPU,
        accelerator=None,
        limit=1,
        records_prefix="memory://records",
        submission_cluster="marin",
        federated_cluster="cw-rno2a",
        priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
    )

    batch = build_evaluation_batch(spec, LaunchProvenance(git_sha="abc", launch_host="host"), "tester")
    launch_group(batch, Client())

    assert captured["constraints"] == [
        Constraint.create(key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value="cw-rno2a")
    ]
    assert captured["priority_band"] == job_pb2.PRIORITY_BAND_INTERACTIVE
    child_env = captured["environment"].env_vars
    assert "MARIN_PREFIX" not in child_env
    with monkeypatch.context() as child:
        child.delenv("MARIN_PREFIX")
        child.delenv("MARIN_TEMP_PREFIX")
        child.setenv("MARIN_TEMP_PREFIX", child_env["MARIN_TEMP_PREFIX"])
        assert marin_temp_bucket(14, prefix="eval") == "s3://marin-rno2a/tmp/ttl=14d/eval"


def test_build_evaluation_batch_places_hosted_judge_with_candidate(tmp_path, monkeypatch):
    _install_fake_harbor_preflight(monkeypatch)
    monkeypatch.setattr("experiments.evaluation.launch._capability_origin", lambda _cluster: "https://iris.example")
    spec = LaunchSpec(
        evals=(HarborDefinition("judged", _write_harbor_config(tmp_path / "policy.yaml")),),
        model=models()["qwen3-8b"],
        platform=Platform.GPU,
        accelerator="H100x1",
        limit=1,
        records_prefix="memory://records",
        submission_cluster="marin",
        federated_cluster="cw-rno2a",
        priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
        judge_model=models()["qwen3.5-122b-a10b-fp8"],
        judge_accelerator="H100x8",
    )

    batch = build_evaluation_batch(spec, LaunchProvenance(git_sha="abc", launch_host="host"), "tester")

    assert batch.accelerator.target_cluster == "cw-rno2a"
    assert batch.judge is not None
    assert batch.judge.accelerator.label == "H100x8"
    assert batch.judge.accelerator.target_cluster == "cw-rno2a"
    assert batch.judge.api_model == "qwen3.5-122b-a10b-fp8"


def test_build_evaluation_batch_uses_submission_cluster_for_capability_origin(monkeypatch):
    monkeypatch.setattr(
        "experiments.evaluation.launch._capability_origin",
        lambda cluster: f"https://{cluster}.example",
    )
    spec = LaunchSpec(
        evals=resolve_evaluations("mmlu-smoke"),
        model=models()["qwen3-8b"],
        platform=Platform.TPU,
        accelerator=None,
        limit=1,
        records_prefix="memory://records",
        submission_cluster="custom-controller",
        federated_cluster=None,
        priority_band=job_pb2.PRIORITY_BAND_INHERIT,
    )

    batch = build_evaluation_batch(spec, LaunchProvenance(git_sha="abc", launch_host="host"), "tester")

    assert batch.capability_origin == "https://custom-controller.example"


def test_build_evaluation_batch_merges_the_shared_daytona_spec(monkeypatch, tmp_path):
    _install_fake_harbor_preflight(monkeypatch)
    monkeypatch.setattr("experiments.evaluation.launch._capability_origin", lambda _cluster: "https://iris.example")
    spec = LaunchSpec(
        evals=tuple(HarborDefinition(name, _write_harbor_config(tmp_path / f"{name}.yaml")) for name in ("aime", "tb2")),
        model=models()["qwen3-8b"],
        platform=Platform.TPU,
        accelerator=None,
        limit=1,
        records_prefix="memory://records",
        submission_cluster="marin",
        federated_cluster=None,
        priority_band=job_pb2.PRIORITY_BAND_INHERIT,
    )

    batch = build_evaluation_batch(
        spec,
        LaunchProvenance(git_sha="abc", launch_host="host"),
        "tester",
    )

    assert batch.secret_env == {"DAYTONA_API_KEY": ("secret:DAYTONA_EVAL_API_KEY",)}
    assert all(evaluation.endpoint_route is EndpointRoute.CAPABILITY for evaluation in batch.evaluations)
    assert all(evaluation.identity.eval_ref.harbor.config_digest for evaluation in batch.evaluations)
    assert all(evaluation.identity.eval_ref.harbor.task_limit == 1 for evaluation in batch.evaluations)


def test_build_evaluation_batch_routes_declared_verifier_host_secrets(monkeypatch, tmp_path):
    _install_fake_harbor_preflight(monkeypatch, verifier_env_keys=("TOGETHER_API_KEY",))
    monkeypatch.setattr("experiments.evaluation.launch._capability_origin", lambda _cluster: "https://iris.example")
    config_path = _write_harbor_config(tmp_path / "simpleqa.yaml")
    spec = LaunchSpec(
        evals=(HarborDefinition("simpleqa", config_path),),
        model=models()["qwen3-8b"],
        platform=Platform.TPU,
        accelerator=None,
        limit=1,
        records_prefix="memory://records",
        submission_cluster="marin",
        federated_cluster=None,
        priority_band=job_pb2.PRIORITY_BAND_INHERIT,
    )

    batch = build_evaluation_batch(spec, LaunchProvenance(git_sha="abc", launch_host="host"), "tester")

    assert batch.secret_env == {
        "DAYTONA_API_KEY": ("secret:DAYTONA_EVAL_API_KEY",),
        "TOGETHER_API_KEY": ("secret:TOGETHER_API_KEY",),
    }
    assert batch.evaluations[0].secret_env_keys == ("DAYTONA_API_KEY", "TOGETHER_API_KEY")


def test_build_evaluation_batch_rejects_conflicting_secret_specs(monkeypatch):
    monkeypatch.setattr("experiments.evaluation.launch._capability_origin", lambda _cluster: "https://iris.example")
    first = EvaluationSelection(benchmark="math500").model_copy(
        update={
            "label": "secret-first",
            "run": EVALS["financebench"].run.model_copy(update={"judge_api_key": ("env:FIRST_EVAL_TOKEN",)}),
        }
    )
    second = first.model_copy(
        update={
            "label": "secret-second",
            "run": first.run.model_copy(update={"judge_api_key": ("env:SECOND_EVAL_TOKEN",)}),
        }
    )
    monkeypatch.setitem(EVALS, "secret-first", first)
    monkeypatch.setitem(EVALS, "secret-second", second)
    spec = LaunchSpec(
        evals=resolve_evaluations("secret-first,secret-second"),
        model=models()["qwen3-8b"],
        platform=Platform.TPU,
        accelerator=None,
        limit=1,
        records_prefix="memory://records",
        submission_cluster="marin",
        federated_cluster=None,
        priority_band=job_pb2.PRIORITY_BAND_INHERIT,
    )

    with pytest.raises(ValueError, match="conflicting secret specifications for EVALUATION_JUDGE_API_KEY"):
        build_evaluation_batch(
            spec,
            LaunchProvenance(git_sha="abc", launch_host="host"),
            "tester",
        )


def test_build_evaluation_batch_gives_harbor_the_served_context_limits(tmp_path, monkeypatch):
    preflight_requests = _install_fake_harbor_preflight(monkeypatch)
    monkeypatch.setattr("experiments.evaluation.launch._capability_origin", lambda _cluster: "https://iris.example")
    config_path = _write_harbor_config(tmp_path / "aime-policy.yaml")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    checkpoint_config = checkpoint / "config.json"
    checkpoint_config.write_text(json.dumps({"max_position_embeddings": 131072}))
    spec = LaunchSpec(
        evals=(HarborDefinition(name="aime-policy", config_path=config_path),),
        model=replace(
            models()["qwen3-8b"],
            location=str(checkpoint),
            resource_hint=ResourceHint(hbm_gb=21, memory="32g"),
            serve=ServeConfig(max_model_len=1048576),
            generation=GenerationConfig(max_gen_toks=8192),
        ),
        platform=Platform.TPU,
        accelerator=None,
        limit=None,
        records_prefix="memory://records",
        submission_cluster="marin",
        federated_cluster=None,
        priority_band=job_pb2.PRIORITY_BAND_INHERIT,
    )

    batch = build_evaluation_batch(spec, LaunchProvenance(git_sha="abc", launch_host="host"), "tester")

    served_limits = {"max_input_tokens": 131072, "max_output_tokens": 8192}
    (evaluation,) = batch.evaluations
    assert [request["model_info"] for request in preflight_requests] == [served_limits]
    assert evaluation.executor.model_agent_kwargs["model_info"] == served_limits
    harbor = evaluation.identity.eval_ref.harbor
    assert (harbor.max_input_tokens, harbor.max_output_tokens) == (
        _PREFLIGHT_MAX_INPUT_TOKENS,
        _PREFLIGHT_MAX_OUTPUT_TOKENS,
    )
    checkpoint_config.unlink()
    inference = inference_config_for_model(batch.model, batch.accelerator, env_vars={}, priority=batch.priority_band)
    assert inference.model.max_model_len == served_limits["max_input_tokens"]


def test_launch_dry_run_prints_the_resolved_harbor_agent_context(tmp_path, monkeypatch):
    _install_fake_harbor_preflight(monkeypatch)
    monkeypatch.setattr("experiments.evaluation.launch._capability_origin", lambda _cluster: "https://iris.example")
    config_path = _write_harbor_config(tmp_path / "aime-policy.yaml")

    result = CliRunner().invoke(
        cli,
        [
            "launch",
            "--model",
            "qwen3-8b",
            "--harbor-config",
            str(config_path),
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert f"max_input_tokens={_PREFLIGHT_MAX_INPUT_TOKENS}" in result.output
    assert f"max_output_tokens={_PREFLIGHT_MAX_OUTPUT_TOKENS}" in result.output


@pytest.mark.parametrize(
    ("overrides", "target_cluster", "priority"),
    [
        ((), "cw-us-east-02a", "inherit"),
        (
            ("--federated_cluster", "cw-rno2a", "--priority", "interactive"),
            "cw-rno2a",
            "interactive",
        ),
    ],
)
def test_launch_dry_run_prints_resolved_federated_cluster_and_priority(
    overrides,
    target_cluster,
    priority,
    monkeypatch,
):
    monkeypatch.setattr("experiments.evaluation.launch._capability_origin", lambda _cluster: "https://iris.example")

    result = CliRunner().invoke(
        cli,
        [
            "launch",
            "--model",
            "qwen3-32b",
            "--evals",
            "ifeval",
            *overrides,
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "controller_cluster=marin" in result.output
    assert f"target_cluster={target_cluster}" in result.output
    assert f"priority={priority}" in result.output


def test_launch_dry_run_accepts_file_backed_model_config(tmp_path, monkeypatch):
    config_path = _write_model_config(tmp_path / "fresh-checkpoint.yaml")
    monkeypatch.setattr("experiments.evaluation.launch._capability_origin", lambda _cluster: "https://iris.example")

    model = resolve_model_config(None, config_path)
    assert model.name == "fresh-rl-checkpoint"
    assert model.location == "s3://marin-us-east-02a/marin/exports/rl/fresh-checkpoint/"
    assert model.resource_hint.gpu == {"H100": 8}
    assert model.serve.data_parallel_size == 8

    result = CliRunner().invoke(
        cli,
        [
            "launch",
            "--model-config",
            str(config_path),
            "--evals",
            "ifeval",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output


def test_launch_dry_run_accepts_hosted_judge(monkeypatch):
    _install_fake_harbor_preflight(monkeypatch)
    monkeypatch.setattr("experiments.evaluation.launch._capability_origin", lambda _cluster: "https://iris.example")

    result = CliRunner().invoke(
        cli,
        [
            "launch",
            "--model",
            "qwen3-0.6b",
            "--judge-model",
            "qwen3.5-122b-a10b-fp8",
            "--judge-accelerator",
            "H100x8",
            "--harbor-config",
            "experiments/evaluation/configs/harbor/simpleqa-hosted-judge.yaml",
            "--platform",
            "gpu",
            "--accelerator",
            "H100x1",
            "--federated_cluster",
            "cw-rno2a",
            "--limit",
            "2",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "judge: qwen3.5-122b-a10b-fp8" in result.output
    assert "accel=H100x8" in result.output
    assert "region_or_cluster=cw-rno2a" in result.output


def test_resolve_model_config_rejects_registry_and_file_selectors_together(tmp_path):
    config_path = _write_model_config(tmp_path / "fresh-checkpoint.yaml")

    with pytest.raises(click.BadParameter):
        resolve_model_config("qwen3-8b", config_path)


def test_resolve_model_config_requires_one_selector():
    with pytest.raises(click.BadParameter):
        resolve_model_config(None, None)


def test_launch_rejects_invalid_harbor_config_before_iris_submission(tmp_path, monkeypatch):
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text("{}")
    iris_opened = False
    error = "Harbor config must declare exactly one agent"

    def reject_preflight(_requests, *, judge_model):
        raise ValueError(error)

    def open_iris_client(**_kwargs):
        nonlocal iris_opened
        iris_opened = True
        raise AssertionError("Iris must not be opened for an invalid evaluator config")

    monkeypatch.setattr("experiments.evaluation.launch.preflight_harbor_configs", reject_preflight)
    monkeypatch.setattr("experiments.evaluation.cli.open_iris_client", open_iris_client)

    result = CliRunner().invoke(
        cli,
        [
            "launch",
            "--model",
            "qwen3-8b",
            "--harbor-config",
            str(config_path),
            "--no-wait",
        ],
    )

    assert result.exit_code == 2
    assert not iris_opened


def test_launch_reuses_compatible_harbor_results_path(tmp_path, monkeypatch):
    _install_fake_harbor_preflight(monkeypatch)
    policy = _write_harbor_config(tmp_path / "aime-policy.yaml")
    output_dir = f"memory://{tmp_path.name}/existing-harbor-results"
    spec = LaunchSpec(
        evals=(HarborDefinition(name="aime-policy", config_path=policy),),
        model=models()["qwen3-8b"],
        platform=Platform.TPU,
        accelerator=None,
        limit=None,
        records_prefix="memory://records",
        submission_cluster="marin",
        federated_cluster=None,
        priority_band=job_pb2.PRIORITY_BAND_INHERIT,
    )
    monkeypatch.setattr("experiments.evaluation.launch._capability_origin", lambda _cluster: "https://iris.example")

    batch = build_evaluation_batch(spec, LaunchProvenance(git_sha="abc", launch_host="test"), "tester")
    (StoragePath(output_dir) / "harbor_resume_identity.json").write_text(
        batch.evaluations[0].executor.resume_identity.model_dump_json()
    )
    existing_trial = StoragePath(output_dir) / "scored-trial.json"
    existing_trial.write_text('{"reward": 0.0}')
    submitted = []

    def launch(batch, _client):
        evaluation = replace(batch.evaluations[0], executor=_successful_evaluation)
        execution = replace(batch, records_prefix=str(tmp_path / "records"), evaluations=(evaluation,))
        _evaluate_with_session(execution, _remote_session(), orchestrator_job_id="/test")
        submitted.append(evaluation.identity)
        return SimpleNamespace(
            group_id=batch.group_id,
            job=SimpleNamespace(job_id="/test/eval"),
            records_prefix=batch.records_prefix,
            model_name=batch.model.name,
            evaluations=(),
        )

    monkeypatch.setattr("experiments.evaluation.cli.open_iris_client", lambda **_kwargs: nullcontext(object()))
    monkeypatch.setattr("experiments.evaluation.cli.launch_group", launch)
    result = CliRunner().invoke(
        cli,
        [
            "launch",
            "--model",
            "qwen3-8b",
            "--harbor-config",
            str(policy),
            "--resume-results-path",
            output_dir,
            "--no-wait",
        ],
    )

    assert result.exit_code == 0, result.output
    assert (StoragePath(output_dir) / "endpoint.txt").read_text() == _remote_session().model.endpoint.base_url
    assert json.loads(existing_trial.read_text()) == {"reward": 0.0}
    record = read_record(str(tmp_path / "records" / submitted[0].run_id / "record.json"))
    assert record.results_path == output_dir


def test_launch_rejects_resume_for_multiple_evaluations(monkeypatch, tmp_path):
    _install_fake_harbor_preflight(monkeypatch)
    monkeypatch.setattr("experiments.evaluation.launch._capability_origin", lambda _cluster: "https://iris.example")

    result = CliRunner().invoke(
        cli,
        [
            "launch",
            "--model",
            "qwen3-8b",
            "--harbor-config",
            str(_write_harbor_config(tmp_path / "aime.yaml")),
            "--harbor-config",
            str(_write_harbor_config(tmp_path / "tb2.yaml")),
            "--resume-results-path",
            "memory://existing-harbor-results",
            "--dry-run",
        ],
    )

    assert result.exit_code == 2
    assert "requires exactly one Harbor evaluation" in result.output


def test_policy_launch_rejects_resume_outside_an_evaldash_run(monkeypatch, tmp_path):
    _install_fake_harbor_preflight(monkeypatch)
    monkeypatch.setattr("experiments.evaluation.launch._capability_origin", lambda _cluster: "https://iris.example")
    finalization = (
        Path(__file__).resolve().parents[2]
        / "experiments/evaluation/campaigns/eval-campaign-09-25-unlabeled/finalization.yaml"
    )

    result = CliRunner().invoke(
        cli,
        [
            "launch",
            "--model",
            "qwen3-8b",
            "--harbor-config",
            str(_write_harbor_config(tmp_path / "tb2.yaml")),
            "--policy-finalization-config",
            str(finalization),
            "--resume-results-path",
            "s3://marin-us-east-02a/marin/evals/recovery/swebench-20261022/results",
            "--dry-run",
        ],
    )

    assert result.exit_code == 2
    assert "is not a run's results directory that EvalDash catalogs" in result.output


def test_build_evaluation_batch_defaults_results_to_eval_root(monkeypatch):
    monkeypatch.setattr("experiments.evaluation.launch._capability_origin", lambda _cluster: "https://iris.example")
    spec = LaunchSpec(
        evals=resolve_evaluations("mmlu-smoke"),
        model=models()["qwen3-8b"],
        platform=Platform.TPU,
        accelerator=None,
        limit=1,
        records_prefix=None,
        submission_cluster="marin",
        federated_cluster=None,
        priority_band=job_pb2.PRIORITY_BAND_INHERIT,
    )

    batch = build_evaluation_batch(spec, LaunchProvenance(git_sha="abc", launch_host="host"), "tester")

    assert batch.records_prefix == "gs://marin-eval-metadata/evals"
    evaluation = batch.evaluations[0]
    assert evaluation.identity.output_dir == f"{batch.records_prefix}/{evaluation.identity.run_id}/results"


def test_final_batch_configuration_binds_step_execution(tmp_path, monkeypatch):
    executed: list[str] = []
    priorities: list[int] = []

    def executor(_session, output_dir, _env_vars, *, backend_state, judge=None):
        executed.append(output_dir)
        return EvaluationOutcome(metrics={"task": {"accuracy": 0.5}})

    def inference_config(model, *_args, priority, **_kwargs):
        priorities.append(priority)
        return SimpleNamespace(model=SimpleNamespace(model_id=model.name), iris=SimpleNamespace(max_retries_failure=1))

    monkeypatch.setattr("experiments.evaluation.launch._capability_origin", lambda _cluster: "https://iris.example")
    monkeypatch.setattr("marin.evaluation.runner.record_rollout_run", lambda _record: None)
    _patch_inference_runtime(monkeypatch, lambda _config: nullcontext(_remote_session()))
    monkeypatch.setattr("marin.evaluation.runner.inference_config_for_model", inference_config)
    spec = LaunchSpec(
        evals=resolve_evaluations("mmlu-smoke"),
        model=models()["qwen3-8b"],
        platform=Platform.TPU,
        accelerator=None,
        limit=1,
        records_prefix=str(tmp_path / "records"),
        submission_cluster="marin",
        federated_cluster=None,
        priority_band=job_pb2.PRIORITY_BAND_INHERIT,
    )
    prepared = build_evaluation_batch(spec, LaunchProvenance(git_sha="abc", launch_host="host"), "tester")
    original = prepared.evaluations[0]
    final_evaluation = Evaluation(
        identity=original.identity,
        executor=executor,
        endpoint_route=original.endpoint_route,
        secret_env_keys=original.secret_env_keys,
    )
    batch = replace(
        prepared,
        evaluations=(final_evaluation,),
        priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
        max_concurrent=1,
    )

    paths = _run_test_batch(batch)

    assert len(paths) == 1
    assert read_record(paths[0]).status is RunStatus.SUCCEEDED
    assert _step_status(batch, 0) == STATUS_SUCCESS
    assert executed == [final_evaluation.identity.output_dir]
    assert priorities == [job_pb2.PRIORITY_BAND_INTERACTIVE]


@pytest.mark.parametrize("code", [Code.NOT_FOUND, Code.PERMISSION_DENIED])
def test_inference_readiness_retries_missing_registration_but_preserves_access_errors(monkeypatch, code):
    session = replace(_remote_session(), jobs=())
    addresses = iter((ConnectError(code, "registry response"), "http://inference:8000"))
    probed = []

    def resolve_endpoint(_name):
        result = next(addresses)
        if isinstance(result, ConnectError):
            raise result
        return result

    def probe(url, *, timeout):
        probed.append(url)
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr(
        "marin.inference.iris.iris_ctx",
        lambda: SimpleNamespace(client=SimpleNamespace(resolve_endpoint=resolve_endpoint)),
    )
    monkeypatch.setattr("marin.inference.iris.requests.get", probe)
    monkeypatch.setattr("marin.inference.iris.time", SimpleNamespace(sleep=lambda _interval: None))
    if code == Code.NOT_FOUND:
        session.wait_until_ready()
        assert probed == ["http://inference:8000/v1/models"]
    else:
        with pytest.raises(ConnectError) as raised:
            session.wait_until_ready()
        assert raised.value.code == Code.PERMISSION_DENIED
        assert not probed
