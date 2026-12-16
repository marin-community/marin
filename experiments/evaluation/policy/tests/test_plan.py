# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Policy planning checks compatibility, builds stable run IDs, and decides launch actions."""

import json
import subprocess
import threading
import time
from dataclasses import replace
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import MappingProxyType, SimpleNamespace

import pytest
from click.testing import CliRunner
from evalrecords.policy_runs import PolicyRunId, Verdict
from evalrecords.records import EvaluationSelection, RunStatus, ServingParams, TaskMachineSettings, read_record
from evalrecords.rollout_results import terminal_attempts
from finestore.reader import ReadView
from fray.local_backend import LocalClient
from iris.client.client import IrisClient
from iris.cluster.client import remote_client
from iris.rpc import controller_pb2
from marin.evaluation import dataset_evaluator, task_worker
from marin.evaluation import runner as evaluation_runner
from marin.evaluation.runner import _record, run_evaluation_steps
from marin.evaluation.task_worker import JUDGE_API_KEY
from marin.execution.step_status import StatusFile
from marin.inference import vllm_backend
from marin.inference.types import InferenceBackendState
from marin.rollouts.evaluation import EvaluationInfrastructureError
from rigging.filesystem.step_status import STATUS_RUNNING
from rigging.secrets import SECRETS_DIR_ENV, SecretResolutionError
from shellbox.machine import Backend
from taskcompendium.convert.answers import exact_answer_task
from taskcompendium.evaluation.corpus import chat_item
from taskcompendium.evaluation.spec import EvaluationProtocol, Metric, MetricKind, Sampling, SummaryKind, TrialPolicy
from taskcompendium.pipeline.evaluation import publish_evaluation_corpus
from taskcompendium.pipeline.inputs import ConversionContext, SourceFiles, SourceFormat
from taskcompendium.pipeline.models import IntendedUse, RawRow, SourceRecipe
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast
from verifyit.modes.grade_judge import JudgeConnection
from zephyr.context import ZephyrContext

from experiments.evaluation import launch as evaluation_launch
from experiments.evaluation.launch import build_evaluation_steps
from experiments.evaluation.policy import cli as policy_cli
from experiments.evaluation.policy.identity import CheckoutState, current_checkout
from experiments.evaluation.policy.plan import (
    BlockedInvalid,
    SkipCompliant,
    SkipRunning,
    SubmitRun,
    discover_runs,
    plan_launch,
    prepare_model,
    select_evaluations,
    server_groups,
)
from experiments.evaluation.policy.schema import ComplianceThresholds
from experiments.evaluation.policy.tests.support import (
    EVALUATIONS,
    HEAD_CHECKOUT,
    OLD_CHECKOUT,
    POLICY,
    QWEN_NAME,
    model_with_window,
    plan_for,
    with_run_overrides,
    write_archive,
    write_policy_record,
)
from experiments.evaluation.policy.verify import check_record, newest_compliant


def _convert_exact_red(row: RawRow, _context: ConversionContext):
    return exact_answer_task(row, prompt=row.data["question"], answers=("red",), ignore_case=False).model_copy(
        update={"tags": ("eval",)}
    )


def _publish_four_item_corpus(tmp_path) -> str:
    source = tmp_path / "source"
    source.mkdir()
    (source / "rows.jsonl").write_text("".join(json.dumps({"question": f"p{i}"}) + "\n" for i in range(4)))
    recipe = SourceRecipe(
        name="colors",
        version="1",
        source=SourceFiles("colors", "pinned", ("rows.jsonl",), SourceFormat.JSONL),
        convert=_convert_exact_red,
        rubric=None,
        controls=None,
        intended_use=IntendedUse.EVAL,
    )
    protocol = EvaluationProtocol(
        benchmark="colors",
        version="1",
        operation="chat_generation",
        sampling=Sampling(temperature=0, top_p=None, top_k=None, max_tokens=8, stop=(), chat_template_kwargs={}),
        trials=TrialPolicy(count=1, seed=None),
        metrics=(Metric(name="accuracy", kind=MetricKind.BINARY, higher_is_better=True),),
        primary_metric="accuracy",
        summary=SummaryKind.MEAN,
    )
    output = tmp_path / "corpus"
    client = LocalClient()
    try:
        with ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "chunks")) as context:
            publish_evaluation_corpus(
                recipe, protocol, partial(chat_item, response_selection="combine"), context, str(source), str(output)
            )
    finally:
        client.shutdown()
    return str(output)


@pytest.mark.parametrize(
    ("chat_cap", "agent_cap", "sealed_eval", "rejected_eval"),
    [
        (0.25, 0.10, "math500", "ds-1000-local"),
        (0.10, 0.25, "ds-1000-local", "math500"),
    ],
    ids=["chat-tolerant-agent-strict", "agent-tolerant-chat-strict"],
)
def test_plan_launch_enforces_chat_and_agent_infra_limits_without_changing_inputs_digest(
    qwen, tmp_path, monkeypatch, chat_cap, agent_cap, sealed_eval, rejected_eval
):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    tokenizer_dir = tmp_path / "tokenizer"
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<bos>": 0, "<eos>": 1, "a": 2}, unk_token="<eos>")),
        bos_token="<bos>",
        eos_token="<eos>",
        chat_template="{% for message in messages %}{{ message['content'] }}{% endfor %}",
    ).save_pretrained(tokenizer_dir)
    model = replace(qwen, tokenizer=str(tokenizer_dir))
    records = str(tmp_path / "records")
    agent_local = with_run_overrides(
        EVALUATIONS["ds-1000-local"], task_machine=TaskMachineSettings(backend=Backend.LOCAL)
    )
    base_policy = replace(
        POLICY,
        evaluations=tuple(agent_local if e.name == "ds-1000-local" else e for e in POLICY.evaluations),
    )
    policy = replace(
        base_policy,
        thresholds=ComplianceThresholds(
            max_chat_infra_failure_fraction=chat_cap,
            max_agent_infra_failure_fraction=agent_cap,
        ),
    )
    strict_planned = plan_for(model, {"math500", "ds-1000-local"}, records_prefix=records, policy=base_policy)
    tolerant_planned = plan_for(model, {"math500", "ds-1000-local"}, records_prefix=records, policy=policy)
    assert strict_planned["math500"].inputs_digest == tolerant_planned["math500"].inputs_digest
    assert strict_planned["ds-1000-local"].inputs_digest == tolerant_planned["ds-1000-local"].inputs_digest

    corpus = _publish_four_item_corpus(tmp_path)
    monkeypatch.setattr(
        evaluation_launch,
        "corpus_steps",
        lambda _selection, _runtime: (SimpleNamespace(lower=lambda: SimpleNamespace(output_path=corpus)),),
    )
    monkeypatch.setattr(task_worker.time, "sleep", lambda _seconds: None)
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(secrets_dir))

    class InlineIrisClient:
        def submit(self, *, entrypoint, environment, **_kwargs):
            for name, value in environment.secrets.items():
                (secrets_dir / name).write_text(value)
            fn, args, kwargs = entrypoint.resolve()

            class Job:
                job_id = "/test/eval"

                def wait(self, **_wait_kwargs):
                    fn(*args, **kwargs)

            return Job()

    monkeypatch.setattr(dataset_evaluator, "iris_ctx", lambda: SimpleNamespace(client=InlineIrisClient()))

    context_window = model.serve.max_model_len

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload = json.dumps(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "served-alias",
                            "object": "model",
                            "created": 100,
                            "owned_by": "vllm",
                            "max_model_len": context_window,
                        }
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = body["messages"][-1]["content"]
            choices = (
                []
                if prompt == "p3"
                else [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "red"}}]
            )
            payload = json.dumps(
                {
                    "id": "resp",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "served-alias",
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

    launch_plan = plan_launch(
        policy,
        model,
        baseline=True,
        checkout=HEAD_CHECKOUT,
        evaluations={"math500", "ds-1000-local"},
        records_prefix=records,
    )
    by_name = {
        evaluation.identity.eval_ref.name: evaluation
        for batch in launch_plan.batches
        for evaluation in batch.evaluations
    }

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        session = SimpleNamespace(
            model=SimpleNamespace(
                endpoint=SimpleNamespace(
                    base_url=f"http://127.0.0.1:{server.server_port}/v1",
                    api_key="local-key",
                    model="served-alias",
                )
            )
        )
        sealed_out = str(tmp_path / f"out-{sealed_eval}")
        by_name[sealed_eval].executor(session, sealed_out, {}, backend_state=lambda: InferenceBackendState.READY)
        assert ReadView(sealed_out).is_sealed()
        assert sorted(row["outcome"] for row in terminal_attempts(ReadView(sealed_out)).values()) == [
            "graded",
            "graded",
            "graded",
            "infra_error",
        ]

        rejected_out = str(tmp_path / f"out-{rejected_eval}")
        with pytest.raises(EvaluationInfrastructureError):
            by_name[rejected_eval].executor(session, rejected_out, {}, backend_state=lambda: InferenceBackendState.READY)
        assert not ReadView(rejected_out).is_sealed()
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_baseline_below_benchmark_window_requires_exclusion(qwen):
    small = model_with_window(qwen, 65_536)
    with pytest.raises(ValueError, match="exclude it"):
        select_evaluations(POLICY, small, baseline=True)
    reasons = {(QWEN_NAME, "mrcr"): "too long", (QWEN_NAME, "nupa"): "too long"}
    selected = select_evaluations(replace(POLICY, exclusions=MappingProxyType(reasons)), small, baseline=True)
    assert selected.excluded == {"mrcr": "too long", "nupa": "too long"}


def test_supplied_model_auto_excludes_incompatible_benchmarks(qwen):
    checkpoint = replace(model_with_window(qwen, 32_768), name="qwen-step-100")
    selected = select_evaluations(POLICY, checkpoint, baseline=False)
    assert set(selected.excluded) == {"mmlu-pro", "mrcr", "mrcr-65k", "nupa"}
    assert "mrcr-32k" in {evaluation.name for evaluation in selected.evaluations}


def test_output_limit_compatibility_mirrors_output_fit(qwen):
    window = qwen.serve.max_model_len
    assert window is not None

    # SHRINK benchmarks clamp per item to the served context window, so max_tokens >= context_window is valid.
    shrink_target = EVALUATIONS["aime24"]
    shrink_capped = with_run_overrides(shrink_target, max_tokens=window)
    shrink_policy = replace(
        POLICY, evaluations=tuple(shrink_capped if e is shrink_target else e for e in POLICY.evaluations)
    )
    selected = select_evaluations(shrink_policy, qwen, baseline=True, names={"aime24"})
    assert [e.name for e in selected.evaluations] == ["aime24"]

    # REQUIRE benchmarks without a per-item output_budget reject caps (or unset caps) that leave no prompt room.
    require_capped = with_run_overrides(EvaluationSelection(benchmark="genomeqa"), max_tokens=window)
    require_policy = replace(POLICY, evaluations=(*POLICY.evaluations, require_capped))
    with pytest.raises(ValueError, match="genomeqa"):
        select_evaluations(require_policy, qwen, baseline=True, names={"genomeqa"})

    require_unset = EvaluationSelection(benchmark="genomeqa")
    unset_policy = replace(POLICY, evaluations=(*POLICY.evaluations, require_unset))
    with pytest.raises(ValueError, match="genomeqa"):
        select_evaluations(unset_policy, qwen, baseline=True, names={"genomeqa"})

    # A supplied model whose generation.max_gen_toks fits inside the window is compatible with REQUIRE.
    model_capped = replace(
        qwen,
        name="qwen-8k-gen",
        generation=replace(qwen.generation, max_gen_toks=8_192),
    )
    accepted = select_evaluations(require_policy, model_capped, baseline=False, names={"genomeqa"})
    assert [e.name for e in accepted.evaluations] == ["genomeqa"]
    assert not accepted.excluded

    # REQUIRE benchmarks with an OutputBudget reject windows below their minimum required output + reserve.
    graphwalks_policy = replace(POLICY, evaluations=(*POLICY.evaluations, EvaluationSelection(benchmark="graphwalks")))
    tiny = replace(model_with_window(qwen, 8_192), name="qwen-8k")
    tiny_selected = select_evaluations(graphwalks_policy, tiny, baseline=False, names={"graphwalks"})
    assert "graphwalks" in tiny_selected.excluded
    larger = replace(model_with_window(qwen, 16_384), name="qwen-16k")
    larger_selected = select_evaluations(graphwalks_policy, larger, baseline=False, names={"graphwalks"})
    assert [e.name for e in larger_selected.evaluations] == ["graphwalks"]


def test_server_groups_split_agent_workloads_and_distinct_judge_keys():
    other_key = with_run_overrides(EVALUATIONS["olympiadbench"], judge_api_key=("env:OTHER",))
    agent_with_key = with_run_overrides(EVALUATIONS["ds-1000-local"], judge_api_key=("env:AGENT",))
    agent_other_key = with_run_overrides(EVALUATIONS["bfclparity-pi"], judge_api_key=("env:OTHER",))
    groups = {
        (group.agent, tuple(evaluation.name for evaluation in group.evaluations))
        for group in server_groups(
            [
                EVALUATIONS["gsm8k-0shot"],
                EVALUATIONS["financebench"],
                other_key,
                EVALUATIONS["swebench-verified"],
                agent_with_key,
                agent_other_key,
            ],
            agent_evaluations={"swebench-verified", "ds-1000-local", "bfclparity-pi"},
        )
    }
    assert groups == {
        (False, ("gsm8k-0shot", "financebench")),
        (False, ("olympiadbench",)),
        (True, ("swebench-verified", "ds-1000-local")),
        (True, ("bfclparity-pi",)),
    }


def test_plan_launch_separates_agent_and_non_agent_servers_with_distinct_concurrency(qwen, tmp_path):
    records = str(tmp_path / "records")
    policy = replace(POLICY, evaluations_per_server=5, agent_evaluations_per_server=3)
    launch_plan = plan_launch(
        policy,
        qwen,
        baseline=True,
        checkout=HEAD_CHECKOUT,
        evaluations={"math500", "gsm8k-0shot", "swebench-verified", "ds-1000-local"},
        records_prefix=records,
    )
    by_evals = {
        frozenset(evaluation.identity.eval_ref.name for evaluation in batch.evaluations): batch.max_concurrent
        for batch in launch_plan.batches
    }
    assert by_evals == {
        frozenset({"math500", "gsm8k-0shot"}): 5,
        frozenset({"swebench-verified", "ds-1000-local"}): 3,
    }


def test_run_id_round_trips_clean_and_dirty_checkouts():
    clean = PolicyRunId.make(
        version=POLICY.version,
        model=QWEN_NAME,
        evaluation="gsm8k-0shot",
        inputs_digest="a" * 32,
        commit=HEAD_CHECKOUT.commit,
        attempt=2,
    )
    assert PolicyRunId.parse(clean.format()) == clean
    assert not clean.dirty

    dirty_checkout = CheckoutState(commit=HEAD_CHECKOUT.commit, dirty_tree="0badf00d")
    dirty = PolicyRunId.make(
        version=POLICY.version,
        model=QWEN_NAME,
        evaluation="gsm8k-0shot",
        inputs_digest="a" * 32,
        commit=dirty_checkout.commit,
        dirty_tree=dirty_checkout.dirty_tree,
        attempt=1,
    )
    assert PolicyRunId.parse(dirty.format()) == dirty
    assert dirty.dirty


def test_current_checkout_reflects_uncommitted_changes(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "a.py").write_text("one\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"],
        check=True,
    )
    clean = current_checkout(tmp_path)
    assert not clean.dirty and len(clean.short_commit) == 12
    (tmp_path / "a.py").write_text("two\n")
    edited = current_checkout(tmp_path)
    (tmp_path / "a.py").write_text("three\n")
    edited_again = current_checkout(tmp_path)
    assert edited.dirty and edited.commit == clean.commit and edited.dirty_tree != edited_again.dirty_tree


def test_inputs_digest_is_version_independent_and_tracks_build_and_checkpoint_changes(qwen, tmp_path, monkeypatch):
    records = str(tmp_path / "records")
    v1 = plan_for(qwen, {"aime24", "swebench-verified"}, records_prefix=records)
    v2 = plan_for(qwen, {"aime24", "swebench-verified"}, records_prefix=records, policy=replace(POLICY, version="v2"))
    smoke = plan_for(qwen, {"aime24"}, records_prefix=records, limit=20)
    assert v1["aime24"].inputs_digest == v2["aime24"].inputs_digest
    assert v1["aime24"].base != v2["aime24"].base
    assert v1["aime24"].inputs_digest != smoke["aime24"].inputs_digest

    # Agent concurrency is non-scoring and leaves inputs_digest unchanged.
    agent = EVALUATIONS["swebench-verified"]
    faster = with_run_overrides(agent, concurrency=32)
    faster_policy = replace(POLICY, evaluations=tuple(faster if e is agent else e for e in POLICY.evaluations))
    assert (
        plan_for(qwen, {"swebench-verified"}, records_prefix=records, policy=faster_policy)[
            "swebench-verified"
        ].inputs_digest
        == v1["swebench-verified"].inputs_digest
    )

    # Bumping the vLLM GPU release invalidates the inputs digest.
    monkeypatch.setattr(vllm_backend, "VLLM_GPU_RELEASE", replace(vllm_backend.VLLM_GPU_RELEASE, release_tag="next"))
    rebuilt = plan_for(qwen, {"aime24"}, records_prefix=records)
    assert rebuilt["aime24"].inputs_digest != v1["aime24"].inputs_digest

    # Rewriting an object-store checkpoint changes its inputs digest.
    weights = tmp_path / "ckpt" / "shards" / "model.safetensors"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"v1")
    ckpt = prepare_model(replace(qwen, name="qwen-step-100", location=f"file://{tmp_path / 'ckpt'}"))
    before = plan_for(ckpt, {"aime24"}, records_prefix=records, baseline=False)["aime24"].inputs_digest
    weights.write_bytes(b"v2-retrained")
    after = plan_for(ckpt, {"aime24"}, records_prefix=records, baseline=False)["aime24"].inputs_digest
    assert before != after


def test_plan_launch_skips_compliant_resumes_failed_and_blocks_invalid_until_rerun(qwen, tmp_path):
    records = str(tmp_path / "records")
    planned = plan_for(qwen, {"aime24", "math500", "boolq"}, records_prefix=records)

    # aime24: compliant run at an older commit -> skipped.
    old_aime = write_policy_record(planned["aime24"], checkout=OLD_CHECKOUT, created_at="2026-11-30T00:00:00+00:00")
    write_archive(old_aime.results_path, EVALUATIONS["aime24"], context_window=qwen.serve.max_model_len)

    # math500: valid a1 at HEAD followed by invalid a2 (wrong window) at HEAD -> a2 supersedes a1 -> BlockedInvalid.
    valid_a1 = write_policy_record(
        planned["math500"], checkout=HEAD_CHECKOUT, attempt=1, created_at="2026-12-01T00:00:00+00:00"
    )
    write_archive(valid_a1.results_path, EVALUATIONS["math500"], context_window=qwen.serve.max_model_len)
    invalid_a2 = write_policy_record(
        planned["math500"], checkout=HEAD_CHECKOUT, attempt=2, created_at="2026-12-01T01:00:00+00:00"
    )
    write_archive(invalid_a2.results_path, EVALUATIONS["math500"], context_window=32_768)

    # boolq: infra-failed attempt 1 at HEAD -> resumed at attempt 1.
    write_policy_record(planned["boolq"], checkout=HEAD_CHECKOUT, attempt=1, status=RunStatus.INFRA_FAILED)

    launch_plan = plan_launch(
        POLICY,
        qwen,
        baseline=True,
        checkout=HEAD_CHECKOUT,
        evaluations={"aime24", "math500", "boolq"},
        records_prefix=records,
    )
    assert isinstance(launch_plan.decisions["aime24"], SkipCompliant)
    assert launch_plan.decisions["aime24"].run.run_id == old_aime.run_id
    assert isinstance(launch_plan.decisions["math500"], BlockedInvalid)
    assert launch_plan.decisions["math500"].run.run_id == invalid_a2.run_id
    assert launch_plan.decisions["boolq"] == SubmitRun(attempt=1)
    assert len(launch_plan.batches) == 1
    assert [e.identity.eval_ref.name for e in launch_plan.batches[0].evaluations] == ["boolq"]

    # Explicit --rerun on invalid math500 a2 schedules attempt 3.
    rerun_plan = plan_launch(
        POLICY,
        qwen,
        baseline=True,
        checkout=HEAD_CHECKOUT,
        evaluations={"math500"},
        rerun={invalid_a2.run_id},
        records_prefix=records,
    )
    assert rerun_plan.decisions["math500"] == SubmitRun(attempt=3, replaces=invalid_a2.run_id)
    assert rerun_plan.reruns == frozenset({invalid_a2.run_id})
    submitted_id = rerun_plan.batches[0].evaluations[0].identity.run_id
    assert PolicyRunId.parse(submitted_id).attempt == 3

    # Refusing to rerun a clean valid run.
    with pytest.raises(ValueError, match="valid"):
        plan_launch(
            POLICY,
            qwen,
            baseline=True,
            checkout=HEAD_CHECKOUT,
            evaluations={"aime24"},
            rerun={old_aime.run_id},
            records_prefix=records,
        )


def test_discover_runs_lists_multiple_bases_in_one_pass_and_ignores_other_limits(qwen, tmp_path):
    records = str(tmp_path / "records")
    full = plan_for(qwen, {"aime24"}, records_prefix=records)["aime24"]
    smoke = plan_for(qwen, {"aime24"}, records_prefix=records, limit=20)["aime24"]
    write_policy_record(full, checkout=OLD_CHECKOUT, attempt=1)
    write_policy_record(full, checkout=HEAD_CHECKOUT, attempt=1)
    write_policy_record(full, checkout=HEAD_CHECKOUT, attempt=2)
    write_policy_record(smoke, checkout=HEAD_CHECKOUT, attempt=1)

    discovered = discover_runs(records, [full.base])
    assert [(run.parsed.commit, run.parsed.attempt) for run in discovered[full.base]] == [
        (HEAD_CHECKOUT.short_commit, 1),
        (HEAD_CHECKOUT.short_commit, 2),
        (OLD_CHECKOUT.short_commit, 1),
    ]
    assert all(run.step_succeeded for run in discovered[full.base])


def test_in_progress_attempt_supersedes_earlier_valid_attempt_at_same_checkout(qwen, tmp_path):
    records = str(tmp_path / "records")
    planned = plan_for(qwen, {"math500"}, records_prefix=records)["math500"]
    valid_a1 = write_policy_record(planned, checkout=HEAD_CHECKOUT, attempt=1)
    write_archive(valid_a1.results_path, EVALUATIONS["math500"], context_window=qwen.serve.max_model_len)
    # Attempt 2 holds a live step lease -> supersedes a1 and is skipped without resubmitting a duplicate server.
    in_progress_id = PolicyRunId.make(
        version=POLICY.version,
        model=qwen.name,
        evaluation="math500",
        inputs_digest=planned.inputs_digest,
        commit=HEAD_CHECKOUT.commit,
        attempt=2,
    ).format()
    run_dir = tmp_path / "records" / in_progress_id
    run_dir.mkdir(parents=True)
    step = StatusFile(str(run_dir), "worker-live")
    assert step.try_acquire_lock()
    step.write_status(STATUS_RUNNING)

    discovered = discover_runs(records, [planned.base])[planned.base]
    assert newest_compliant(discovered, planned, POLICY) is None
    live_plan = plan_launch(
        POLICY,
        qwen,
        baseline=True,
        checkout=HEAD_CHECKOUT,
        evaluations={"math500"},
        records_prefix=records,
    )
    assert isinstance(live_plan.decisions["math500"], SkipRunning)
    assert live_plan.decisions["math500"].run.run_id == in_progress_id
    assert live_plan.batches == ()

    # Once the lease is released with no record, launch resumes attempt 2.
    step.release_lock()
    resumed_plan = plan_launch(
        POLICY,
        qwen,
        baseline=True,
        checkout=HEAD_CHECKOUT,
        evaluations={"math500"},
        records_prefix=records,
    )
    assert resumed_plan.decisions["math500"] == SubmitRun(attempt=2)


def test_plan_launch_batch_produces_record_that_passes_check_record(qwen, tmp_path):
    records = str(tmp_path / "records")
    launch_plan = plan_launch(
        POLICY,
        qwen,
        baseline=True,
        checkout=HEAD_CHECKOUT,
        evaluations={"math500"},
        records_prefix=records,
    )
    (batch,) = launch_plan.batches
    assert batch.max_concurrent == POLICY.evaluations_per_server
    (evaluation,) = batch.evaluations
    record = read_record(
        _record(
            batch,
            evaluation.identity,
            RunStatus.SUCCEEDED,
            None,
            {},
            {},
            {},
            serving=ServingParams(max_model_len=qwen.serve.max_model_len, effective=True),
        )
    )
    write_archive(record.results_path, EVALUATIONS["math500"], context_window=qwen.serve.max_model_len)
    planned = plan_for(qwen, {"math500"}, records_prefix=records)["math500"]
    check = check_record(record, planned, POLICY, step_succeeded=True)
    assert check.verdict is Verdict.VALID, check.problems


def test_run_evaluation_steps_leases_every_step_before_sessions_open_and_bounds_concurrency(qwen, tmp_path, monkeypatch):
    records = str(tmp_path / "records")
    small_policy = replace(POLICY, evaluations_per_server=2)
    eval_names = {"aime24", "math500", "mrcr-32k"}
    initial_plan = plan_launch(
        small_policy,
        qwen,
        baseline=True,
        checkout=HEAD_CHECKOUT,
        evaluations=eval_names,
        records_prefix=records,
    )
    (batch,) = initial_plan.batches
    assert len(batch.evaluations) == 3 > batch.max_concurrent == 2

    opening = threading.Event()
    allow_open = threading.Event()
    active_lock = threading.Lock()
    active = 0
    peak_active = 0
    ran: list[str] = []

    def fake_prepare(configs):
        return configs

    def fake_open(_stack, _prepared):
        opening.set()
        assert allow_open.wait(timeout=10)
        return SimpleNamespace(), None

    def fake_run_step(evaluation, _output_path, **_kwargs):
        nonlocal active, peak_active
        with active_lock:
            active += 1
            peak_active = max(peak_active, active)
        time.sleep(0.05)
        with active_lock:
            ran.append(evaluation.identity.eval_ref.name)
            active -= 1
        return {"record_path": ""}

    monkeypatch.setattr(evaluation_runner, "iris_ctx", lambda: SimpleNamespace(job_id="orchestrator-test"))
    monkeypatch.setattr(evaluation_runner, "_prepare_all", fake_prepare)
    monkeypatch.setattr(evaluation_runner, "_open_sessions", fake_open)
    monkeypatch.setattr(evaluation_runner, "run_evaluation_step", fake_run_step)

    errors: list[BaseException] = []

    def worker():
        try:
            run_evaluation_steps(batch, partial(build_evaluation_steps, batch), str(tmp_path / "group"))
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert opening.wait(timeout=5)
        # Wait until all 3 steps have acquired their leases while sessions are still opening.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            live = plan_launch(
                small_policy,
                qwen,
                baseline=True,
                checkout=HEAD_CHECKOUT,
                evaluations=eval_names,
                records_prefix=records,
            )
            if all(isinstance(decision, SkipRunning) for decision in live.decisions.values()):
                break
            time.sleep(0.02)
        assert {name: type(decision) for name, decision in live.decisions.items()} == {
            name: SkipRunning for name in eval_names
        }
        assert live.batches == ()
    finally:
        allow_open.set()
        thread.join(timeout=10)

    assert not errors
    assert sorted(ran) == sorted(eval_names)
    assert peak_active <= 2


def test_policy_cli_launch_with_secret_refs_isolates_and_submits_without_insecure_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("IRIS_ENABLE_INSECURE_SECRET", raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_ambient_should_not_forward")
    monkeypatch.setenv("TOGETHER_API_KEY", "together_ambient_should_not_forward")
    requests = []

    def submit(request, **_kwargs):
        requests.append(request)
        return controller_pb2.Controller.LaunchJobResponse(job_id=request.name)

    monkeypatch.setattr(
        remote_client,
        "ControllerServiceClientSync",
        lambda **_kwargs: SimpleNamespace(launch_job=submit, close=lambda: None),
    )
    monkeypatch.setattr(policy_cli, "configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(policy_cli, "current_checkout", lambda _root: HEAD_CHECKOUT)
    monkeypatch.setattr(policy_cli, "tagged_commit", lambda _version, _root: None)
    monkeypatch.setattr(
        policy_cli,
        "open_iris_client",
        lambda **_kwargs: IrisClient.remote("http://controller.invalid"),
    )
    records = str(tmp_path / "records")
    real_plan_launch = policy_cli.plan_launch
    monkeypatch.setattr(policy_cli, "plan_launch", partial(real_plan_launch, records_prefix=records))

    result = CliRunner().invoke(
        policy_cli.cli,
        [
            "launch",
            "--policy",
            POLICY.version,
            "--model",
            QWEN_NAME,
            "--evaluations",
            "financebench",
            "--priority",
            "batch",
            "--secret-ref",
            "secret/tasks/users/me/hf",
            "--secret-ref",
            "secret/tasks/users/me/evals",
        ],
    )

    assert result.exit_code == 0, result.output
    (request,) = requests
    assert dict(request.environment.secrets) == {}
    assert list(request.environment.secret_refs) == [
        "secret/tasks/users/me/hf",
        "secret/tasks/users/me/evals",
    ]


def test_run_evaluation_steps_openbao_secrets_preflight_and_resolve_on_worker_without_plaintext_copy(
    qwen, tmp_path, monkeypatch
):
    records = str(tmp_path / "records")
    aliased_financebench = with_run_overrides(
        EVALUATIONS["financebench"],
        task_secrets={"API_KEY": ("secret:PROVIDER_KEY",)},
    )
    policy = replace(
        POLICY,
        evaluations=tuple(aliased_financebench if e.name == "financebench" else e for e in POLICY.evaluations),
    )
    plan = plan_launch(
        policy,
        qwen,
        baseline=True,
        checkout=HEAD_CHECKOUT,
        evaluations={"financebench"},
        records_prefix=records,
        secret_refs=("secret/tasks/users/me/evals",),
    )
    (batch,) = plan.batches
    orchestrator_secrets = tmp_path / "orchestrator_secrets"
    orchestrator_secrets.mkdir()
    monkeypatch.setenv(SECRETS_DIR_ENV, str(orchestrator_secrets))
    monkeypatch.delenv(JUDGE_API_KEY, raising=False)
    monkeypatch.delenv("TOGETHER_API_KEY", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("PROVIDER_KEY", raising=False)

    monkeypatch.setattr(evaluation_runner, "configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(evaluation_runner, "iris_ctx", lambda: SimpleNamespace(job_id="orchestrator-test"))
    monkeypatch.setattr(
        evaluation_runner,
        "_prepare_all",
        lambda _configs: (_ for _ in ()).throw(AssertionError("serving should not start when secrets fail preflight")),
    )

    # Missing or whitespace-only OpenBao keys fail before reserving serving accelerators.
    with pytest.raises(SecretResolutionError):
        run_evaluation_steps(batch, partial(build_evaluation_steps, batch), str(tmp_path / "group-missing"))
    (orchestrator_secrets / "TOGETHER_API_KEY").write_text("   \n")
    (orchestrator_secrets / "PROVIDER_KEY").write_text("openbao-provider-key\n")
    with pytest.raises(SecretResolutionError):
        run_evaluation_steps(batch, partial(build_evaluation_steps, batch), str(tmp_path / "group-empty"))

    # With valid OpenBao files, the real DatasetEvaluator submits the worker without copying
    # OpenBao values into worker secrets or env_vars, and the worker resolves them from its own mount.
    (orchestrator_secrets / "TOGETHER_API_KEY").write_text("openbao-together-key\n")
    worker_secrets = tmp_path / "worker_secrets"
    worker_secrets.mkdir()
    (worker_secrets / "TOGETHER_API_KEY").write_text("openbao-together-key\n")
    (worker_secrets / "PROVIDER_KEY").write_text("openbao-provider-key\n")

    context_window = qwen.serve.max_model_len

    class ModelsHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload = json.dumps(
                {
                    "object": "list",
                    "data": [{"id": qwen.name, "object": "model", "max_model_len": context_window}],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), ModelsHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        session = SimpleNamespace(
            model=SimpleNamespace(
                name=qwen.name,
                endpoint=SimpleNamespace(base_url=base_url, api_key="ephemeral-solver-key", model=qwen.name),
            ),
            metrics_url=None,
            effective_serving=None,
            check_alive=lambda: None,
            backend_state=lambda: InferenceBackendState.READY,
            preemption_count=lambda: 0,
            jobs=(),
        )
        monkeypatch.setattr(evaluation_runner, "_prepare_all", lambda configs: configs)
        monkeypatch.setattr(evaluation_runner, "_open_sessions", lambda _stack, _prepared: (session, None))
        monkeypatch.setattr(evaluation_runner, "_local_endpoint_session", lambda active: active)
        monkeypatch.setattr(
            evaluation_launch,
            "corpus_steps",
            lambda _selection, _runtime: (
                SimpleNamespace(lower=lambda: SimpleNamespace(output_path=str(tmp_path / "c"))),
            ),
        )

        submitted: list[object] = []
        observed_worker: list[tuple[object, object]] = []

        def capture_execute(_datasets, _output, _config, _endpoint, _api_key, judge, *, task_secrets=None, **_kwargs):
            observed_worker.append((judge, task_secrets))

        monkeypatch.setattr(task_worker, "execute_with_retries", capture_execute)

        class FakeWorkerClient:
            def submit(self, *, entrypoint, environment, **_kwargs):
                submitted.append(environment)
                for name, value in environment.secrets.items():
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

        run_evaluation_steps(batch, partial(build_evaluation_steps, batch), str(tmp_path / "group-ok"))
    finally:
        server.shutdown()
        server.server_close()

    (worker_env,) = submitted
    for forbidden_key in (JUDGE_API_KEY, "TOGETHER_API_KEY", "API_KEY", "PROVIDER_KEY"):
        assert forbidden_key not in worker_env.secrets
        assert forbidden_key not in worker_env.env_vars
    for forbidden_value in ("openbao-together-key", "openbao-provider-key"):
        assert forbidden_value not in worker_env.secrets.values()
        assert forbidden_value not in worker_env.env_vars.values()
    ((judge_conn, resolved_task_secrets),) = observed_worker
    assert judge_conn == JudgeConnection("https://api.together.xyz/v1", "openbao-together-key")
    assert resolved_task_secrets == {"API_KEY": "openbao-provider-key"}
