# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for running Marin eval policies locally against external OpenAI-compatible endpoints."""

from __future__ import annotations

import hashlib
import json
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from evalrecords.records import EvaluationSelection
from finestore.rl.status_taxonomy import DataRestriction
from fray.current_client import current_client, set_current_client
from marin.evaluation.model_config import load_model_config
from marin.rollouts.evaluation import PromptTokenizeMode
from rigging.config_discovery import find_project_root
from shellbox.machine import Backend
from taskcompendium.convert.answers import exact_answer_task
from taskcompendium.evaluation.corpus import chat_item
from taskcompendium.evaluation.spec import EvaluationProtocol, Metric, MetricKind, Sampling, SummaryKind, TrialPolicy
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import IntendedUse, RawRow
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from experiments.evaluation.benchmark import EvaluationBenchmark, fixed_benchmarks
from experiments.evaluation.policy.local import (
    JudgeOverride,
    LocalEndpoint,
    build_ad_hoc_model,
    cli,
    execute_local_run,
    plan_local_run,
    preflight_local_run,
    prepare_local_model,
    redacted_endpoint,
    resolve_endpoint,
    score_output_root,
)
from experiments.evaluation.policy.schema import Policy
from experiments.evaluation.policy.versions import POLICIES
from experiments.evaluation.preparation import EvaluationCorpusRecipe, prepare_evaluation
from experiments.post_training.task_curation.pipeline import CurationRecipe, UrlSource
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

_ROOT = find_project_root()
assert _ROOT is not None
ROOT: Path = _ROOT
MOCHI_CONFIG = ROOT / "experiments/evaluation/serve/models/open-athena/Mochi-SFT-step400407.yaml"
POLICY_12_10 = POLICIES["marin-2026-12-10"]
TRIAL_POLICY = POLICIES["marin-2026-11-20-trial"]


def _save_tiny_tokenizer(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    vocab = {"<bos>": 0, "<eos>": 1, "a": 2, "p0": 3, "p1": 4, "p2": 5, "p3": 6, "red": 7, "blue": 8}
    backend = Tokenizer(WordLevel(vocab, unk_token="<eos>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<bos>",
        eos_token="<eos>",
        chat_template="{% for message in messages %}{{ message['content'] }}{% endfor %}",
    )
    tokenizer.save_pretrained(directory)
    return directory


def _convert_exact_red(row: RawRow, _context: ConversionContext):
    return exact_answer_task(row, prompt=row.data["question"], answers=("red",), ignore_case=False).model_copy(
        update={"tags": ("eval",)}
    )


def _start_mock_server(
    models_payload: list[dict[str, Any]],
    *,
    answers_by_prompt: dict[str, str] | None = None,
    static_files: dict[str, bytes] | None = None,
    failing_prompts: frozenset[str] = frozenset(),
):
    received_requests: list[dict[str, Any]] = []
    answers = answers_by_prompt or {}
    files = static_files or {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: object) -> None:
            return

        def _send_bytes(
            self,
            status: int,
            content_type: str,
            raw: bytes,
            *,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            for header, value in (extra_headers or {}).items():
                self.send_header(header, value)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in files:
                self._send_bytes(200, "application/octet-stream", files[self.path])
                return
            if self.path == "/v1/models":
                self._send_bytes(
                    200, "application/json", json.dumps({"object": "list", "data": models_payload}).encode()
                )
                return
            self._send_bytes(404, "application/json", b'{"error":"not found"}')

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            received_requests.append(payload)
            if self.path == "/v1/chat/completions":
                user_text = payload["messages"][-1]["content"]
                if user_text in failing_prompts:
                    self._send_bytes(
                        503,
                        "application/json",
                        b'{"error":{"message":"backend unavailable"}}',
                        extra_headers={"Retry-After-Ms": "1"},
                    )
                    return
                reply = answers.get(user_text, "red")
                body = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 1,
                    "model": payload["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": reply},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
                }
                self._send_bytes(200, "application/json", json.dumps(body).encode())
                return
            self._send_bytes(404, "application/json", b'{"error":"not found"}')

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    return server, f"http://127.0.0.1:{port}", received_requests


def _local_colors_benchmark(url: str, raw_bytes: bytes, *, name: str = "colors") -> EvaluationBenchmark:
    source = RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.EVALCHEMY,
            upstream_dataset=name,
            upstream_name=name,
            build_path=name,
            family="test",
            tags=("eval",),
        ),
        config=EvaluationCorpusRecipe(
            recipe=CurationRecipe(
                name=name,
                source=UrlSource(url, hashlib.sha256(raw_bytes).hexdigest(), f"{name}.jsonl", SourceFormat.JSONL),
                convert=_convert_exact_red,
                version="1",
                intended_use=IntendedUse.EVAL,
            ),
            protocol=EvaluationProtocol(
                benchmark=name,
                version="1",
                operation="chat_generation",
                sampling=Sampling(temperature=0, top_p=None, top_k=None, max_tokens=8, stop=(), chat_template_kwargs={}),
                trials=TrialPolicy(count=1, seed=None),
                metrics=(Metric(name="accuracy", kind=MetricKind.BINARY, higher_is_better=True),),
                primary_metric="accuracy",
                summary=SummaryKind.MEAN,
            ),
            item_builder=partial(chat_item, response_selection="combine"),
            protocol_name="chat",
        ),
        pipeline=prepare_evaluation,
    )
    return fixed_benchmarks([source])[0]


def test_preflight_blocks_missing_mirror_and_credentials_and_switches_agents_to_docker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    mochi = prepare_local_model(load_model_config(MOCHI_CONFIG))
    endpoint = LocalEndpoint(
        base_url="http://127.0.0.1:8000/v1",
        api_model="open-athena/Marin-Mochi",
        api_key="local-endpoint",
        context_window=131072,
    )
    plan = plan_local_run(
        POLICY_12_10,
        mochi,
        endpoint,
        output_dir=tmp_path / "out",
        cache_dir=tmp_path / "cache",
        evaluations=("pdbthink", "simpleqa-verified", "tb2"),
        task_machine_backend=Backend.DOCKER,
    )
    by_name = {item.name: item for item in plan.evaluations}
    assert by_name["tb2"].settings.task_machine is not None
    assert by_name["tb2"].settings.task_machine.backend == Backend.DOCKER.value
    assert by_name["tb2"].settings.task_machine.image_build is None

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError) as exc_info:
        preflight_local_run(plan)
    assert "pdbthink" in str(exc_info.value)
    assert "OPENROUTER_API_KEY" in str(exc_info.value)

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    runnable = plan_local_run(
        POLICY_12_10,
        mochi,
        endpoint,
        output_dir=tmp_path / "out",
        cache_dir=tmp_path / "cache",
        evaluations=("pdbthink", "simpleqa-verified", "tb2"),
        exclude=("pdbthink",),
        task_machine_backend=Backend.DOCKER,
    )
    preflight = preflight_local_run(runnable)
    assert preflight.judges["tb2"] is None
    assert preflight.judges["simpleqa-verified"] is not None
    assert preflight.judges["simpleqa-verified"].base_url == "https://openrouter.ai/api/v1"


def test_judge_override_never_sends_prior_provider_key_to_new_origin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Overriding a Together-judged selection to OpenRouter must not reuse TOGETHER_API_KEY."""
    mochi = prepare_local_model(load_model_config(MOCHI_CONFIG))
    endpoint = LocalEndpoint(
        base_url="http://127.0.0.1:8000/v1",
        api_model="mochi",
        api_key="local-endpoint",
        context_window=131072,
    )
    monkeypatch.setenv("TOGETHER_API_KEY", "together-secret")
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-secret")

    # Switching origin without --judge-api-key-env uses an unauthenticated judge, never TOGETHER_API_KEY.
    unauthenticated = plan_local_run(
        TRIAL_POLICY,
        mochi,
        endpoint,
        output_dir=tmp_path / "out",
        cache_dir=tmp_path / "cache",
        evaluations=("financebench",),
        judge_override=JudgeOverride(endpoint="https://openrouter.ai/api/v1"),
    )
    judges = preflight_local_run(unauthenticated).judges
    assert judges["financebench"] is not None
    assert judges["financebench"].base_url == "https://openrouter.ai/api/v1"
    assert judges["financebench"].api_key != "together-secret"

    # Supplying --judge-api-key-env binds the explicit credential for the new origin.
    explicit = plan_local_run(
        TRIAL_POLICY,
        mochi,
        endpoint,
        output_dir=tmp_path / "out",
        cache_dir=tmp_path / "cache",
        evaluations=("financebench",),
        judge_override=JudgeOverride(
            endpoint="https://openrouter.ai/api/v1",
            api_key_env="OPENROUTER_API_KEY",
            model="custom-judge",
        ),
    )
    explicit_judges = preflight_local_run(explicit).judges
    assert explicit_judges["financebench"] is not None
    assert explicit_judges["financebench"].api_key == "openrouter-secret"
    assert explicit.evaluations[0].settings.judge is not None
    assert explicit.evaluations[0].settings.judge.default_model == "custom-judge"


def test_resolve_endpoint_rejects_mismatched_context_window_and_handles_plain_openai_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    tokenizer_dir = _save_tiny_tokenizer(tmp_path / "tok")
    model = build_ad_hoc_model(tokenizer=str(tokenizer_dir), api_model="served-model")

    vllm_server, vllm_origin, _ = _start_mock_server([{"id": "served-model", "max_model_len": 32768}])
    try:
        resolved = resolve_endpoint(
            base_url=f"{vllm_origin}/v1",
            api_key="local-endpoint",
            model=model,
            api_model=None,
            context_window=None,
            probe=True,
        )
        assert resolved.api_model == "served-model"
        assert resolved.context_window == 32768

        with pytest.raises(ValueError, match="differs from server-reported max_model_len"):
            resolve_endpoint(
                base_url=f"{vllm_origin}/v1",
                api_key="local-endpoint",
                model=model,
                api_model="served-model",
                context_window=131072,
                probe=True,
            )
    finally:
        vllm_server.shutdown()

    plain_server, plain_origin, _ = _start_mock_server([{"id": "custom-model"}])
    try:
        with pytest.raises(ValueError, match="--context-window"):
            resolve_endpoint(
                base_url=f"{plain_origin}/v1",
                api_key="local-endpoint",
                model=model,
                api_model="custom-model",
                context_window=None,
                probe=True,
            )
        explicit = resolve_endpoint(
            base_url=f"{plain_origin}/v1",
            api_key="local-endpoint",
            model=model,
            api_model="custom-model",
            context_window=65536,
            probe=True,
        )
        assert explicit.context_window == 65536
    finally:
        plain_server.shutdown()


def test_credential_bearing_endpoint_url_is_redacted_in_output_and_summary(tmp_path: Path):
    secret_token = "scoped-capability-token-987654"
    endpoint_file = tmp_path / "endpoint.txt"
    endpoint_file.write_text(f"https://user:pass@proxy.example.com:8443/cap/{secret_token}/v1\n", encoding="utf-8")
    assert redacted_endpoint(endpoint_file.read_text()) == "https://proxy.example.com:8443"

    result = CliRunner().invoke(
        cli,
        [
            "run",
            "--policy",
            "marin-2026-12-10",
            "--model-config",
            str(MOCHI_CONFIG),
            "--endpoint-file",
            str(endpoint_file),
            "--api-model",
            "open-athena/Marin-Mochi",
            "--evaluations",
            "gpqa-diamond",
            "--output-dir",
            str(tmp_path / "out"),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "https://proxy.example.com:8443" in result.output
    assert secret_token not in result.output
    assert "user:pass" not in result.output


def test_execute_local_run_materializes_runs_and_scores_without_clobbering_or_leaking_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """End-to-end local run materializes corpora locally, overrides any ambient client, and scores accurately."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    tokenizer_dir = _save_tiny_tokenizer(tmp_path / "tok")
    rows_bytes = "".join(json.dumps({"question": f"p{i}"}) + "\n" for i in range(4)).encode("utf-8")
    server, origin, requests = _start_mock_server(
        [{"id": "tiny-chat", "max_model_len": 4096}],
        answers_by_prompt={"p0": "red", "p1": "red", "p2": "red", "p3": "blue"},
        static_files={"/colors.jsonl": rows_bytes},
    )
    try:
        benchmark = _local_colors_benchmark(f"{origin}/colors.jsonl", rows_bytes, name="colors")
        monkeypatch.setattr("experiments.evaluation.curated.evaluation_benchmarks", lambda: {"colors": benchmark})
        monkeypatch.setattr("experiments.evaluation.policy.schema.evaluation_benchmarks", lambda: {"colors": benchmark})
        local_policy = Policy(
            version="local-test",
            baselines=(),
            evaluations=(
                EvaluationSelection(benchmark="colors", label="colors-a"),
                EvaluationSelection(benchmark="colors", label="colors-b"),
            ),
        )
        model = build_ad_hoc_model(tokenizer=str(tokenizer_dir), api_model="tiny-chat", context_window=4096)
        assert model.revision is None
        endpoint = resolve_endpoint(
            base_url=f"{origin}/v1",
            api_key="local-endpoint",
            model=model,
            api_model="tiny-chat",
            context_window=None,
            probe=True,
        )

        # Install a failing ambient client to verify materialize_corpora binds its own LocalClient and restores it.
        ambient = object()
        with set_current_client(ambient):  # type: ignore[arg-type]
            output_dir = tmp_path / "results"
            plan = plan_local_run(
                local_policy,
                model,
                endpoint,
                output_dir=output_dir,
                cache_dir=tmp_path / "cache",
                evaluations=("colors-a",),
                tokenize_mode=PromptTokenizeMode.LOCAL,
            )
            # Pre-seed an unrelated sibling directory to confirm summary.json never attributes sibling dirs.
            (output_dir / "colors-b").mkdir(parents=True)
            result = execute_local_run(plan, max_attempts=1)
            assert current_client() is ambient
    finally:
        server.shutdown()

    assert len(requests) == 4
    assert result.failures == {}
    assert len(result.rows) == 1
    row = result.rows[0]
    assert row.evaluation == "colors-a"
    assert row.score == pytest.approx(0.75)
    assert row.n_scored == 4
    assert row.n_attempted == 4
    assert row.n_undecided == 0
    assert row.warnings == ()

    # summary.json records only the current invocation's evaluation and redacted endpoint.
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert [entry["evaluation"] for entry in summary["results"]] == ["colors-a"]
    assert summary["endpoint"] == origin
    assert summary["tokenize_mode"] == "local"

    # score_output_root flags the corrupt sibling directory instead of silently hiding it.
    rescored = score_output_root(output_dir, local_policy)
    assert rescored.rows == result.rows
    assert "colors-b" in rescored.failures


def test_execute_local_run_continues_after_infra_error_and_records_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Residual HTTP infrastructure failures on one benchmark do not abort later benchmarks."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    tokenizer_dir = _save_tiny_tokenizer(tmp_path / "tok")
    failing_rows = "".join(json.dumps({"question": f"p{i}"}) + "\n" for i in range(2)).encode("utf-8")
    passing_rows = "".join(json.dumps({"question": f"p{i}"}) + "\n" for i in (2, 3)).encode("utf-8")
    server, origin, requests = _start_mock_server(
        [{"id": "tiny-chat", "max_model_len": 4096}],
        answers_by_prompt={"p2": "red", "p3": "red"},
        static_files={"/failing.jsonl": failing_rows, "/passing.jsonl": passing_rows},
        failing_prompts=frozenset({"p0", "p1"}),
    )
    try:
        failing_benchmark = _local_colors_benchmark(f"{origin}/failing.jsonl", failing_rows, name="failing-colors")
        passing_benchmark = _local_colors_benchmark(f"{origin}/passing.jsonl", passing_rows, name="passing-colors")
        benchmarks = {"failing-colors": failing_benchmark, "passing-colors": passing_benchmark}
        monkeypatch.setattr("experiments.evaluation.curated.evaluation_benchmarks", lambda: benchmarks)
        monkeypatch.setattr("experiments.evaluation.policy.schema.evaluation_benchmarks", lambda: benchmarks)
        local_policy = Policy(
            version="local-test",
            baselines=(),
            evaluations=(
                EvaluationSelection(benchmark="failing-colors", label="first-fails"),
                EvaluationSelection(benchmark="passing-colors", label="second-succeeds"),
            ),
        )
        model = build_ad_hoc_model(tokenizer=str(tokenizer_dir), api_model="tiny-chat", context_window=4096)
        endpoint = LocalEndpoint(
            base_url=f"{origin}/v1",
            api_model="tiny-chat",
            api_key="local-endpoint",
            context_window=4096,
        )
        output_dir = tmp_path / "results"
        plan = plan_local_run(
            local_policy,
            model,
            endpoint,
            output_dir=output_dir,
            cache_dir=tmp_path / "cache",
        )
        result = execute_local_run(plan, max_attempts=1)
    finally:
        server.shutdown()

    # Every prompt hit the HTTP endpoint; failing prompts persisted infra errors and triggered continuation.
    sent_prompts = {req["messages"][-1]["content"] for req in requests}
    assert {"p0", "p1", "p2", "p3"}.issubset(sent_prompts)
    assert "first-fails" in result.failures
    assert "second-succeeds" not in result.failures
    rows_by_eval = {row.evaluation: row for row in result.rows}
    assert set(rows_by_eval) == {"first-fails", "second-succeeds"}
    failed_row = rows_by_eval["first-fails"]
    assert failed_row.score is None
    assert failed_row.n_scored == 0
    assert failed_row.infra_errors == 2
    assert failed_row.warnings
    passed_row = rows_by_eval["second-succeeds"]
    assert passed_row.score == pytest.approx(1.0)
    assert passed_row.n_scored == 2
    assert passed_row.infra_errors == 0
    assert passed_row.warnings == ()
    # Standalone rescoring recovers the same partial and completed archives from disk.
    rescored = score_output_root(output_dir, local_policy)
    assert rescored.failures == {}
    assert rescored.rows == result.rows
