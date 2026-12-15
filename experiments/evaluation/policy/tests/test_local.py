# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for running Marin eval policies locally against external OpenAI-compatible endpoints."""

from __future__ import annotations

import asyncio
import json
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from fray.local_backend import LocalClient
from marin.evaluation.model_config import load_model_config
from marin.evaluation.task_worker import LocalPromptTokenizer, PromptTokenizeMode
from rigging.config_discovery import find_project_root
from rolloutengine.agents.pi.agent import PiThinkingFormat
from shellbox.machine import Backend
from taskcompendium.convert.answers import exact_answer_task
from taskcompendium.evaluation.corpus import chat_item
from taskcompendium.evaluation.spec import EvaluationProtocol, Metric, MetricKind, Sampling, SummaryKind, TrialPolicy
from taskcompendium.pipeline.evaluation import publish_evaluation_corpus
from taskcompendium.pipeline.inputs import ConversionContext, SourceFiles, SourceFormat
from taskcompendium.pipeline.models import IntendedUse, RawRow, SourceRecipe
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast
from zephyr.context import ZephyrContext

from experiments.evaluation.policy.local import (
    JudgeOverride,
    LocalEndpoint,
    build_ad_hoc_model,
    cli,
    execute_local_run,
    format_scores_table,
    plan_local_run,
    preflight_local_run,
    prepare_local_model,
    resolve_endpoint,
    score_output_root,
)
from experiments.evaluation.policy.tests.support import POLICY as TEST_POLICY
from experiments.evaluation.policy.versions import POLICIES

_ROOT = find_project_root()
assert _ROOT is not None
ROOT: Path = _ROOT
MOCHI_CONFIG = ROOT / "experiments/evaluation/serve/models/open-athena/Mochi-SFT-step400407.yaml"
POLICY_12_10 = POLICIES["marin-2026-12-10"]


def _save_tiny_tokenizer(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    vocab = {"<bos>": 0, "<eos>": 1, "a": 2, "p0": 3, "p1": 4, "p2": 5, "p3": 6, "red": 7, "blue": 8, "hi": 9}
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


def _publish_four_item_corpus(tmp_path: Path) -> str:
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


def _start_mock_openai_server(models_payload: list[dict[str, Any]], answers_by_prompt: dict[str, str] | None = None):
    received_requests: list[dict[str, Any]] = []
    answers = answers_by_prompt or {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: object) -> None:
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": models_payload})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            received_requests.append(payload)
            if self.path == "/v1/chat/completions":
                user_text = payload["messages"][-1]["content"]
                reply = answers.get(user_text, "red")
                self._send_json(
                    200,
                    {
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
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1", received_requests


def test_local_plan_for_mochi_on_marin_2026_12_10(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Mochi's s3-backed catalog YAML plans cleanly offline on marin-2026-12-10 with Docker sandboxes."""
    mochi = prepare_local_model(load_model_config(MOCHI_CONFIG))
    endpoint = LocalEndpoint(
        base_url="http://127.0.0.1:8000/v1",
        api_model="open-athena/Marin-Mochi",
        api_key="local-endpoint",
        context_window=131072,
    )
    full_plan = plan_local_run(
        POLICY_12_10,
        mochi,
        endpoint,
        output_dir=tmp_path / "out",
        cache_dir=tmp_path / "cache",
        task_machine_backend=Backend.DOCKER,
    )
    assert len(full_plan.evaluations) == 23
    by_name = {item.name: item for item in full_plan.evaluations}

    assert by_name["pdbthink"].mirror_sources == (
        "mirror://evaluation/datasets/Open-Athena/pdbthink/1bf06a464b2eab2f1e16c4dd16714314f225e196/evaluation.json.gz",
    )
    assert by_name["genomeqa"].run_config.max_tokens == 65536
    assert by_name["gpqa-diamond"].run_config.max_tokens == 131071
    assert by_name["tb2"].run_config.terminus_interleaved_thinking is True
    assert by_name["swebench-science"].run_config.pi_thinking_format is PiThinkingFormat.CHAT_TEMPLATE

    for agent_name in ("tb2", "ds-1000", "ot-tblite", "swebench-multilingual", "swebench-pro-hard", "swebench-science"):
        task_machine = by_name[agent_name].settings.task_machine
        assert task_machine is not None
        assert task_machine.backend == Backend.DOCKER.value
        assert task_machine.image_build is None

    # Without pdbthink staged and without OPENROUTER_API_KEY, preflight fails fast naming both.
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError) as exc_info:
        preflight_local_run(full_plan)
    assert "pdbthink" in str(exc_info.value)
    assert "OPENROUTER_API_KEY" in str(exc_info.value)

    # Excluding pdbthink and supplying OPENROUTER_API_KEY passes preflight for the remaining 22 benchmarks.
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    external_plan = plan_local_run(
        POLICY_12_10,
        mochi,
        endpoint,
        output_dir=tmp_path / "out",
        cache_dir=tmp_path / "cache",
        exclude=("pdbthink",),
        task_machine_backend=Backend.DOCKER,
    )
    assert len(external_plan.evaluations) == 22
    assert "pdbthink" in external_plan.excluded
    judges = preflight_local_run(external_plan)
    assert judges["gpqa-diamond"] is None
    assert judges["simpleqa-verified"] is not None
    assert judges["simpleqa-verified"].base_url == "https://openrouter.ai/api/v1"


def test_custom_judge_override_strips_openrouter_provider_and_allows_local_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    mochi = prepare_local_model(load_model_config(MOCHI_CONFIG))
    endpoint = LocalEndpoint(
        base_url="http://127.0.0.1:8000/v1",
        api_model="mochi",
        api_key="local-endpoint",
        context_window=131072,
    )
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    plan = plan_local_run(
        POLICY_12_10,
        mochi,
        endpoint,
        output_dir=tmp_path / "out",
        cache_dir=tmp_path / "cache",
        evaluations=("simpleqa-verified", "gpqa-diamond"),
        judge_override=JudgeOverride(endpoint="http://127.0.0.1:9001/v1", model="custom-judge"),
    )
    by_name = {item.name: item for item in plan.evaluations}
    assert by_name["gpqa-diamond"].settings.judge is None
    assert by_name["simpleqa-verified"].settings.judge is not None
    assert by_name["simpleqa-verified"].settings.judge.default_model == "custom-judge"
    assert by_name["simpleqa-verified"].settings.judge.extra_body == {}

    judges = preflight_local_run(plan)
    assert judges["simpleqa-verified"] is not None
    assert judges["simpleqa-verified"].base_url == "http://127.0.0.1:9001/v1"
    assert judges["gpqa-diamond"] is None


def test_resolve_endpoint_probes_vllm_and_handles_plain_openai_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    tokenizer_dir = _save_tiny_tokenizer(tmp_path / "tok")
    model = prepare_local_model(build_ad_hoc_model(tokenizer=str(tokenizer_dir), api_model="ignored"))

    vllm_server, vllm_url, _ = _start_mock_openai_server([{"id": "served-mochi", "max_model_len": 131072}])
    try:
        resolved = resolve_endpoint(
            base_url=vllm_url,
            api_key="local-endpoint",
            model=model,
            api_model=None,
            context_window=None,
            probe=True,
        )
        assert resolved.api_model == "served-mochi"
        assert resolved.context_window == 131072
    finally:
        vllm_server.shutdown()

    plain_server, plain_url, _ = _start_mock_openai_server([{"id": "custom-model"}])
    try:
        with pytest.raises(ValueError, match="--context-window"):
            resolve_endpoint(
                base_url=plain_url,
                api_key="local-endpoint",
                model=model,
                api_model="custom-model",
                context_window=None,
                probe=True,
            )
        explicit = resolve_endpoint(
            base_url=plain_url,
            api_key="local-endpoint",
            model=model,
            api_model="custom-model",
            context_window=65536,
            probe=True,
        )
        assert explicit.api_model == "custom-model"
        assert explicit.context_window == 65536
    finally:
        plain_server.shutdown()


def test_local_prompt_tokenizer_counts_chat_messages_and_prompt(tmp_path: Path):
    tokenizer = PreTrainedTokenizerFast.from_pretrained(_save_tiny_tokenizer(tmp_path / "tok"))
    prompt_tokenizer = LocalPromptTokenizer(tokenizer, max_model_len=8192)

    chat_result = asyncio.run(
        prompt_tokenizer({"messages": [{"role": "user", "content": "p0 p1"}], "add_generation_prompt": True})
    )
    assert chat_result["max_model_len"] == 8192
    assert chat_result["count"] == len(chat_result["tokens"])
    assert chat_result["count"] >= 2

    text_result = asyncio.run(prompt_tokenizer({"prompt": "p0 p1 p2"}))
    assert text_result["count"] == len(text_result["tokens"])
    assert text_result["count"] >= 3


def test_execute_local_run_end_to_end_and_scores_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """End-to-end local run against a mock OpenAI server writes FineStore results and computes exact metrics."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    tokenizer_dir = _save_tiny_tokenizer(tmp_path / "tok")
    corpus_dir = _publish_four_item_corpus(tmp_path)
    model = prepare_local_model(
        build_ad_hoc_model(tokenizer=str(tokenizer_dir), api_model="tiny-chat", context_window=4096)
    )
    server, url, requests = _start_mock_openai_server(
        [{"id": "tiny-chat", "max_model_len": 4096}],
        answers_by_prompt={"p0": "red", "p1": "red", "p2": "red", "p3": "blue"},
    )
    try:
        endpoint = resolve_endpoint(
            base_url=url,
            api_key="local-endpoint",
            model=model,
            api_model="tiny-chat",
            context_window=None,
            probe=True,
        )
        output_dir = tmp_path / "results"
        plan = plan_local_run(
            TEST_POLICY,
            model,
            endpoint,
            output_dir=output_dir,
            cache_dir=tmp_path / "cache",
            evaluations=("math500",),
            tokenize_mode=PromptTokenizeMode.LOCAL,
        )
        rows = execute_local_run(plan, max_attempts=1, datasets_by_eval={"math500": (corpus_dir,)})
    finally:
        server.shutdown()

    assert len(requests) == 4
    assert len(rows) == 1
    row = rows[0]
    assert row.evaluation == "math500"
    assert row.benchmark == "colors"
    assert row.primary_metric == "accuracy"
    assert row.score == pytest.approx(0.75)
    assert row.n_scored == 4
    assert row.n_attempted == 4
    assert row.infra_errors == 0
    assert row.warnings == ()

    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["policy"] == TEST_POLICY.version
    assert summary["api_model"] == "tiny-chat"
    assert summary["results"][0]["score"] == pytest.approx(0.75)

    rescored = score_output_root(output_dir, TEST_POLICY)
    assert rescored == rows
    assert "0.7500" in format_scores_table(rescored)


def test_cli_dry_run_for_mochi_does_not_require_live_endpoint(tmp_path: Path):
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "run",
            "--policy",
            "marin-2026-12-10",
            "--model-config",
            str(MOCHI_CONFIG),
            "--endpoint",
            "http://127.0.0.1:1/v1",
            "--api-model",
            "open-athena/Marin-Mochi",
            "--exclude",
            "pdbthink",
            "--limit",
            "20",
            "--output-dir",
            str(tmp_path / "out"),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "policy marin-2026-12-10" in result.output
    assert "excluded pdbthink: excluded via --exclude" in result.output
    assert "sandbox=docker" in result.output
    assert "gpqa-diamond" in result.output
