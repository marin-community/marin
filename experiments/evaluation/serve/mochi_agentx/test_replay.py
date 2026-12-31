# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from experiments.evaluation.serve.mochi_agentx.replay import Cohort, Session, Turn, replay
from experiments.evaluation.serve.mochi_agentx.run import _stage_draft, main
from vendor.skyrl.marinskyrl.model_manifest import (
    MODEL_MANIFEST_FILENAME,
    ModelManifestFile,
    build_model_manifest,
    sha256_file,
)


def test_fixed_replay_keeps_order_across_retries_and_rejects_short_generation(monkeypatch):
    """A short final reply invalidates the makespan even if HTTP itself succeeded."""
    cohort = Cohort(
        "synthetic",
        [Session(f"s{i}", [Turn([i, 0], 2, 0), Turn([i, 1], 3, 0)]) for i in range(3)],
    )
    calls = []
    now = 100.0
    clock = SimpleNamespace(monotonic=lambda: now)
    monkeypatch.setattr("experiments.evaluation.serve.mochi_agentx.replay.time", clock)

    async def serve(request: httpx.Request) -> httpx.Response:
        nonlocal now
        body = json.loads(request.content)
        prompt = tuple(body["prompt"])
        calls.append((prompt, request.url.host, request.headers["X-Data-Parallel-Rank"]))
        await asyncio.sleep(0)
        if prompt == (0, 0) and sum(call[0] == prompt for call in calls) == 1:
            now += 3.0
            return httpx.Response(503)
        output_tokens = body["max_tokens"] - (prompt == (2, 1))
        event = {"choices": [{"text": "x"}], "usage": {"prompt_tokens": 2, "completion_tokens": output_tokens}}
        return httpx.Response(200, text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            return await replay(cohort, ["http://replica0", "http://replica1"], 2, "mochi", client)

    result = asyncio.run(run())

    assert calls[:3] == [((0, 0), "replica0", "0"), ((1, 0), "replica1", "0"), ((2, 0), "replica0", "1")]
    for session in range(3):
        session_calls = [call for call in calls if call[0][0] == session]
        assert [call[0][1] for call in session_calls] == ([0, 0, 1] if session == 0 else [0, 1])
        assert len({call[1:] for call in session_calls}) == 1
    requests = {(row.session, row.turn): row for row in result.requests}
    assert requests["s0", 0].retried
    assert requests["s0", 0].ttft_seconds == 3.0
    assert requests["s0", 0].completed_seconds <= requests["s0", 1].sent_seconds
    assert [(error.session, error.turn) for error in result.failed_requests] == [("s2", 1)]
    with pytest.raises(RuntimeError):
        result.validate()


def test_draft_staging_uses_only_pinned_files_and_rejects_replacement(tmp_path):
    source = tmp_path / "export"
    source.mkdir()
    entries = []
    for name in ("config.json", "model.safetensors.index.json", "model.safetensors"):
        path = source / name
        path.write_bytes(b"original")
        entries.append(ModelManifestFile(path=name, size=path.stat().st_size, sha256=sha256_file(path)))
    manifest = build_model_manifest(tuple(entries), None, None, tokenizer_mode="policy")
    (source / MODEL_MANIFEST_FILENAME).write_text(manifest.model_dump_json())
    (source / "other.bin").write_bytes(b"unlisted")

    staged = tmp_path / "staged"
    _stage_draft(str(source), manifest.identity, staged)
    assert {p.name for p in staged.iterdir()} == {e.path for e in entries}
    with pytest.raises(ValueError):
        _stage_draft(str(source), "sha256:" + "0" * 64, tmp_path / "wrong-pin")
    assert not (tmp_path / "wrong-pin").exists()
    (source / "model.safetensors").write_bytes(b"replaced")
    with pytest.raises(ValueError, match=r"model\.safetensors"):
        _stage_draft(str(source), manifest.identity, tmp_path / "replaced")
    assert (staged / "model.safetensors").read_bytes() == b"original"


def test_replay_rejects_signed_cohort_before_launch(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--preset", "ep16", "--cohort", "https://store.invalid/cohort?key=canary", "--output", "trial"])
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "canary" not in error
