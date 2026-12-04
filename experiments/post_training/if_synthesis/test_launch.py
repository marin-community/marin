# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import datetime
import hashlib
import json
import os
from pathlib import Path

import fsspec
import numpy as np
import pytest
from transformers import AutoTokenizer

from experiments.post_training.if_synthesis import job, launch
from experiments.post_training.if_synthesis.relay import MODELS, Relay, RelayError
from experiments.post_training.if_synthesis.render import chat_template_kwargs, render_all_assistant

TOKENIZER = Path(os.environ.get("IF694_TOKENIZER", "/mnt/storage/karan-scratchpad/task-694/pilot/tokenizer"))

TWO_TURN = {
    "id": "if694-00001",
    "messages": [
        {"role": "user", "content": "Explain tides. Use 2 bullets."},
        {
            "role": "assistant",
            "content": "- the moon pulls water\n- the sun adds a little",
            "reasoning_content": "Two bullets.",
        },
        {"role": "user", "content": "Now 3 bullets."},
        {"role": "assistant", "content": "- a\n- b\n- c", "reasoning_content": "Three now."},
    ],
}


@pytest.fixture(scope="module")
def tok():
    if not (TOKENIZER / "tokenizer.json").exists():
        pytest.skip("Marin tokenizer not available")

    return AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)


@pytest.mark.parametrize("row_id", ["if694-00001", "if694-00002", "if694-00003", "if694-00004"])
def test_render_supervises_every_assistant_turn(tok, row_id):
    row = {**TWO_TURN, "id": row_id}
    out = render_all_assistant(row, tok)
    ids, w = out["input_ids"].tolist(), out["loss_weights"]
    # prediction-indexed: token p is trained when w[p - 1] == 1
    trained = tok.decode([ids[p] for p in range(1, len(ids)) if w[p - 1] == 1])
    untrained = tok.decode([ids[p] for p in range(1, len(ids)) if w[p - 1] == 0])
    for text in (
        "<|start_think|>Two bullets.<|end_think|>",
        "- the sun adds a little<|eot_id|>",
        "<|start_think|>Three now.<|end_think|>",
    ):
        assert text in trained
    assert "Explain tides" not in trained and "Now 3 bullets" not in trained and "user" not in trained
    assert "Explain tides" in untrained and "Now 3 bullets" in untrained
    assert ids[-3:] == [tok.convert_tokens_to_ids(t) for t in ("<|eot_id|>", "Ġ", "<|end_of_text|>")]
    assert w[-3:].tolist() == [1.0, 1.0, 0.0]
    header = "Reasoning: /think" in tok.decode(ids)
    assert header == bool(chat_template_kwargs(row_id))
    assert w[0] == 0 and np.isin(w, [0.0, 1.0]).all()


def test_render_rejects_bad_rows(tok):
    bad = {
        **TWO_TURN,
        "messages": [*TWO_TURN["messages"][:-1], {"role": "assistant", "content": "x", "reasoning_content": " "}],
    }
    with pytest.raises(ValueError):
        render_all_assistant(bad, tok)
    with pytest.raises(ValueError):
        render_all_assistant({**TWO_TURN, "messages": [{"role": "system", "content": "s"}, *TWO_TURN["messages"]]}, tok)


def test_thinking_header_split_is_about_half():
    on = sum(bool(chat_template_kwargs(f"if694-{i:05d}")) for i in range(1000))
    assert 420 < on < 580


CALIB_ROW = {
    "id": "c0",
    "label": "pass",
    "models": ["glm-5.3"],
    "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning_content": "r"}],
}


def _launch_dir(tmp_path, monkeypatch, *, go=None, clear=None):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        json.dumps({"id": "t", "base_prompts": ["p"], "turns": [{"text": "p", "update": None, "constraints": []}]})
        + "\n"
    )
    gate = tmp_path / "gate.md"
    gate.write_text("gate")
    calibration = tmp_path / "calibration.jsonl"
    calibration.write_text(json.dumps(CALIB_ROW) + "\n")
    monkeypatch.setattr(launch, "git", lambda *a: "" if a[0] == "status" else "abc123")
    launch.write_plan(tmp_path / "L", tasks, calibration, gate, "pilot-test")
    plan_sha = launch.sha256_file(tmp_path / "L/plan.json")
    later = (datetime.datetime.now(datetime.UTC) + datetime.timedelta(hours=4)).isoformat()
    go = go or {"decision": "GO", "plan_sha256": plan_sha, "expires_utc": later}
    (tmp_path / "L/RINGTAIL-GO.json").write_text(json.dumps(go))
    go_sha = launch.sha256_file(tmp_path / "L/RINGTAIL-GO.json")
    clear = clear or {"decision": "CLEAR", "plan_sha256": plan_sha, "ringtail_go_sha256": go_sha, "expires_utc": later}
    (tmp_path / "L/CPU-CLEAR.json").write_text(json.dumps(clear))
    return tmp_path / "L", plan_sha


def test_plan_pins(tmp_path, monkeypatch):
    launch_dir, _ = _launch_dir(tmp_path, monkeypatch)
    plan = json.loads((launch_dir / "plan.json").read_text())
    assert plan["call_cap"] == 2 * 4 * 1 + 1 and plan["models"] == list(MODELS) and plan["slots_per_endpoint"] == 1
    assert plan["output"] == "s3://marin-rno2a/tmp/ttl=30d/if694/pilot-test" and plan["commit"] == "abc123"
    assert set(plan["source_hashes"]) >= {"constraints.py", "generate.py", "job.py", "launch.py", "render.py"}


def test_approve_accepts_matching_receipts(tmp_path, monkeypatch):
    launch_dir, plan_sha = _launch_dir(tmp_path, monkeypatch)
    assert launch.approve(launch_dir)[1] == plan_sha


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d, sha: (d / "RINGTAIL-GO.json").write_text(
            json.dumps({"decision": "GO", "plan_sha256": "0" * 64, "expires_utc": "2099-01-01T00:00:00Z"})
        ),
        lambda d, sha: (d / "CPU-CLEAR.json").write_text(
            json.dumps(
                {
                    "decision": "CLEAR",
                    "plan_sha256": sha,
                    "ringtail_go_sha256": "x",
                    "expires_utc": "2099-01-01T00:00:00Z",
                }
            )
        ),
        lambda d, sha: (d / "RINGTAIL-GO.json").write_text(
            json.dumps({"decision": "GO", "plan_sha256": sha, "expires_utc": "2020-01-01T00:00:00Z"})
        ),
        lambda d, sha: (d / "tasks.jsonl").write_text("changed\n"),
        lambda d, sha: (d / "REVIEW-GATE.md").write_text("changed"),
        lambda d, sha: (d / "calibration.jsonl").write_text("changed\n"),
    ],
)
def test_approve_refuses(tmp_path, monkeypatch, mutate):
    launch_dir, plan_sha = _launch_dir(tmp_path, monkeypatch)
    mutate(launch_dir, plan_sha)
    with pytest.raises((ValueError, KeyError)):
        launch.approve(launch_dir)


def test_approve_refuses_moved_commit(tmp_path, monkeypatch):
    launch_dir, _ = _launch_dir(tmp_path, monkeypatch)
    monkeypatch.setattr(launch, "git", lambda *a: "" if a[0] == "status" else "def456")
    with pytest.raises(ValueError):
        launch.approve(launch_dir)


class OkRelay:
    calls = 0

    def chat(self, model, messages, **kw):
        assert model in MODELS
        self.calls += 1
        if messages[0]["content"].startswith("You are grading"):
            return '{"does_task": true, "safety_gap": false, "score": 5}', "ok"
        return "- moon pulls water\n- sun helps", "Two bullets and no commas here."


CALIB_BYTES = ((json.dumps({**CALIB_ROW, "label": "fail"}) + "\n") * 5).encode()


def _plan(tasks_bytes):
    fs = fsspec.filesystem("memory")
    with fs.open("memory://assets/calibration.jsonl", "wb") as f:
        f.write(CALIB_BYTES)
    return {
        "source_hashes": job.source_hashes(),
        "tasks_sha256": hashlib.sha256(tasks_bytes).hexdigest(),
        "tasks_uri": "memory://assets/tasks.jsonl",
        "calibration_sha256": hashlib.sha256(CALIB_BYTES).hexdigest(),
        "calibration_uri": "memory://assets/calibration.jsonl",
        "models": list(MODELS),
        "output": job.OUTPUT_ROOT + "pilot-test",
        "k": 2,
        "workers": 2,
    }


def test_job_run_writes_exclusive_objects(monkeypatch):
    fs = fsspec.filesystem("memory")
    fs.store.clear()
    task = {
        "id": "if694-00000",
        "base_prompts": ["Explain tides."],
        "turns": [
            {
                "text": "Explain tides.",
                "update": None,
                "constraints": [{"family": "bullets_exact", "kwargs": {"n": 2}, "text": "2 bullets"}],
            }
        ],
    }
    tasks_bytes = (json.dumps(task) + "\n").encode()
    with fs.open("memory://assets/tasks.jsonl", "wb") as f:
        f.write(tasks_bytes)
    plan = _plan(tasks_bytes)
    plan["output"] = "memory://if694/pilot-test"
    monkeypatch.setattr(job, "OUTPUT_ROOT", "memory://if694/")
    monkeypatch.setattr(job.helpfulness, "CALIBRATION_MIN_FAIL_DROPS", 0)
    summary = job.run(plan, "planhash", fs=fs, relay=OkRelay())
    assert summary["kept"] == 1 and summary["tasks"] == 1
    item = json.loads(fs.cat("memory://if694/pilot-test/items/if694-00000.json"))
    assert item["messages"][-1]["content"].startswith("- moon") and "chat_template_kwargs" in item
    assert json.loads(fs.cat("memory://if694/pilot-test/PLAN.json"))["plan_sha256"] == "planhash"
    assert json.loads(fs.cat("memory://if694/pilot-test/CALIBRATION.json"))["summary"]["fail_rows"] == 5
    with pytest.raises(RuntimeError, match="not empty"):
        job.run(plan, "planhash", fs=fs, relay=OkRelay())


def test_job_refuses_changed_tasks(monkeypatch):
    fs = fsspec.filesystem("memory")
    fs.store.clear()
    with fs.open("memory://assets/tasks.jsonl", "wb") as f:
        f.write(b"{}\n")
    plan = _plan(b"other\n")
    plan["output"] = "memory://if694/x"
    monkeypatch.setattr(job, "OUTPUT_ROOT", "memory://if694/")
    with pytest.raises(RuntimeError, match=r"tasks\.jsonl"):
        job.run(plan, "p", fs=fs, relay=OkRelay())


def test_relay_call_cap_counts_every_request():
    relay = Relay(["http://127.0.0.1:9"], "tok", call_cap=3)  # nothing listens: each request fails and retries
    with pytest.raises(RelayError, match="call cap"):
        relay.chat(MODELS[0], [])  # 3 refused connections, then the 4th try hits the cap
    assert relay.calls == 3


def test_job_stops_when_calibration_fails(monkeypatch):
    fs = fsspec.filesystem("memory")
    fs.store.clear()
    tasks_bytes = b'{"id": "if694-00000", "base_prompts": ["p"], "turns": []}\n'
    with fs.open("memory://assets/tasks.jsonl", "wb") as f:
        f.write(tasks_bytes)
    plan = _plan(tasks_bytes)
    plan["output"] = "memory://if694/calib-fail"
    monkeypatch.setattr(job, "OUTPUT_ROOT", "memory://if694/")
    relay = OkRelay()
    with pytest.raises(RuntimeError, match="calibration"):
        job.run(plan, "p", fs=fs, relay=relay)
    assert relay.calls == 5  # judge calls only; no task was answered
    assert not fs.exists("memory://if694/calib-fail/items")
