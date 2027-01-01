# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Admission behavior when a published chat queue predates Atlas source holds."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

from experiments.seed_rollouts import chat_worker


def test_chat_worker_skips_excluded_sources_in_a_published_queue(tmp_path: Path, monkeypatch):
    rows = [
        SimpleNamespace(shard_id="old-openmed", source="OpenMed/Medical-Reasoning-SFT-Qwen3-Next-80B", teacher="ergo"),
        SimpleNamespace(shard_id="old-when2call", source="nvidia/When2Call", teacher="ergo"),
        SimpleNamespace(shard_id="atlas-sft", source="Convence/Rust-Coder", teacher="ergo"),
        SimpleNamespace(shard_id="old-caselaw", source="ricdomolm/caselawqa-8k", teacher="ergo"),
        SimpleNamespace(shard_id="grader-available", source="fixture/graded", teacher="ergo"),
    ]
    queue = tmp_path / "queue.json"
    queue.write_text(
        json.dumps(
            {
                "teacher": "ergo",
                "region": "cw-rno2a",
                "endpoint": "/serve/teacher-ergo",
                "config": str(tmp_path / "config.json"),
                "shards": [{"shard_id": row.shard_id, "n_tasks": 1, "pass": 1} for row in rows],
            }
        )
    )
    state_root = tmp_path / "state"
    (state_root / "chat").mkdir(parents=True)
    params = {
        "slot": "chat",
        "queue": str(queue),
        "manifest": str(tmp_path / "manifest.parquet"),
        "corpus_root": str(tmp_path / "corpus"),
        "archive_root": str(tmp_path / "archive"),
        "rollout_root": str(tmp_path / "rollout"),
        "state_root": str(state_root),
        "revision": "current",
        "handoff": str(tmp_path / "handoff.json"),
        "judge_endpoint": "https://example.invalid",
        "judge_model": "fake-model",
    }
    monkeypatch.setattr(sys, "argv", ["chat_worker", json.dumps(params)])
    monkeypatch.setattr(chat_worker.shards, "read_shard_manifest", lambda _path: rows)
    monkeypatch.setattr(chat_worker, "configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(chat_worker, "iris_ctx", lambda: SimpleNamespace(job_id="/test"))
    monkeypatch.setattr(chat_worker, "require_secret", lambda _name: "fake-key")
    monkeypatch.setattr(chat_worker, "shard_progress", lambda _shard, _path: (1, 0))
    monkeypatch.setattr(chat_worker, "shard_totals", lambda *args, **kwargs: {})

    chat_worker.main()

    receipts = {entry.name for entry in (state_root / "chat").iterdir()}
    assert receipts == {"grader-available.json"}
    assert json.loads((state_root / "chat" / "grader-available.json").read_text())["state"] == "complete"
