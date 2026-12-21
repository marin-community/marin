# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import fsspec
import pytest
from fastapi.testclient import TestClient
from marina.applets import AppletServices
from marina.db import UrlDatabase

from infra.marina.apps.mochi_rollouts.server import app


def test_retained_rollout_opens_from_a_storage_prefix(tmp_path: Path, monkeypatch):
    archive = io.BytesIO()
    record = {
        "trajectory": {"instance_id": "task-17"},
        "response": {"messages": [{"role": "assistant", "content": "Hi"}], "stop_reason": "length"},
        "reward": {"outcome": 0.5},
        "verification_result": {"status": "verified"},
    }
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("records/task-17.json.gz", gzip.compress(json.dumps(record).encode()))
        second = record | {"reward": {"outcome": 0}, "response": record["response"] | {"stop_reason": "stop"}}
        output.writestr("records/second.json.gz", gzip.compress(json.dumps(second).encode()))
        output.writestr("manifest.json", "{}")

    filesystem = fsspec.filesystem("memory")
    training = f"bucket/{tmp_path.name}/phase=train"
    prefix = f"{training}/step=00000001"
    filesystem.pipe(f"{prefix}/attempt.zip", archive.getvalue())
    filesystem.pipe(f"{prefix}/checkpoint.bin", b"unrelated")

    second_url = f"s3://{training}/step=00000002/another.zip"
    filesystem.pipe(second_url.removeprefix("s3://"), archive.getvalue())

    def list_page(path, token, delimiter):
        assert delimiter == ""
        entries = sorted(filesystem.find(path))
        index = int(token or 0)
        return (
            [{"name": name.lstrip("/"), "type": "file"} for name in entries[index : index + 2]],
            str(index + 2) if index + 2 < len(entries) else None,
        )

    monkeypatch.setattr(filesystem, "listing", SimpleNamespace(page=list_page), raising=False)
    monkeypatch.setattr(app, "filesystem_for", lambda url: (filesystem, url.removeprefix("s3://")))

    services = AppletServices(uuid4(), 1, UrlDatabase("sqlite://"), "rollout-test", "", "rollout")
    with TestClient(app.create_api(services)) as client:
        listing = client.get("/archives", params={"url": f"s3://{training}/"}).json()
        archive_url = f"s3://{prefix}/attempt.zip"
        assert [entry["url"] for entry in listing["entries"]] == [archive_url]
        next_page = client.get("/archives", params={"url": f"s3://{training}/", "token": listing["next_token"]}).json()
        assert [entry["url"] for entry in next_page["entries"]] == [second_url]
        assert next_page["next_token"] is None

        selected = client.get("/open", params={"url": archive_url}).json()
        assert selected["members"] == ["records/task-17.json.gz", "records/second.json.gz"]
        assert json.loads(selected["preview"]) == record

        summary = client.get("/summary", params={"url": archive_url})
        assert summary.json() == {"outcome": "partial", "stop_reason": "length", "reward": 0.5, "member_count": 2}
        other = client.get("/open", params={"url": archive_url, "member": "records/second.json.gz"}).json()
        assert other["summary"] == {"outcome": "fail", "stop_reason": "stop", "reward": 0, "member_count": 2}


@pytest.mark.parametrize(
    ("reward", "text", "verification", "outcome"),
    [
        (1, "answer", "verified", "pass"),
        (0, "answer", "verified", "fail"),
        (0, "", "unavailable", "no_response"),
        (0, "answer", "error", "verifier_error"),
        (0, "answer", "unavailable", "unscored"),
    ],
)
def test_rollout_summary_distinguishes_verification_and_generation(reward, text, verification, outcome):
    preview = {
        "response": {"text": text},
        "reward": {"outcome": reward},
        "verification_result": {"status": verification},
    }
    archive = app.ArchiveIndex(members=["one.json", "two.json"], preview=json.dumps(preview))

    summary = app.rollout_summary(archive)

    assert summary.outcome == outcome
    assert summary.member_count == 2


def test_checked_url_accepts_s3_and_rejects_gs() -> None:
    assert app.checked_url("s3://marin-us-east-08a/path/to/rollouts/") == "s3://marin-us-east-08a/path/to/rollouts/"
    with pytest.raises(app.HTTPException) as exc:
        app.checked_url("gs://marin-bucket/path/to/rollouts/")
    assert exc.value.status_code == 400
    assert "s3://" in str(exc.value.detail)
    assert "gs://" not in str(exc.value.detail)
