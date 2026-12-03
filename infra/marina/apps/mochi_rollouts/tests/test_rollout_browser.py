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
from fastapi.testclient import TestClient
from marina.applets import AppletServices
from marina.db import UrlDatabase

from infra.marina.apps.mochi_rollouts.server import app


def test_retained_rollout_opens_from_a_storage_prefix(tmp_path: Path, monkeypatch):
    archive = io.BytesIO()
    record = {
        "trajectory": {"instance_id": "task-17"},
        "response": {"messages": [{"role": "assistant", "content": "Hi"}]},
    }
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("records/task-17.json.gz", gzip.compress(json.dumps(record).encode()))
        output.writestr("manifest.json", "{}")

    filesystem = fsspec.filesystem("memory")
    training = f"bucket/{tmp_path.name}/phase=train"
    prefix = f"{training}/step=00000001"
    filesystem.pipe(f"{prefix}/attempt.zip", archive.getvalue())
    filesystem.pipe(f"{prefix}/checkpoint.bin", b"unrelated")

    def list_page(path, token, delimiter):
        if delimiter == "":
            entries = sorted(filesystem.find(path))
            index = int(token or 0)
            return (
                [{"name": name.lstrip("/"), "type": "file"} for name in entries[index : index + 1]],
                str(index + 1) if index + 1 < len(entries) else None,
            )
        entries = filesystem.ls(path, detail=True)
        return [entry | {"name": entry["name"].lstrip("/")} for entry in entries], None

    monkeypatch.setattr(filesystem, "listing", SimpleNamespace(page=list_page), raising=False)
    monkeypatch.setattr(app, "filesystem_for", lambda url: (filesystem, url.removeprefix("s3://")))

    services = AppletServices(uuid4(), 1, UrlDatabase("sqlite://"), "rollout-test", "", "rollout")
    with TestClient(app.create_api(services)) as client:
        folder = client.get("/open", params={"url": f"s3://{prefix}/"}).json()
        assert [entry["name"] for entry in folder["entries"]] == ["attempt.zip"]
        archive_url = folder["entries"][0]["url"]
        index = client.get("/open", params={"url": archive_url}).json()
        assert index["members"] == ["records/task-17.json.gz"]
        response = client.get("/open", params={"url": archive_url, "member": index["members"][0]})
        assert response.status_code == 200
        assert json.loads(response.json()["text"]) == record

        listing = client.get("/open", params={"url": f"s3://{training}/", "recursive": True}).json()
        assert [entry["url"] for entry in listing["entries"]] == [archive_url]
        next_page = client.get(
            "/open", params={"url": f"s3://{training}/", "recursive": True, "token": listing["next_token"]}
        ).json()
        assert next_page["entries"] == []  # checkpoint.bin is on the second storage page.
        assert next_page["next_token"] is None

        selected = client.get("/open", params={"url": archive_url, "include_index": True}).json()
        assert selected["members"] == index["members"]
        assert json.loads(selected["preview"]) == record
