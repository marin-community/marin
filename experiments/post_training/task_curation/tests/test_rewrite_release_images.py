# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The retained-release image rewrite: binding verification, row rewrite, and commit shape."""

import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.post_training.task_curation.rewrite_release_images import (
    PROVENANCE_FILENAME,
    ImageBinding,
    declared_context_digests,
    read_bindings,
    republish,
    rewrite_spec,
    row_json_style,
    serialize,
    verify_binding,
)

REPO = "open-athena/test-release"
REVISION = "b" * 40
IMAGE = (
    "ghcr.io/marin-community/rl-data-cohort-taskspec:tag@ghcr.io/marin-community/rl-data-cohort-taskspec@sha256:"
    + "d" * 64
)
CONTEXT_BYTES = b"the archived context bytes"
CONTEXT_SHA256 = hashlib.sha256(CONTEXT_BYTES).hexdigest()

TASK_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("path", pa.string()),
        ("task_spec", pa.large_string()),
        ("task_sha256", pa.string()),
        ("runtime", pa.large_string()),
    ]
)


def docker_build() -> dict:
    return {
        "files": [
            {
                "path": "Dockerfile",
                "source": {"kind": "inline_file", "content_base64": "RlJPTSBweXRob246My4xMC1zbGltCg=="},
            }
        ]
    }


def task_spec(task_id: str) -> dict:
    return {
        "id": task_id,
        "environment_requirements": {
            "docker_build": docker_build(),
            "docker_image": None,
            "setup_commands": [],
        },
        "grader": {
            "kind": "script",
            "environment": {
                "docker_build": docker_build(),
                "docker_image": None,
                "setup_commands": [],
            },
        },
    }


def release_table() -> pa.Table:
    rows = []
    for index in range(3):
        spec = task_spec(f"task-{index}")
        serialized = json.dumps(spec, separators=(",", ":"))
        rows.append(
            {
                "id": f"task-{index}",
                "path": f"task-{index}",
                "task_spec": serialized,
                "task_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
                "runtime": "{}",
            }
        )
    return pa.Table.from_pylist(rows, schema=TASK_SCHEMA)


def contexts_manifest() -> list[dict]:
    return [
        {
            "source_id": "TaskTrove:test-source",
            "release_repo": REPO,
            "release_revision": REVISION,
            "context_uri": "s3://bucket/test/context.tar.gz",
            "context_sha256": CONTEXT_SHA256,
            "dockerfile": "Dockerfile",
            "files": ["Dockerfile"],
        }
    ]


def binding() -> ImageBinding:
    return ImageBinding(source_id="TaskTrove:test-source", image=IMAGE)


class FakeStorage:
    """Local object storage: URI-keyed bytes the s3 readers hit."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def write(self, uri: str, data: bytes) -> None:
        self.objects[uri] = data


def staged_fixtures(storage: FakeStorage) -> None:
    storage.write("s3://bucket/test/context.tar.gz", CONTEXT_BYTES)


@pytest.fixture
def storage(monkeypatch):
    fake = FakeStorage()

    def fake_read_bytes(self):
        return fake.objects[str(self)]

    def fake_read_text(self):
        return fake.objects[str(self)].decode()

    monkeypatch.setattr("rigging.filesystem.storage_path.StoragePath.read_bytes", fake_read_bytes)
    monkeypatch.setattr("rigging.filesystem.storage_path.StoragePath.read_text", fake_read_text)
    return fake


class FakeHfApi:
    """Records create_commit calls; returns sequential fake revisions."""

    def __init__(self):
        self.commits: list[dict] = []
        self._next = iter("abcdef")

    def create_commit(self, *, repo_id, repo_type, parent_commit, commit_message, operations):
        revision = "f" + next(self._next) + "e" * 38
        self.commits.append(
            {
                "repo_id": repo_id,
                "parent": parent_commit,
                "revision": revision,
                "message": commit_message,
                "operations": [(operation.path_in_repo, operation.path_or_fileobj) for operation in operations],
            }
        )
        return type("Commit", (), {"oid": revision})()


@pytest.fixture
def hf(monkeypatch, tmp_path):
    api = FakeHfApi()
    monkeypatch.setattr("experiments.post_training.task_curation.rewrite_release_images.HfApi", lambda: api)
    local = tmp_path / "tasks.parquet"
    pq.write_table(release_table(), local)
    monkeypatch.setattr(
        "experiments.post_training.task_curation.rewrite_release_images.hf_hub_download",
        hf_download_factory(str(local), {}),
    )
    monkeypatch.chdir(tmp_path)
    return api


def hf_download_factory(tasks_path: str, extra_documents: dict[str, str]):
    """A hf_hub_download stub: the tasks table plus per-revision extra documents."""

    def download(repo, filename, repo_type, revision):
        if filename == PROVENANCE_FILENAME:
            if revision not in extra_documents:
                raise FileNotFoundError(f"no provenance at {revision}")
            return extra_documents[revision]
        return tasks_path

    return download


def test_binding_line_parses_source_and_digest_pinned_image():
    line = f"TaskTrove:test-source some-tag {IMAGE}"
    binding = ImageBinding.parse(line)
    assert binding.source_id == "TaskTrove:test-source"
    assert binding.image == IMAGE


def test_binding_line_without_digest_refuses():
    with pytest.raises(ValueError, match="no digest-pinned image"):
        ImageBinding.parse("TaskTrove:test-source some-tag python:3.10-slim")


def test_malformed_binding_line_refuses():
    with pytest.raises(ValueError, match="Malformed binding line"):
        ImageBinding.parse("only-one-member")


def test_read_bindings_skips_comments_and_blank_lines(tmp_path):
    path = tmp_path / "bindings.txt"
    path.write_text(f"# comment\n\nTaskTrove:test-source tag {IMAGE}\n")
    bindings = read_bindings(str(path))
    assert len(bindings) == 1
    assert bindings[0].source_id == "TaskTrove:test-source"


def test_read_bindings_refuses_empty_document(tmp_path):
    path = tmp_path / "bindings.txt"
    path.write_text("# only comments\n")
    with pytest.raises(ValueError, match="No image bindings"):
        read_bindings(str(path))


def test_verify_binding_accepts_the_matching_chain(storage):
    staged_fixtures(storage)
    verified = verify_binding(
        repo=REPO,
        revision=REVISION,
        binding=binding(),
        contexts_manifest=contexts_manifest(),
    )
    assert verified.image == IMAGE
    assert verified.context_sha256 == CONTEXT_SHA256
    assert verified.context_uri == "s3://bucket/test/context.tar.gz"


def test_verify_binding_refuses_foreign_release_pin(storage):
    staged_fixtures(storage)
    with pytest.raises(ValueError, match="materialized from"):
        verify_binding(
            repo=REPO,
            revision="a" * 40,
            binding=binding(),
            contexts_manifest=[{**contexts_manifest()[0], "release_repo": "open-athena/other-release"}],
        )


def test_verify_binding_accepts_provenance_chained_rewrite(storage, hf, monkeypatch, tmp_path):
    staged_fixtures(storage)
    rewritten = "0" * 40
    provenance_path = tmp_path / "chained-provenance.json"
    provenance_path.write_text(
        json.dumps(
            {
                "source_revision": REVISION,
                "context_sha256": CONTEXT_SHA256,
                "docker_image": IMAGE,
            }
        )
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.rewrite_release_images.hf_hub_download",
        hf_download_factory(str(tmp_path / "tasks.parquet"), {rewritten: str(provenance_path)}),
    )
    verified = verify_binding(
        repo=REPO,
        revision=rewritten,
        binding=binding(),
        contexts_manifest=contexts_manifest(),
    )
    assert verified.image == IMAGE
    assert verified.context_sha256 == CONTEXT_SHA256


def test_verify_binding_refuses_chain_with_different_image(storage, hf, monkeypatch, tmp_path):
    staged_fixtures(storage)
    rewritten = "0" * 40
    provenance_path = tmp_path / "chained-provenance.json"
    provenance_path.write_text(
        json.dumps(
            {
                "source_revision": REVISION,
                "context_sha256": CONTEXT_SHA256,
                "docker_image": "ghcr.io/other@sha256:" + "e" * 64,
            }
        )
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.rewrite_release_images.hf_hub_download",
        hf_download_factory(str(tmp_path / "tasks.parquet"), {rewritten: str(provenance_path)}),
    )
    with pytest.raises(ValueError, match="different image"):
        verify_binding(
            repo=REPO,
            revision=rewritten,
            binding=binding(),
            contexts_manifest=contexts_manifest(),
        )


def test_verify_binding_refuses_chain_with_different_context(storage, hf, monkeypatch, tmp_path):
    staged_fixtures(storage)
    rewritten = "0" * 40
    provenance_path = tmp_path / "chained-provenance.json"
    provenance_path.write_text(
        json.dumps(
            {
                "source_revision": REVISION,
                "context_sha256": "9" * 64,
                "docker_image": IMAGE,
            }
        )
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.rewrite_release_images.hf_hub_download",
        hf_download_factory(str(tmp_path / "tasks.parquet"), {rewritten: str(provenance_path)}),
    )
    with pytest.raises(ValueError, match="different context"):
        verify_binding(
            repo=REPO,
            revision=rewritten,
            binding=binding(),
            contexts_manifest=contexts_manifest(),
        )


def test_verify_binding_refuses_changed_archive_bytes(storage):
    storage.write("s3://bucket/test/context.tar.gz", b"different bytes")
    with pytest.raises(ValueError, match="hashes to"):
        verify_binding(
            repo=REPO,
            revision=REVISION,
            binding=binding(),
            contexts_manifest=contexts_manifest(),
        )


def test_verify_binding_refuses_missing_manifest_entry(storage):
    staged_fixtures(storage)
    manifest = [{**contexts_manifest()[0], "source_id": "TaskTrove:other"}]
    with pytest.raises(ValueError, match="exactly one expected"):
        verify_binding(
            repo=REPO,
            revision=REVISION,
            binding=binding(),
            contexts_manifest=manifest,
        )


def test_declared_context_digests_requires_one_shared_context():
    records = release_table().to_pylist()
    assert len(declared_context_digests(records)) == 1
    varied = json.loads(records[0]["task_spec"])
    varied["environment_requirements"]["docker_build"]["files"][0]["source"]["content_base64"] = "WFla"
    records[0]["task_spec"] = json.dumps(varied, separators=(",", ":"))
    assert len(declared_context_digests(records)) == 2


def test_rewrite_spec_clears_build_and_pins_image_everywhere():
    spec = task_spec("task-0")
    rewritten, changed = rewrite_spec(spec, IMAGE, baked_setup=())
    assert "docker_build" in changed and "docker_image" in changed
    assert rewritten["environment_requirements"]["docker_build"] is None
    assert rewritten["environment_requirements"]["docker_image"] == IMAGE
    assert rewritten["grader"]["environment"]["docker_build"] is None
    assert rewritten["grader"]["environment"]["docker_image"] == IMAGE


def test_rewrite_spec_removes_only_the_baked_setup_commands():
    spec = task_spec("task-0")
    spec["environment_requirements"]["setup_commands"] = [
        "mkdir -p /app",
        "(cd /app && apt-get update && apt-get install -y curl)",
    ]
    rewritten, changed = rewrite_spec(
        spec,
        IMAGE,
        baked_setup=(("(cd /app && apt-get update && apt-get install -y curl)"),),
    )
    assert "setup_commands" in changed
    assert rewritten["environment_requirements"]["setup_commands"] == ["mkdir -p /app"]


def test_rewrite_spec_touches_nothing_when_already_pinned():
    spec = task_spec("task-0")
    spec["environment_requirements"]["docker_build"] = None
    spec["environment_requirements"]["docker_image"] = IMAGE
    spec["grader"]["environment"]["docker_build"] = None
    spec["grader"]["environment"]["docker_image"] = IMAGE
    rewritten, changed = rewrite_spec(spec, IMAGE, baked_setup=())
    assert changed == []
    assert rewritten == spec


def test_row_json_style_detects_compact_and_spaced():
    assert row_json_style('{"id": "task-0"}') == "spaced"
    assert row_json_style('{"id":"task-0"}') == "compact"
    with pytest.raises(ValueError, match="unrecognized JSON serialization style"):
        row_json_style('{"id" : "task-0"}')


def test_serialize_round_trips_each_style():
    document = {"id": "task-0"}
    assert serialize(document, "compact") == '{"id":"task-0"}'
    assert serialize(document, "spaced") == '{"id": "task-0"}'


def test_republish_commits_tasks_then_provenance(storage, hf):
    staged_fixtures(storage)
    provenance = republish(
        repo=REPO,
        revision=REVISION,
        binding=binding(),
        contexts_manifest=contexts_manifest(),
        baked_setup=(),
        ruling="ruling-123",
        repair_name="image-rewrite-test",
        reason="the declared context was unresolved",
    )
    assert len(hf.commits) == 2
    first, second = hf.commits
    assert first["parent"] == REVISION
    assert first["message"].startswith("image-rewrite-test: rewrite the build contexts")
    assert [name for name, _ in first["operations"]] == ["tasks.parquet"]
    tasks_path = first["operations"][0][1]
    assert second["parent"] == first["revision"]
    assert [name for name, _ in second["operations"]] == ["repair-provenance.json"]
    assert provenance["output_revision"] == first["revision"]
    assert provenance["head_revision"] == second["revision"]

    committed = pq.read_table(tasks_path)
    assert committed.num_rows == 3
    for record in committed.to_pylist():
        spec = json.loads(record["task_spec"])
        assert spec["environment_requirements"]["docker_build"] is None
        assert spec["environment_requirements"]["docker_image"] == IMAGE
        assert record["task_sha256"] == hashlib.sha256(record["task_spec"].encode()).hexdigest()
    assert provenance["docker_image"] == IMAGE
    assert provenance["context_sha256"] == CONTEXT_SHA256
    assert provenance["task_count"] == 3
    assert provenance["ruling"] == "ruling-123"
    assert provenance["changed_fields"] == ["docker_build", "docker_image"]


def test_republish_is_idempotent_when_already_pinned(storage, hf, tmp_path, monkeypatch):
    staged_fixtures(storage)
    table = release_table()
    records = table.to_pylist()
    for record in records:
        spec = json.loads(record["task_spec"])
        spec["environment_requirements"]["docker_build"] = None
        spec["environment_requirements"]["docker_image"] = IMAGE
        spec["grader"]["environment"]["docker_build"] = None
        spec["grader"]["environment"]["docker_image"] = IMAGE
        serialized = json.dumps(spec, separators=(",", ":"))
        record["task_spec"] = serialized
        record["task_sha256"] = hashlib.sha256(serialized.encode()).hexdigest()
    pinned_path = tmp_path / "already-pinned.parquet"
    pq.write_table(pa.Table.from_pylist(records, schema=TASK_SCHEMA), pinned_path)
    monkeypatch.setattr(
        "experiments.post_training.task_curation.rewrite_release_images.hf_hub_download",
        lambda repo, filename, repo_type, revision: str(pinned_path),
    )
    provenance = republish(
        repo=REPO,
        revision=REVISION,
        binding=binding(),
        contexts_manifest=contexts_manifest(),
        baked_setup=(),
        ruling="ruling-123",
        repair_name="image-rewrite-test",
        reason="the declared context was unresolved",
    )
    assert hf.commits == []
    assert provenance["output_revision"] == REVISION
    assert provenance["head_revision"] == REVISION
    assert provenance["changed_fields"] == []
