# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The retained-release image rewrite: binding verification, row rewrite, and commit shape."""

import hashlib
import json
import re
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from huggingface_hub import DatasetCard
from huggingface_hub.hf_api import RepoFile
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation import license_publication
from experiments.post_training.task_curation.license_resolution import license_evidence
from experiments.post_training.task_curation.rewrite_release_images import (
    PROVENANCE_FILENAME,
    SUPERSEDED_REWRITES_KEY,
    ImageBinding,
    VerifiedBinding,
    context_content_digest,
    declared_context_digests,
    read_bindings,
    republish,
    rewrite_spec,
    row_json_style,
    serialize,
    verify_bindings,
)
from experiments.post_training.task_curation.tests.license_fixtures import fixture_license

REPO = "open-athena/test-release"
REVISION = "b" * 40
IMAGE = (
    "ghcr.io/marin-community/rl-data-cohort-taskspec:tag@ghcr.io/marin-community/rl-data-cohort-taskspec@sha256:"
    + "d" * 64
)
CANONICAL_IMAGE = "ghcr.io/marin-community/rl-data-cohort-taskspec@sha256:" + "d" * 64
CONTEXT_BYTES = b"the archived context bytes"
CONTEXT_SHA256 = hashlib.sha256(CONTEXT_BYTES).hexdigest()

TASK_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("path", pa.string()),
        ("task_spec", pa.string()),
        ("task_sha256", pa.string()),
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
            "argv": ["python3", "grade.py"],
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
            }
        )
    return pa.Table.from_pylist(rows, schema=TASK_SCHEMA)


def release_table_with_schema_valid_specs() -> pa.Table:
    """A release whose rows parse as real TaskSpecs before the rewrite.

    The full model round-trip matters: the rewrite must leave rows the
    acceptance-controls cohort reader can parse, which a minimal hand-built
    dictionary does not prove.
    """
    rows = []
    for index in range(3):
        task = schema_valid_task_spec(f"task-{index}")
        serialized = task.model_dump_json()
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


def schema_valid_task_spec(task_id: str):
    """One minimal TaskSpec the full model accepts, carrying a declared build."""
    from taskcompendium.models import TaskSpec  # noqa: PLC0415

    return TaskSpec.model_validate(
        {
            "id": task_id,
            "context": {"events": [{"type": "message", "role": "user", "content": "do the task"}]},
            "environment_requirements": {
                "docker_build": docker_build(),
                "command_semantics": "linux_process",
            },
            "answer_type": "text",
            "answer_format": {"kind": "plain_text"},
            "grader": {
                "kind": "script",
                "argv": ["python3", "grade.py"],
                "environment": {"docker_build": docker_build(), "command_semantics": "linux_process"},
            },
            "source": {
                "dataset": "test-dataset",
                "revision": "r" * 40,
                "row": "0",
                "importer_revision": "i" * 40,
            },
        }
    )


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
    return ImageBinding(source_id="TaskTrove:test-source", image=CANONICAL_IMAGE)


def second_docker_build() -> dict:
    """A second declared context: different Dockerfile bytes from the first."""
    return {
        "files": [
            {
                "path": "Dockerfile",
                "source": {"kind": "inline_file", "content_base64": "RlJPTSBweXRob246My4xMS1zbGltCg=="},
            }
        ]
    }


def per_context_bindings() -> tuple[ImageBinding, ...]:
    return (
        ImageBinding(
            source_id="TaskTrove:test-source",
            image=CANONICAL_IMAGE,
            context_digest=context_content_digest(docker_build()),
        ),
        ImageBinding(
            source_id="TaskTrove:test-source",
            image="ghcr.io/marin-community/rl-data-cohort-taskspec@sha256:" + "e" * 64,
            context_digest=context_content_digest(second_docker_build()),
        ),
    )


def per_context_manifest() -> list[dict]:
    contexts = [docker_build(), second_docker_build()]
    entries = []
    for index, build in enumerate(contexts):
        archive = f"context-{index}.tar.gz".encode()
        entries.append(
            {
                "source_id": "TaskTrove:test-source",
                "release_repo": REPO,
                "release_revision": REVISION,
                "context_uri": f"s3://bucket/test/context-{index}.tar.gz",
                "context_sha256": hashlib.sha256(archive).hexdigest(),
                "context_digest": context_content_digest(build),
                "dockerfile": "Dockerfile",
                "files": ["Dockerfile"],
            }
        )
    return entries


def stage_context_archives(storage: "FakeStorage", manifest: list[dict]) -> None:
    for index, entry in enumerate(manifest):
        storage.write(entry["context_uri"], f"context-{index}.tar.gz".encode())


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
    """In-memory Hub boundary with atomic uploads and revision-specific readback."""

    def __init__(self, initial_folder):
        self.commits: list[dict] = []
        self._next = iter("abcdef")
        self.head = REVISION
        self.folders = {REVISION: initial_folder}

    def create_repo(self, **kwargs):
        raise RuntimeError("409 Conflict: the release already exists")

    def list_repo_tree(self, repo, **kwargs):
        return [
            RepoFile(path=path.name, size=path.stat().st_size, oid="a" * 40)
            for path in self.folders[self.head].iterdir()
        ]

    def repo_info(self, repo, **kwargs):
        return SimpleNamespace(private=True, sha=kwargs.get("revision", self.head))

    def upload_folder(self, *, repo_id, repo_type, folder_path, allow_patterns, parent_commit, commit_message):
        assert parent_commit == self.head
        revision = "f" + next(self._next) + "e" * 38
        self.commits.append(
            {
                "repo_id": repo_id,
                "parent": parent_commit,
                "revision": revision,
                "operations": [(name, folder_path / name) for name in allow_patterns],
            }
        )
        snapshot = self.folders[parent_commit].parent / revision
        snapshot.mkdir()
        for path in self.folders[parent_commit].iterdir():
            (snapshot / path.name).write_bytes(path.read_bytes())
        for name in allow_patterns:
            (snapshot / name).write_bytes((folder_path / name).read_bytes())
        self.head = revision
        self.folders[revision] = snapshot
        return SimpleNamespace(oid=revision)


@pytest.fixture
def hf(monkeypatch, tmp_path):
    initial_folder = tmp_path / REVISION
    initial_folder.mkdir()
    card = b"---\nlicense: mit\npretty_name: Original release\ntags: [conversion]\n---\n# Original conversion report\n"
    (initial_folder / "README.md").write_bytes(card)
    for name in ("manifest.json", "conversion-receipts.jsonl", "conversion-exclusions.jsonl"):
        (initial_folder / name).write_bytes(b'{"original": true}\n')
    api = FakeHfApi(initial_folder)
    monkeypatch.setattr(license_publication, "HfApi", lambda: api)
    receipt = fixture_license("TaskTrove:test-source", REPO, REVISION).model_copy(
        update={
            "evidence": [
                license_evidence(
                    f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/README.md", card, "dataset_card"
                )
            ],
        }
    )
    monkeypatch.setattr(license_publication, "read_license_receipts", lambda _path: {receipt.source_id: receipt})

    def license_download(repo, name, *, repo_type, revision):
        return str(api.folders[revision] / name)

    monkeypatch.setattr(license_publication, "hf_hub_download", license_download)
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
    assert binding.image == CANONICAL_IMAGE


def test_binding_line_accepts_an_untagged_destination():
    binding = ImageBinding.parse(f"TaskTrove:test-source {CANONICAL_IMAGE}")
    assert binding.image == CANONICAL_IMAGE


def test_binding_line_image_satisfies_the_taskspec_schema_pattern():
    """The pinned reference a rewrite writes must parse as a TaskSpec docker_image."""
    assert re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", CANONICAL_IMAGE)


def test_binding_line_without_digest_refuses():
    with pytest.raises(ValueError, match="not a canonical repo@sha256:digest reference"):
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
    by_context, _ = verify_bindings(
        repo=REPO,
        revision=REVISION,
        bindings=(binding(),),
        contexts_manifest=contexts_manifest(),
    )
    assert by_context[next(iter(by_context))].image == CANONICAL_IMAGE
    assert by_context[next(iter(by_context))].context_sha256 == CONTEXT_SHA256
    assert by_context[next(iter(by_context))].context_uri == "s3://bucket/test/context.tar.gz"


def test_verify_binding_accepts_a_tagged_provenance_image(storage, hf, monkeypatch, tmp_path):
    """A provenance that recorded the tagged destination still chains: same canonical pin."""
    staged_fixtures(storage)
    rewritten = "0" * 40
    provenance_path = tmp_path / "tagged-provenance.json"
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
    by_context, _ = verify_bindings(
        repo=REPO,
        revision=rewritten,
        bindings=(binding(),),
        contexts_manifest=contexts_manifest(),
    )
    assert by_context[next(iter(by_context))].image == CANONICAL_IMAGE


def test_verify_binding_refuses_foreign_release_pin(storage):
    staged_fixtures(storage)
    with pytest.raises(ValueError, match="materialized from"):
        verify_bindings(
            repo=REPO,
            revision="a" * 40,
            bindings=(binding(),),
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
                "docker_image": CANONICAL_IMAGE,
            }
        )
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.rewrite_release_images.hf_hub_download",
        hf_download_factory(str(tmp_path / "tasks.parquet"), {rewritten: str(provenance_path)}),
    )
    by_context, _ = verify_bindings(
        repo=REPO,
        revision=rewritten,
        bindings=(binding(),),
        contexts_manifest=contexts_manifest(),
    )
    assert by_context[next(iter(by_context))].image == CANONICAL_IMAGE
    assert by_context[next(iter(by_context))].context_sha256 == CONTEXT_SHA256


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
        verify_bindings(
            repo=REPO,
            revision=rewritten,
            bindings=(binding(),),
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
        verify_bindings(
            repo=REPO,
            revision=rewritten,
            bindings=(binding(),),
            contexts_manifest=[{**contexts_manifest()[0], SUPERSEDED_REWRITES_KEY: []}],
        )


def test_verify_binding_accepts_a_declared_superseded_rewrite_hop(storage, hf, monkeypatch, tmp_path):
    """A corrected-context rebuild republishes from a defective earlier rewrite.

    The broken head's provenance recorded a defective (context, image) pair; the
    new manifest stages the corrected context and names the earlier pair as
    superseded. The chain walk must reach the manifest's release pin through it.
    """
    staged_fixtures(storage)
    broken_head = "0" * 40
    provenance_path = tmp_path / "broken-head-provenance.json"
    provenance_path.write_text(
        json.dumps(
            {
                "source_revision": REVISION,
                "context_sha256": "9" * 64,
                "docker_image": (
                    "ghcr.io/marin-community/rl-data-cohort-taskspec:old-tag"
                    "@ghcr.io/marin-community/rl-data-cohort-taskspec@sha256:" + "e" * 64
                ),
            }
        )
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.rewrite_release_images.hf_hub_download",
        hf_download_factory(str(tmp_path / "tasks.parquet"), {broken_head: str(provenance_path)}),
    )
    manifest = [
        {
            **contexts_manifest()[0],
            SUPERSEDED_REWRITES_KEY: [
                {
                    "context_sha256": "9" * 64,
                    "docker_image": "ghcr.io/marin-community/rl-data-cohort-taskspec@sha256:" + "e" * 64,
                }
            ],
        }
    ]
    by_context, _ = verify_bindings(
        repo=REPO,
        revision=broken_head,
        bindings=(binding(),),
        contexts_manifest=manifest,
    )
    assert by_context[next(iter(by_context))].image == CANONICAL_IMAGE
    assert by_context[next(iter(by_context))].context_sha256 == CONTEXT_SHA256


def test_verify_binding_refuses_a_superseded_context_under_a_foreign_image(storage, hf, monkeypatch, tmp_path):
    """The superseded declaration names pairs: a declared context reached through an undeclared image refuses.

    Without the pair discipline a manifest could launder any foreign image into
    the chain by declaring only the earlier context digest.
    """
    staged_fixtures(storage)
    broken_head = "0" * 40
    provenance_path = tmp_path / "broken-head-provenance.json"
    provenance_path.write_text(
        json.dumps(
            {
                "source_revision": REVISION,
                "context_sha256": "9" * 64,
                "docker_image": "ghcr.io/marin-community/rl-data-cohort-taskspec@sha256:" + "f" * 64,
            }
        )
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.rewrite_release_images.hf_hub_download",
        hf_download_factory(str(tmp_path / "tasks.parquet"), {broken_head: str(provenance_path)}),
    )
    manifest = [
        {
            **contexts_manifest()[0],
            SUPERSEDED_REWRITES_KEY: [
                {
                    "context_sha256": "9" * 64,
                    "docker_image": "ghcr.io/marin-community/rl-data-cohort-taskspec@sha256:" + "e" * 64,
                }
            ],
        }
    ]
    with pytest.raises(ValueError, match="different image"):
        verify_bindings(
            repo=REPO,
            revision=broken_head,
            bindings=(binding(),),
            contexts_manifest=manifest,
        )


def test_verify_binding_refuses_a_malformed_superseded_declaration(storage):
    staged_fixtures(storage)
    manifest = [
        {
            **contexts_manifest()[0],
            SUPERSEDED_REWRITES_KEY: [{"context_sha256": "not-a-digest", "docker_image": CANONICAL_IMAGE}],
        }
    ]
    with pytest.raises(ValueError, match="malformed"):
        verify_bindings(
            repo=REPO,
            revision=REVISION,
            bindings=(binding(),),
            contexts_manifest=manifest,
        )


def test_verify_binding_refuses_changed_archive_bytes(storage):
    storage.write("s3://bucket/test/context.tar.gz", b"different bytes")
    with pytest.raises(ValueError, match="hashes to"):
        verify_bindings(
            repo=REPO,
            revision=REVISION,
            bindings=(binding(),),
            contexts_manifest=contexts_manifest(),
        )


def test_verify_binding_refuses_missing_manifest_entry(storage):
    staged_fixtures(storage)
    manifest = [{**contexts_manifest()[0], "source_id": "TaskTrove:other"}]
    with pytest.raises(ValueError, match="exactly one expected"):
        verify_bindings(
            repo=REPO,
            revision=REVISION,
            bindings=(binding(),),
            contexts_manifest=manifest,
        )


def test_declared_context_digests_requires_one_shared_context():
    records = release_table().to_pylist()
    assert len(declared_context_digests(records)) == 1
    varied = json.loads(records[0]["task_spec"])
    varied["environment_requirements"]["docker_build"]["files"][0]["source"]["content_base64"] = "WFla"
    records[0]["task_spec"] = json.dumps(varied, separators=(",", ":"))
    assert len(declared_context_digests(records)) == 2


def test_declared_context_digests_ignores_per_row_mtime_noise():
    """Timestamps differ per converted row; the content a build consumes does not.

    The inferredbugs release declares one shared context in content across
    9,659 rows, each carrying its own mtime_ns — the guard must not refuse it.
    """
    records = release_table().to_pylist()
    for index, record in enumerate(records):
        spec = json.loads(record["task_spec"])
        spec["environment_requirements"]["docker_build"]["files"][0]["mtime_ns"] = 1773706393624318100 + index
        record["task_spec"] = json.dumps(spec, separators=(",", ":"))
    assert len(declared_context_digests(records)) == 1


def test_rewrite_spec_clears_build_and_pins_image_everywhere():
    spec = task_spec("task-0")
    by_context = {
        context_content_digest(docker_build()): VerifiedBinding(
            source_id="TaskTrove:test-source",
            image=CANONICAL_IMAGE,
            context_uri="s3://bucket/test/context.tar.gz",
            context_sha256=CONTEXT_SHA256,
            context_digest=context_content_digest(docker_build()),
            declared_context_sha256="",
        )
    }
    rewritten, changed = rewrite_spec(spec, by_context, (), baked_setup=())
    assert "docker_build" in changed and "docker_image" in changed
    assert rewritten["environment_requirements"]["docker_build"] is None
    assert rewritten["environment_requirements"]["docker_image"] == CANONICAL_IMAGE
    assert rewritten["grader"]["environment"]["docker_build"] is None
    assert rewritten["grader"]["environment"]["docker_image"] == CANONICAL_IMAGE


def test_rewrite_spec_removes_only_the_baked_setup_commands():
    spec = task_spec("task-0")
    spec["environment_requirements"]["setup_commands"] = [
        "mkdir -p /app",
        "(cd /app && apt-get update && apt-get install -y curl)",
    ]
    by_context = {
        context_content_digest(docker_build()): VerifiedBinding(
            source_id="TaskTrove:test-source",
            image=CANONICAL_IMAGE,
            context_uri="s3://bucket/test/context.tar.gz",
            context_sha256=CONTEXT_SHA256,
            context_digest=context_content_digest(docker_build()),
            declared_context_sha256="",
        )
    }
    rewritten, changed = rewrite_spec(
        spec,
        by_context,
        (),
        baked_setup=(("(cd /app && apt-get update && apt-get install -y curl)"),),
    )
    assert "setup_commands" in changed
    assert rewritten["environment_requirements"]["setup_commands"] == ["mkdir -p /app"]


def test_rewrite_spec_touches_nothing_when_already_pinned():
    spec = task_spec("task-0")
    spec["environment_requirements"]["docker_build"] = None
    spec["environment_requirements"]["docker_image"] = CANONICAL_IMAGE
    spec["grader"]["environment"]["docker_build"] = None
    spec["grader"]["environment"]["docker_image"] = CANONICAL_IMAGE
    by_context = {
        context_content_digest(docker_build()): VerifiedBinding(
            source_id="TaskTrove:test-source",
            image=CANONICAL_IMAGE,
            context_uri="s3://bucket/test/context.tar.gz",
            context_sha256=CONTEXT_SHA256,
            context_digest=context_content_digest(docker_build()),
            declared_context_sha256="",
        )
    }
    rewritten, changed = rewrite_spec(spec, by_context, (), baked_setup=())
    assert changed == []
    assert rewritten == spec


def test_row_json_style_detects_compact_and_spaced():
    assert row_json_style('{"id": "task-0"}') == "spaced"
    assert row_json_style('{"id":"task-0"}') == "compact"
    with pytest.raises(ValueError, match="unrecognized JSON serialization style"):
        row_json_style('{"id" : "task-0"}')


def test_republish_writes_a_schema_valid_taskspec_pin(storage, hf, tmp_path, monkeypatch):
    """The rewritten row must parse as a real TaskSpec (the stack-php acceptance failure).

    A bindings destination carries a tag; the row's docker_image must be the
    canonical repo@sha256:digest reference the TaskSpec schema's pattern
    accepts, not the tagged destination verbatim.
    """
    staged_fixtures(storage)
    release = release_table_with_schema_valid_specs()
    source_path = tmp_path / "schema-valid.parquet"
    pq.write_table(release, source_path)
    monkeypatch.setattr(
        "experiments.post_training.task_curation.rewrite_release_images.hf_hub_download",
        lambda repo, filename, repo_type, revision: str(source_path),
    )
    republish(
        intended_use=IntendedUse.TRAIN,
        repo=REPO,
        revision=REVISION,
        bindings=(ImageBinding(source_id="TaskTrove:test-source", image=IMAGE),),
        contexts_manifest=contexts_manifest(),
        baked_setup=(),
        ruling="ruling-123",
        repair_name="image-rewrite-test",
        reason="the declared context was unresolved",
    )
    tasks_path = hf.commits[0]["operations"][0][1]
    rows = pq.read_table(tasks_path).to_pylist()
    from taskcompendium.models import TaskSpec  # noqa: PLC0415

    for row in rows:
        task = TaskSpec.model_validate_json(row["task_spec"])
        assert task.environment_requirements.docker_image == CANONICAL_IMAGE
        assert task.grader.environment.docker_image == CANONICAL_IMAGE
        assert task.environment_requirements.docker_build is None


def test_serialize_round_trips_each_style():
    document = {"id": "task-0"}
    assert serialize(document, "compact") == '{"id":"task-0"}'
    assert serialize(document, "spaced") == '{"id": "task-0"}'


@pytest.mark.parametrize("intended_use", [IntendedUse.TRAIN, IntendedUse.EVAL])
def test_republish_atomically_preserves_rows_provenance_and_license(storage, hf, intended_use, monkeypatch):
    check_publication = license_publication.check_publication

    def check_declared_use(source_id, dataset_id, revision, use, **kwargs):
        if use != intended_use.value:
            raise ValueError(f"This source only permits {intended_use.value} use")
        return check_publication(source_id, dataset_id, revision, use, **kwargs)

    monkeypatch.setattr(license_publication, "check_publication", check_declared_use)
    staged_fixtures(storage)
    provenance = republish(
        intended_use=intended_use,
        repo=REPO,
        revision=REVISION,
        bindings=(binding(),),
        contexts_manifest=contexts_manifest(),
        baked_setup=(),
        ruling="ruling-123",
        repair_name="image-rewrite-test",
        reason="the declared context was unresolved",
    )
    assert len(hf.commits) == 1
    first = hf.commits[0]
    assert first["parent"] == REVISION
    files = dict(first["operations"])
    assert set(files) == {
        "tasks.parquet",
        "repair-provenance.json",
        "README.md",
        "UPSTREAM_README.md",
        "publication-provenance.json",
    }
    tasks_path = files["tasks.parquet"]
    embedded = json.loads(files["repair-provenance.json"].read_text())
    assert embedded["source_revision"] == REVISION
    assert embedded["output_revision"] is None
    assert provenance["output_revision"] == provenance["head_revision"] == first["revision"]
    card = DatasetCard(files["README.md"].read_text())
    assert card.data.pretty_name == "Original release"
    assert card.data.tags == ["conversion"]
    assert "# Original conversion report" in card.text
    assert "the declared context was unresolved" in card.text
    assert card.data.license_source["dataset_id"] == REPO
    for name in ("manifest.json", "conversion-receipts.jsonl", "conversion-exclusions.jsonl"):
        assert (hf.folders[first["revision"]] / name).read_bytes() == (hf.folders[REVISION] / name).read_bytes()

    committed = pq.read_table(tasks_path)
    assert committed.num_rows == 3
    for record in committed.to_pylist():
        spec = json.loads(record["task_spec"])
        assert spec["environment_requirements"]["docker_build"] is None
        assert spec["environment_requirements"]["docker_image"] == CANONICAL_IMAGE
        assert record["task_sha256"] == hashlib.sha256(record["task_spec"].encode()).hexdigest()
    assert provenance["docker_image"] == CANONICAL_IMAGE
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
        spec["environment_requirements"]["docker_image"] = CANONICAL_IMAGE
        spec["grader"]["environment"]["docker_build"] = None
        spec["grader"]["environment"]["docker_image"] = CANONICAL_IMAGE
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
        intended_use=IntendedUse.TRAIN,
        repo=REPO,
        revision=REVISION,
        bindings=(binding(),),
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


def release_table_two_contexts() -> pa.Table:
    """Three rows over two declared contexts: rows 0-1 share the first context, row 2 the second."""
    builds = (docker_build(), second_docker_build())
    rows = []
    for index in range(3):
        spec = task_spec(f"task-{index}")
        build = builds[0] if index < 2 else builds[1]
        spec["environment_requirements"]["docker_build"] = build
        spec["grader"]["environment"]["docker_build"] = build
        serialized = json.dumps(spec, separators=(",", ":"))
        rows.append(
            {
                "id": f"task-{index}",
                "path": f"task-{index}",
                "task_spec": serialized,
                "task_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
            }
        )
    return pa.Table.from_pylist(rows, schema=TASK_SCHEMA)


def per_context_release(storage, monkeypatch, tmp_path):
    """The two-context release staged with its per-context manifest and bindings."""
    staged_fixtures(storage)
    stage_context_archives(storage, per_context_manifest())
    local = tmp_path / "tasks-two-contexts.parquet"
    pq.write_table(release_table_two_contexts(), local)
    monkeypatch.setattr(
        "experiments.post_training.task_curation.rewrite_release_images.hf_hub_download",
        lambda repo, filename, repo_type, revision: str(local),
    )
    monkeypatch.chdir(tmp_path)
    return local


def test_binding_line_parses_the_per_context_shape():
    line = f"TaskTrove:test-source {context_content_digest(docker_build())} {IMAGE}"
    binding = ImageBinding.parse(line)
    assert binding.context_digest == context_content_digest(docker_build())


def test_binding_line_two_members_stays_single_context():
    line = f"TaskTrove:test-source {IMAGE}"
    binding = ImageBinding.parse(line)
    assert binding.context_digest is None


def test_rewrite_binds_each_row_to_its_own_declared_context(storage, hf, monkeypatch, tmp_path):
    per_context_release(storage, monkeypatch, tmp_path)
    provenance = republish(
        intended_use=IntendedUse.TRAIN,
        repo=REPO,
        revision=REVISION,
        bindings=per_context_bindings(),
        contexts_manifest=per_context_manifest(),
        baked_setup=(),
        ruling="per-row-20261201",
        repair_name="per-context-rewrite-test",
        reason="each row binds its declared context",
    )
    tasks_path = hf.commits[0]["operations"][0][1]
    rows = pq.read_table(tasks_path).to_pylist()
    first, second = per_context_bindings()
    for index, row in enumerate(rows):
        spec = json.loads(row["task_spec"])
        expected = first.image if index < 2 else second.image
        assert spec["environment_requirements"]["docker_image"] == expected
        assert spec["environment_requirements"]["docker_build"] is None
        assert spec["grader"]["environment"]["docker_image"] == expected
        assert spec["grader"]["environment"]["docker_build"] is None
    assert provenance["bindings"][0]["context_digest"] == first.context_digest
    assert provenance["bindings"][1]["context_digest"] == second.context_digest
    assert {entry["docker_image"] for entry in provenance["bindings"]} == {first.image, second.image}


def test_rewrite_binds_actor_and_grader_onto_their_own_contexts(storage, hf, monkeypatch, tmp_path):
    """A row whose actor and grader declare different contexts pins two images."""
    staged_fixtures(storage)
    stage_context_archives(storage, per_context_manifest())
    local = tmp_path / "tasks-split.parquet"
    table = release_table_two_contexts()
    records = table.to_pylist()
    spec = json.loads(records[2]["task_spec"])
    spec["environment_requirements"]["docker_build"] = docker_build()
    records[2]["task_spec"] = json.dumps(spec, separators=(",", ":"))
    records[2]["task_sha256"] = hashlib.sha256(records[2]["task_spec"].encode()).hexdigest()
    pq.write_table(pa.Table.from_pylist(records, schema=TASK_SCHEMA), local)
    monkeypatch.setattr(
        "experiments.post_training.task_curation.rewrite_release_images.hf_hub_download",
        lambda repo, filename, repo_type, revision: str(local),
    )
    monkeypatch.chdir(tmp_path)
    republish(
        intended_use=IntendedUse.TRAIN,
        repo=REPO,
        revision=REVISION,
        bindings=per_context_bindings(),
        contexts_manifest=per_context_manifest(),
        baked_setup=(),
        ruling="per-row-20261201",
        repair_name="per-context-rewrite-test",
        reason="each row binds its declared context",
    )
    tasks_path = hf.commits[0]["operations"][0][1]
    rows = pq.read_table(tasks_path).to_pylist()
    split = json.loads(rows[2]["task_spec"])
    first, second = per_context_bindings()
    assert split["environment_requirements"]["docker_image"] == first.image
    assert split["grader"]["environment"]["docker_image"] == second.image


def test_rewrite_refuses_a_declared_context_no_binding_covers(storage, hf, monkeypatch, tmp_path):
    per_context_release(storage, monkeypatch, tmp_path)
    first, _ = per_context_bindings()
    with pytest.raises(ValueError, match="no binding"):
        republish(
            intended_use=IntendedUse.TRAIN,
            repo=REPO,
            revision=REVISION,
            bindings=(first,),
            contexts_manifest=per_context_manifest(),
            baked_setup=(),
            ruling="per-row-20261201",
            repair_name="per-context-rewrite-test",
            reason="each row binds its declared context",
        )


def test_rewrite_is_idempotent_through_its_own_per_context_output(storage, hf, monkeypatch, tmp_path):
    """Re-running the rewrite onto its own output re-verifies without committing."""
    per_context_release(storage, monkeypatch, tmp_path)
    first_pass = republish(
        intended_use=IntendedUse.TRAIN,
        repo=REPO,
        revision=REVISION,
        bindings=per_context_bindings(),
        contexts_manifest=per_context_manifest(),
        baked_setup=(),
        ruling="per-row-20261201",
        repair_name="per-context-rewrite-test",
        reason="each row binds its declared context",
    )
    rows_revision = first_pass["output_revision"]
    rows = pq.read_table(hf.commits[0]["operations"][0][1]).to_pylist()
    pinned = tmp_path / "pinned.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=TASK_SCHEMA), pinned)
    provenance_path = tmp_path / "own-provenance.json"

    def download(repo, filename, repo_type, revision):
        if filename == PROVENANCE_FILENAME:
            if revision != rows_revision:
                raise FileNotFoundError(f"no provenance at {revision}")
            return str(provenance_path)
        return str(pinned)

    monkeypatch.setattr(
        "experiments.post_training.task_curation.rewrite_release_images.hf_hub_download",
        download,
    )
    provenance_path.write_text(
        json.dumps(
            {
                "source_revision": REVISION,
                "bindings": [
                    {
                        "context_digest": binding.context_digest,
                        "docker_image": binding.image,
                    }
                    for binding in per_context_bindings()
                ],
            }
        )
    )
    second_pass = republish(
        intended_use=IntendedUse.TRAIN,
        repo=REPO,
        revision=rows_revision,
        bindings=per_context_bindings(),
        contexts_manifest=per_context_manifest(),
        baked_setup=(),
        ruling="per-row-20261201",
        repair_name="per-context-rewrite-test",
        reason="each row binds its declared context",
    )
    assert len(hf.commits) == 1
    assert second_pass["changed_fields"] == []
    assert second_pass["output_revision"] == rows_revision
    assert second_pass["head_revision"] == rows_revision
