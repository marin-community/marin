# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Extract each accepted cohort's Docker build contexts for the regional image build.

The conversion releases carry per-task Docker build contexts. A cohort may
share one context across its rows (measured: jest-v5's 20 sampled tasks
resolve to a single build) or declare many distinct contexts crossing rows
(the SWE trio shape: one context per repo-and-environment). This module
materializes every DISTINCT context declared by the release's rows — keyed by
content digest, so per-row mtime noise collapses — archives each, stages the
archives to the regional bucket, and records the context manifest the Kaniko
build job consumes (one build per distinct context; the per-row binding
ruling, 2026-12-01). The build job digest-pins one registry image per
context.
"""

import argparse
import json
import logging
import shutil
import subprocess
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.models import DockerBuildContext, TaskSpec
from taskcompendium.runtime.docker_build import materialize_docker_build

from experiments.post_training.task_curation.rewrite_release_images import context_content_digest

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CohortContext:
    source_id: str
    context_digest: str
    release_repo: str
    release_revision: str
    context_uri: str
    context_sha256: str
    dockerfile: str
    files: tuple[str, ...]


def declared_builds(release_repo: str, revision: str) -> dict[str, DockerBuildContext]:
    """Every distinct declared context, keyed by content digest, in first-seen row order.

    Both the actor's and the grader's environments contribute: a row whose
    two environments declare different contexts stages both. mtimes are
    archival noise (see ``context_content_digest``), so rows sharing bytes
    collapse to one context.
    """
    path = Path(hf_hub_download(release_repo, "tasks.parquet", repo_type="dataset", revision=revision))
    builds: dict[str, DockerBuildContext] = {}
    for row in pq_rows(path):
        task = TaskSpec.model_validate_json(row["task_spec"])
        for environment in (task.environment_requirements, task.grader.environment if task.grader else None):
            if environment is None or environment.docker_build is None:
                continue
            build = environment.docker_build
            digest = context_content_digest(build.model_dump(mode="json"))
            builds.setdefault(digest, build)
    if not builds:
        raise ValueError(f"No build context in {release_repo}@{revision[:12]} (a pinned image may already cover it)")
    return builds


def cohort_contexts(source_id: str, release_repo: str, revision: str, workdir: Path) -> list[CohortContext]:
    """Materialize and archive every distinct context the release declares."""
    contexts = []
    for index, (digest, build) in enumerate(declared_builds(release_repo, revision).items()):
        context_root = workdir / f"context-{index}"
        if context_root.exists():
            shutil.rmtree(context_root)
        source = materialize_docker_build(build, context_root)
        context = source.context
        archive = workdir / f"{slug(source_id)}-{index}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for member in sorted(context.rglob("*")):
                tar.add(member, arcname=member.relative_to(context).as_posix())
        archive_digest = file_sha256(StoragePath(str(archive)))
        files = tuple(
            member.relative_to(context).as_posix() for member in sorted(context.rglob("*")) if member.is_file()
        )
        dockerfile = next((name for name in files if name.lower() == "dockerfile"), None)
        if dockerfile is None:
            raise ValueError(f"The context carries no Dockerfile: {source_id} context {digest[:12]}")
        contexts.append(
            CohortContext(
                source_id=source_id,
                context_digest=digest,
                release_repo=release_repo,
                release_revision=revision,
                context_uri="",  # assigned by the caller after staging
                context_sha256=archive_digest,
                dockerfile=dockerfile,
                files=files,
            )
        )
        shutil.rmtree(context_root)
    return contexts


def slug(source_id: str) -> str:
    return source_id.partition(":")[2].replace("/", "-").replace("@", "-").lower()[:48].rstrip("-")


def pq_rows(path: Path) -> list[dict]:
    import pyarrow.parquet as pq  # noqa: PLC0415

    return pq.read_table(path, columns=["task_spec"]).to_pylist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, required=True, help="JSON list of {source_id, release_repo, release_revision}."
    )
    parser.add_argument("--workdir", type=Path, required=True, help="Local scratch for the contexts.")
    parser.add_argument("--context-root", required=True, help="The regional bucket root for the staged archives.")
    parser.add_argument("--output", type=Path, required=True, help="The context manifest to write.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    plan = json.loads(args.manifest.read_text())
    contexts = []
    for entry in plan:
        source_id = entry["source_id"]
        workdir = args.workdir / slug(source_id)
        workdir.mkdir(parents=True, exist_ok=True)
        staged = []
        for index, context in enumerate(
            cohort_contexts(source_id, entry["release_repo"], entry["release_revision"], workdir)
        ):
            uri = (
                f"{args.context_root.rstrip('/')}/{slug(source_id)}/{context.context_digest[:12]}-{index}/context.tar.gz"
            )
            archive_path = workdir / f"{slug(source_id)}-{index}.tar.gz"
            subprocess.run(
                ["uv", "run", "--no-sync", "fsutil", "cp", str(archive_path), uri],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            staged.append({**asdict(context), "context_uri": uri})
            LOGGER.info(
                "staged %s (context %s, %d files, sha256 %s)",
                uri,
                context.context_digest[:12],
                len(context.files),
                context.context_sha256[:12],
            )
        contexts.extend(staged)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(contexts, indent=2) + "\n")
    print(json.dumps({"staged": len(contexts), "sources": len(plan)}, indent=1))


if __name__ == "__main__":
    main()
