# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build amd64 twins of the control rows' arm64 pinned images.

The 2026-12-02 scheduling ruling: the control children schedule on the x86 CPU
nodes (the production training holds the GB200 quota), so every child image
needs an amd64 manifest. Each control row pins an arm64 image whose
``docker_build`` context survives in the parent release's rows; this driver
stages that context, builds the amd64 twin with ``docker buildx``, pushes it
under the row's control tag, and records the ``arm64 digest -> amd64 digest``
mapping the control stage consumes. The stage refuses any child whose image
lacks an amd64 manifest.
"""

import argparse
import base64
import json
import subprocess
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.secrets import require_secret


def parent_row_build(repo: str, revision: str, task_id_prefix: str) -> dict:
    """The parent row's docker_build context for one control row's arm64 image."""
    local = hf_hub_download(
        repo, "tasks.parquet", revision=revision, repo_type="dataset", token=require_secret("HF_TOKEN")
    )
    for batch in pq.ParquetFile(local).iter_batches(batch_size=16):
        for row in batch.to_pylist():
            task = json.loads(row["task_spec"])
            if task["id"].startswith(task_id_prefix):
                build = task["environment_requirements"].get("docker_build")
                if build is None:
                    raise ValueError(f"Parent row {task['id']} carries no docker_build context")
                return build
    raise ValueError(f"The parent release carries no row matching {task_id_prefix!r}")


def stage_context(build: dict, directory: Path) -> None:
    """Write the build context's files to disk, preserving the pinned paths."""
    directory.mkdir(parents=True, exist_ok=True)
    for entry in build.get("files", []):
        target = directory / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base64.b64decode(entry["source"]["content_base64"]))
    if not (directory / "Dockerfile").exists():
        raise ValueError(f"The staged context lacks a Dockerfile: {sorted(p.name for p in directory.iterdir())}")


def build_and_push(context: Path, tag: str) -> str:
    """Build the context for linux/amd64, push it, and return the pushed digest."""
    result = subprocess.run(
        [
            "docker",
            "buildx",
            "build",
            "--platform",
            "linux/amd64",
            "--push",
            "-t",
            tag,
            str(context),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"buildx failed: {result.stderr[-2000:]}")
    inspect = subprocess.run(["docker", "buildx", "imagetools", "inspect", tag], capture_output=True, text=True)
    if inspect.returncode != 0:
        raise RuntimeError(f"imagetools inspect failed: {inspect.stderr[-2000:]}")
    for line in inspect.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "sha256:":
            return f"sha256:{parts[1].split()[0]}"
    raise ValueError(f"No digest in the inspect output:\n{inspect.stdout[:1000]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-repo", required=True)
    parser.add_argument("--parent-revision", required=True)
    parser.add_argument("--entries", required=True, help="JSON file: [{task_id_prefix, arm64_digest, tag}].")
    parser.add_argument("--output", required=True, help="The mapping document path: {arm64_digest: amd64_digest}.")
    args = parser.parse_args()

    entries = json.loads(Path(args.entries).read_text())
    mapping: dict[str, str] = {}
    workroot = Path("build") / "control-image-twins"
    workroot.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        task_id_prefix = entry["task_id_prefix"]
        arm64_digest = entry["arm64_digest"]
        tag = entry["tag"]
        context = workroot / task_id_prefix[:16]
        stage_context(parent_row_build(args.parent_repo, args.parent_revision, task_id_prefix), context)
        amd64_digest = build_and_push(context, tag)
        mapping[arm64_digest] = amd64_digest
        print(f"{task_id_prefix[:28]}: {arm64_digest[:20]} -> {tag} @ {amd64_digest[:20]}")
    Path(args.output).write_text(json.dumps(mapping, indent=2, sort_keys=True) + "\n")
    print(f"mapping written: {args.output}")


if __name__ == "__main__":
    main()
