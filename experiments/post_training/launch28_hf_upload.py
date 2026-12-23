# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish one completed RL policy export to a private Hugging Face model repository.

The RL exporter writes a verified ``policy`` directory in object storage (manifest with per-shard
SHA-256, index, config, generation config). This runner uploads it in bounded commits, adds the
model card and license, and then verifies the published repository. It streams one batch of shards
through local staging at a time so a 1 TB export needs tens of GB of disk, not terabytes.
"""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path, PurePosixPath

from huggingface_hub import CommitOperationAdd, HfApi, RepoFile
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret

MANIFEST_NAMES = ("manifest.json", "export-manifest.json", ".marinskyrl-model-manifest.json")
REQUIRED_CARD_TEXT = (
    "Research artifact. This model has not been properly tested or evaluated and is not necessarily secure. "
    "Use at your own risk in production settings."
)
REQUIRED_RESPONSIBLE_USE = (
    "We release our tools to the public with the intent that they are used safely, ethically, and responsibly. "
    "They are meant to contribute to the public's understanding of science, and aid in its advancement. "
    "By using this Marin model, you agree to comply with all applicable law."
)
LICENSE_MARKER = "OpenMDW License Agreement, version 1.1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def export_files(root: StoragePath) -> dict[str, int]:
    """Map every file in the export directory to its stored size."""
    prefix = str(root).rstrip("/") + "/"
    files: dict[str, int] = {}
    for directory, _, names in root.walk():
        for name in names:
            path = directory / name
            files[str(path)[len(prefix) :]] = path.size()
    return dict(sorted(files.items()))


def manifest_records(root: StoragePath) -> dict[str, tuple[int, str]]:
    """Map manifest-listed file paths to their expected size and SHA-256."""
    for name in MANIFEST_NAMES:
        candidate = root / name
        if candidate.exists():
            payload = json.loads(candidate.read_text())
            return {
                entry["path"]: (int(entry.get("size", 0)), entry.get("sha256", "")) for entry in payload.get("files", [])
            }
    return {}


def ensure_repository(api: HfApi, repo_id: str, revision: str) -> None:
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(repo_id).private:
        raise ValueError(f"{repo_id} is not private")
    if revision != "main":
        api.create_branch(repo_id=repo_id, branch=revision, repo_type="model", exist_ok=True)


def published_sizes(api: HfApi, repo_id: str, revision: str) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for entry in api.list_repo_tree(repo_id, revision=revision, repo_type="model", recursive=True):
        if isinstance(entry, RepoFile):
            sizes[entry.path] = entry.size or 0
    return sizes


def upload_files(
    api: HfApi,
    root: StoragePath,
    repo_id: str,
    revision: str,
    pending: list[str],
    expected: dict[str, tuple[int, str]],
    staging: Path,
    max_files_per_commit: int,
    min_commit_interval: float,
) -> int:
    """Stream one batch of files at a time into bounded commits; return the commit count."""
    commits = 0
    for start in range(0, len(pending), max_files_per_commit):
        batch = pending[start : start + max_files_per_commit]
        operations = []
        staged: list[Path] = []
        try:
            for offset, relative in enumerate(batch):
                local = staging / f"{start + offset:05d}-{PurePosixPath(relative).name}"
                with (root / relative).open("rb") as remote, local.open("wb") as target:
                    shutil.copyfileobj(remote, target, length=1 << 24)
                expected_sha = expected.get(relative, (0, ""))[1]
                if expected_sha:
                    actual = sha256_file(local)
                    if actual != expected_sha:
                        raise ValueError(f"sha256 mismatch for {relative}: {actual} != {expected_sha}")
                staged.append(local)
                operations.append(CommitOperationAdd(path_in_repo=relative, path_or_fileobj=str(local)))
            api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                revision=revision,
                operations=operations,
                commit_message=f"Upload policy export files {start + 1}-{start + len(batch)}",
            )
            commits += 1
            print(f"committed files {start + 1}-{start + len(batch)} of {len(pending)}", flush=True)
        finally:
            for local in staged:
                local.unlink(missing_ok=True)
        if start + max_files_per_commit < len(pending):
            time.sleep(min_commit_interval)
    return commits


def upload_text(api: HfApi, repo_id: str, revision: str, path: Path, destination: str) -> None:
    api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo=destination,
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        commit_message=f"Add {destination}",
    )


def verify(
    api: HfApi,
    repo_id: str,
    revision: str,
    expected_sizes: dict[str, int],
    manifest: dict[str, tuple[int, str]],
) -> dict:
    sizes = published_sizes(api, repo_id, revision)
    missing = [path for path in expected_sizes if path not in sizes]
    if missing:
        raise ValueError(f"missing published files: {missing[:5]} ({len(missing)} total)")
    wrong = [
        (path, sizes[path], size)
        for path, size in expected_sizes.items()
        if path not in ("README.md", "LICENSE") and sizes.get(path) != size
    ]
    if wrong:
        raise ValueError(f"published sizes differ from the export: {wrong[:5]}")
    card = Path(api.hf_hub_download(repo_id, "README.md", repo_type="model", revision=revision)).read_text()
    license_text = Path(api.hf_hub_download(repo_id, "LICENSE", repo_type="model", revision=revision)).read_text()
    if REQUIRED_CARD_TEXT not in card or REQUIRED_RESPONSIBLE_USE not in card:
        raise ValueError("published model card is missing required text")
    if "license: openmdw-1.1" not in card:
        raise ValueError("published model card is missing the OpenMDW 1.1 license metadata")
    if LICENSE_MARKER not in license_text:
        raise ValueError("published LICENSE is not the OpenMDW 1.1 text")
    generation = json.loads(
        Path(api.hf_hub_download(repo_id, "generation_config.json", repo_type="model", revision=revision)).read_text()
    )
    if generation.get("do_sample") is not True or float(generation.get("temperature", 0)) != 0.6:
        raise ValueError(f"unexpected generation config: {generation}")
    if float(generation.get("top_p", 0)) != 0.95:
        raise ValueError(f"unexpected generation config: {generation}")
    if 128009 not in (generation.get("eos_token_id") or []):
        raise ValueError(f"generation config eos list lacks 128009: {generation}")
    unverified = [path for path in expected_sizes if path not in manifest]
    return {
        "files": len(sizes),
        "card": True,
        "license": True,
        "private": True,
        "generation_config": generation,
        "files_without_manifest_hash": len(unverified),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-path", required=True, help="s3:// policy export directory")
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--card", required=True)
    parser.add_argument("--license-file", required=True, dest="license_file")
    parser.add_argument("--staging-dir", default="/tmp/hf-staging")
    parser.add_argument("--max-files-per-commit", type=int, default=8)
    parser.add_argument("--min-commit-interval", type=float, default=75.0)
    args = parser.parse_args()

    configure_coreweave_s3()
    api = HfApi(token=require_secret("HF_RESTRICTED_WRITE_TOKEN"))
    root = StoragePath(args.export_path)
    staging = Path(args.staging_dir)
    staging.mkdir(parents=True, exist_ok=True)

    files = export_files(root)
    manifest = manifest_records(root)
    print(f"export has {len(files)} files, manifest covers {len(manifest)}", flush=True)

    ensure_repository(api, args.repo_id, args.revision)
    already = published_sizes(api, args.repo_id, args.revision)
    pending = [path for path, size in files.items() if already.get(path) != size]
    print(f"{len(pending)} files to upload at {args.repo_id}@{args.revision}", flush=True)
    commits = upload_files(
        api,
        root,
        args.repo_id,
        args.revision,
        pending,
        manifest,
        staging,
        args.max_files_per_commit,
        args.min_commit_interval,
    )
    upload_text(api, args.repo_id, args.revision, Path(args.card), "README.md")
    upload_text(api, args.repo_id, args.revision, Path(args.license_file), "LICENSE")
    result = verify(api, args.repo_id, args.revision, {**files, "README.md": 0, "LICENSE": 0}, manifest)
    print(json.dumps({"repo_id": args.repo_id, "revision": args.revision, "commits": commits, **result}, indent=2))


if __name__ == "__main__":
    main()
