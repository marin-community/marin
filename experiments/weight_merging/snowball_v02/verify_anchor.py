# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify the regional control snapshot against its pinned Hub object digests."""

import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import RepoFile, list_repo_tree
from levanter.model_cache import DEFAULT_COMPLETE_MARKER
from marin.evaluation.model_config import load_model_config
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.weight_merging.snowball_v02.merge import ROOT, V02, wait_for_artifact

VERIFY_BUFFER = 32 * 1024 * 1024


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    configure_coreweave_s3()
    config = load_model_config(Path(__file__).with_name("serve.yaml"))
    if config.revision != V02.revision:
        raise ValueError("Serving config and control staging revisions differ")
    wait_for_artifact(prefix_join(V02.path, DEFAULT_COMPLETE_MARKER))
    fs, root = filesystem_for(V02.path)
    entries = [
        entry
        for entry in list_repo_tree(config.location, revision=V02.revision, recursive=True)
        if isinstance(entry, RepoFile)
    ]
    expected_paths = {prefix_join(root, entry.path) for entry in entries} | {prefix_join(root, DEFAULT_COMPLETE_MARKER)}
    if not entries or set(fs.find(root)) != expected_paths:
        raise ValueError("Regional control does not contain the pinned Hub snapshot inventory")

    def verify(entry: RepoFile) -> tuple[str, dict]:
        path = prefix_join(root, entry.path)
        if entry.lfs is not None:
            expected = entry.lfs.sha256
            observed = hashlib.sha256()
            algorithm = "sha256"
        else:
            expected = entry.blob_id
            observed = hashlib.sha1(usedforsecurity=False)
            observed.update(f"blob {entry.size}\0".encode())
            algorithm = "git-blob-sha1"
        with fs.open(path, "rb", block_size=VERIFY_BUFFER, cache_type="none") as stream:
            while chunk := stream.read(VERIFY_BUFFER):
                observed.update(chunk)
        if observed.hexdigest() != expected:
            raise ValueError(f"Pinned Hub digest mismatch for {entry.path}")
        return entry.path, {"algorithm": algorithm, "digest": expected, "bytes": entry.size}

    with ThreadPoolExecutor(8) as executor:
        verified = dict(executor.map(verify, entries))
    payload = {"model": config.location, "revision": V02.revision, "files": verified}
    StoragePath(prefix_join(ROOT, "provenance/control.json")).write_text(json.dumps(payload, indent=2))
    logging.info("Verified byte-identical control across %d Hub files", len(verified))


if __name__ == "__main__":
    main()
