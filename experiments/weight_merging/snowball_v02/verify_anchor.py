# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify the regional control snapshot against its pinned Hub object digests."""

import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import RepoFile, list_repo_tree
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import prefix_join

from experiments.weight_merging.snowball_v02.merge import ROOT, V02, wait_for_artifact

HUB_REPO = "open-athena/Marin-Snowball-67B-A2B-v0.2"
VERIFY_BUFFER = 32 * 1024 * 1024


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    configure_coreweave_s3()
    wait_for_artifact(f"{V02.path}/.cache_metadata.json")
    fs, root = filesystem_for(V02.path)
    entries = [
        entry for entry in list_repo_tree(HUB_REPO, revision=V02.revision, recursive=True) if isinstance(entry, RepoFile)
    ]
    expected_paths = {prefix_join(root, entry.path) for entry in entries} | {prefix_join(root, ".cache_metadata.json")}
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
    payload = {"model": HUB_REPO, "revision": V02.revision, "files": verified}
    audit_fs, audit_path = filesystem_for(f"{ROOT}/provenance/control.json")
    audit_fs.pipe_file(audit_path, json.dumps(payload, indent=2).encode())
    logging.info("Verified byte-identical control across %d Hub files", len(verified))


if __name__ == "__main__":
    main()
