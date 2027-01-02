# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
import os, tarfile, tempfile
from huggingface_hub import hf_hub_download
from rigging.secrets import get_secret
os.environ["HF_TOKEN"] = get_secret("HF_TOKEN") or ""
path = hf_hub_download("nvidia/Nemotron-Terminal-Synthetic-Tasks", "skill_based/mixed/file_operations.tar.gz", repo_type="dataset", revision="7e53648e183cee7bcb0aed623cc91a121d37fa38", cache_dir=tempfile.mkdtemp())
dirs = []
with tarfile.open(path, "r:gz") as archive:
    for member in archive:
        rel = member.name.lstrip("./")
        if member.isfile() and rel.endswith("task.toml"):
            dirs.append(rel.rsplit("/", 1)[0])
target = dirs[158]
print("target", len(dirs), 158, target, flush=True)
with tarfile.open(path, "r:gz") as archive:
    for member in archive:
        rel = member.name.lstrip("./")
        if rel.startswith(target + "/") and rel.split("/")[-1] in ("Dockerfile", "task.toml", "test.sh"):
            print("====", rel, flush=True)
            print(archive.extractfile(member).read().decode(errors="replace")[:2500], flush=True)
        if rel.startswith(target + "/environment/files/"):
            print("FILE", rel, flush=True)
