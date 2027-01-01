# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Report how the pinned ProgramGym packages use their large build-context blobs."""

import os
import re
from collections import Counter

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

from huggingface_hub import HfApi, hf_hub_download

REPO = "ProgramGym/programgym-1648"
REVISION = "f5316a06083461745124f8e12b290b4733356402"

api = HfApi()
dockerfiles = [
    entry.path
    for entry in api.list_repo_tree(REPO, repo_type="dataset", revision=REVISION, recursive=True)
    if entry.path.endswith("/environment/Dockerfile")
]
print(f"DOCKERFILES {len(dockerfiles)}", flush=True)

keywords: Counter[str] = Counter()
references: Counter[str] = Counter()
samples: dict[str, str] = {}
for path in dockerfiles:
    local = hf_hub_download(REPO, path, repo_type="dataset", revision=REVISION, local_dir="/tmp/tree-probe")
    text = open(local, encoding="utf-8", errors="replace").read()
    for line in text.splitlines():
        stripped = line.strip()
        keyword = stripped.split(" ", 1)[0].upper() if stripped else ""
        if keyword in {"ADD", "COPY", "RUN"}:
            keywords[f"{keyword} {stripped[len(keyword):].strip()[:60]}"] += 1
        for artifact in (
            "programgym-go.tar.gz",
            "programgym-gcc13.tar.gz",
            "executable",
            "download.sh",
            "workspace.tar.gz",
        ):
            if artifact in stripped:
                references[f"{keyword} {artifact}"] += 1
    if len(samples) < 3 or "ADD" in text:
        samples.setdefault(path, text)

for key, count in keywords.most_common(20):
    print(f"KW {count} {key}", flush=True)
for key, count in references.most_common():
    print(f"REF {count} {key}", flush=True)
for path, text in list(samples.items())[:2]:
    print(f"=== {path} ===", flush=True)
    print(text[:2500], flush=True)

download = hf_hub_download(
    REPO,
    dockerfiles[0].replace("/environment/Dockerfile", "/environment/download.sh"),
    repo_type="dataset",
    revision=REVISION,
    local_dir="/tmp/tree-probe",
)
print("=== download.sh ===", flush=True)
print(open(download, encoding="utf-8", errors="replace").read()[:2500], flush=True)
print("ADD_LINES", sum(1 for key in keywords if key.startswith("ADD ")), flush=True)
print("BLOB_ADD", len(re.findall("programgym-go|programgym-gcc13|executable", " ".join(keywords))), flush=True)
