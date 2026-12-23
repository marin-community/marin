# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Marin/Atlas/Harbor corpora each Ricardo Stage 3 split targets, and their task identifiers.

The upstream dataset's card describes each split as synthetic training tasks targeting a benchmark,
not copies of the benchmark's evaluation items. This module loads the corpus task identifiers,
prompts, images and graders so the scan can measure whether any upstream task actually binds to one.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from typing import Any

from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath

log = logging.getLogger(__name__)

ATLAS_SWEBENCH_PRO = "s3://marin-us-east-02a/marin/scratch/atlas-manager/pending-burndown-2/storage/deduped/harbor-swebench-pro/e5a9b8037f8e/v2/tasks.parquet"
ATLAS_SWEBENCH_SCIENCE = "s3://marin-us-east-02a/marin/scratch/atlas-manager/pending-burndown-2/storage/deduped/harbor-swebench-science-pi-xhigh/85f8ae82ec03/v2/tasks.parquet"
ATLAS_TERMINAL_BENCH_2_0 = "s3://marin-us-east-02a/marin/scratch/atlas-manager/pending-burndown-2/storage/deduped/harbor-terminal-bench-2.0/78a5b7b2f455/v2/tasks.parquet"
ATLAS_SOURCES = {
    "swebench_pro": ("Harbor:swebench-pro", ATLAS_SWEBENCH_PRO),
    "swebench_science": ("Harbor:swebench-science-pi-xhigh", ATLAS_SWEBENCH_SCIENCE),
    "terminal_bench": ("Harbor:terminal-bench-2.0", ATLAS_TERMINAL_BENCH_2_0),
}

HARBOR_REGISTRY = "https://raw.githubusercontent.com/marin-community/harbor/38742b0f9f411c95e0c01468785cac7bb77c9894/registry.json"
SWEBENCH_SCIENCE_DATASET = "OpenMOSS-Team/SWE-bench-Science"
SWEBENCH_SCIENCE_REVISION = "997408298e8e4d09978b1120b95c4540d1a71bcb"
SWEBENCH_SCIENCE_MANIFEST = (
    f"https://huggingface.co/datasets/{SWEBENCH_SCIENCE_DATASET}/resolve/{SWEBENCH_SCIENCE_REVISION}/manifests/tasks.jsonl"
)
TERMINAL_BENCH_2_1_REPO = "harbor-framework/terminal-bench-2-1"
TERMINAL_BENCH_2_1_COMMIT = "c5ee500c185224c97cd6caff7866a990a0057f41"
TERMINAL_BENCH_SCIENCE_REPO = "harbor-framework/terminal-bench-science"
TERMINAL_BENCH_SCIENCE_COMMIT = "f81afac4f11048e77a15dfc8fb1dbfb897fea0ce"
DEEP_SWE_DATASET = "deep-swe-litecontainer"
DEEP_SWE_HARBOR_COMMIT = "2c2fbebdb78ce13705a1b9f40c60cd870ff75761"

HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
GITHUB_URL = re.compile(r"github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)")
OWNER_REPO = re.compile(r"([A-Za-z0-9_.-]+)__([A-Za-z0-9_.-]+)")
COMMIT_HEX = re.compile(r"\b[0-9a-f]{40}\b")
INSTANCE_PATH = re.compile(r"^instance_(?P<org>[^_]+)__(?P<rest>.+)$")


@dataclass(frozen=True)
class CorpusTask:
    """One task in a Marin/Atlas/Harbor corpus."""

    corpus: str
    task_spec_id: str
    prompt: str
    repo_keys: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    image: str | None = None
    image_digest: str | None = None
    grader: str | None = None
    upstream_metadata: dict[str, Any] | None = None


def _clean_prompt(text: str | None) -> str:
    return HTML_COMMENT.sub(" ", text or "").strip()


def _http_text(url: str, timeout: float = 30.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def _http_json(url: str, timeout: float = 60.0) -> Any:
    return json.loads(_http_text(url, timeout=timeout))


def _repo_keys_from_text(text: str) -> tuple[str, ...]:
    keys: set[str] = set()
    for owner, repo in GITHUB_URL.findall(text or ""):
        repo = repo.removesuffix(".git").strip(".,;:)'\"")
        keys.add(f"{owner}/{repo}".lower())
        keys.add(f"{owner}__{repo}".lower())
    for owner, repo in OWNER_REPO.findall(text or ""):
        keys.add(f"{owner}/{repo}".lower())
        keys.add(f"{owner}__{repo}".lower())
    return tuple(sorted(keys))


def _image_from_task_json(task_json: dict[str, Any]) -> tuple[str | None, str | None]:
    env = task_json.get("environment_requirements") or {}
    docker_image = env.get("docker_image")
    if docker_image:
        digest = None
        if "@sha256:" in str(docker_image):
            digest = "sha256:" + str(docker_image).rsplit("@sha256:", 1)[1]
        return str(docker_image), digest
    docker_build = env.get("docker_build")
    if isinstance(docker_build, dict):
        for resource in docker_build.get("files") or []:
            if resource.get("path") == "Dockerfile":
                inline = (resource.get("source") or {}).get("content_base64")
                if inline:
                    text = base64.b64decode(inline).decode("utf-8", "replace")
                    for match in re.finditer(r"FROM\s+(\S+)", text):
                        ref = match.group(1)
                        if "@sha256:" in ref:
                            return ref, "sha256:" + ref.rsplit("@sha256:", 1)[1]
                    first = re.search(r"FROM\s+(\S+)", text)
                    return (first.group(1) if first else None), None
    return None, None


def _parse_atlas_task(row: dict[str, Any], corpus: str) -> CorpusTask:
    task_json = row["task_json"]
    if isinstance(task_json, str):
        task_json = json.loads(task_json)
    labels = task_json.get("labels") or {}
    harbor_path = labels.get("harbor_path") or str(row["task_id"])
    prompt = _clean_prompt(row.get("prompt") or "")
    if not prompt:
        events = ((task_json.get("context") or {}).get("events") or [])
        if events:
            prompt = _clean_prompt(events[0].get("content") or "")
    image, digest = _image_from_task_json(task_json)
    grader = json.dumps(task_json.get("grader"), sort_keys=True) if task_json.get("grader") is not None else None
    repo_keys = set(_repo_keys_from_text(prompt))
    if corpus == "swebench_pro":
        match = INSTANCE_PATH.match(harbor_path)
        if match:
            org = match.group("org")
            rest = match.group("rest")
            repo = re.split(r"-(?:[0-9a-f]{40}|vnan|v[0-9a-f]+(?:-|$))", rest, maxsplit=1)[0]
            repo = repo.strip("-")
            if org and repo:
                repo_keys.add(f"{org}/{repo}".lower())
                repo_keys.add(f"{org}__{repo}".lower())
    if corpus == "swebench_science":
        manifest = row.get("_manifest") or {}
        repo_url = manifest.get("repository_url") or ""
        if repo_url:
            repo_keys.update(_repo_keys_from_text(repo_url))
    return CorpusTask(
        corpus=corpus,
        task_spec_id=harbor_path,
        prompt=prompt,
        repo_keys=tuple(sorted(repo_keys)),
        aliases=tuple(sorted({harbor_path, str(row["task_id"])})),
        image=image,
        image_digest=digest,
        grader=grader,
        upstream_metadata={
            "atlas_task_id": row["task_id"],
            "labels": labels,
            "manifest": row.get("_manifest"),
        },
    )


def _load_atlas_corpus(corpus: str, url: str) -> list[CorpusTask]:
    fs, _ = filesystem_for(url)
    with fs.open(url, "rb") as stream:
        import pyarrow.parquet as pq

        table = pq.read_table(stream, columns=["task_id", "prompt", "task_json"])
    rows = table.to_pylist()
    manifests: dict[str, dict[str, Any]] = {}
    if corpus == "swebench_science":
        for line in _http_text(SWEBENCH_SCIENCE_MANIFEST).splitlines():
            if line.strip():
                item = json.loads(line)
                manifests[str(item.get("task_path", "")).rsplit("/", 1)[-1]] = item
    tasks = []
    for row in rows:
        task_json = row["task_json"]
        if isinstance(task_json, str):
            task_json = json.loads(task_json)
        harbor_path = str((task_json.get("labels") or {}).get("harbor_path") or row["task_id"])
        if corpus == "swebench_science":
            row["_manifest"] = manifests.get(harbor_path, {})
        tasks.append(_parse_atlas_task(row, corpus))
    log.info("loaded %d tasks for %s", len(tasks), corpus)
    return tasks


def _github_instructions(repo: str, commit: str, root: str, suffix: str = "instruction.md") -> dict[str, str]:
    tree = _http_json(f"https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1")
    paths = sorted(
        entry["path"]
        for entry in tree.get("tree", [])
        if entry.get("type") == "blob"
        and entry["path"].startswith(f"{root}/")
        and entry["path"].endswith(f"/{suffix}")
    )
    tasks: dict[str, str] = {}
    for path in paths:
        task_name = path.split("/")[-2]
        tasks[task_name] = path

    def fetch(item: tuple[str, str]) -> tuple[str, str]:
        name, path = item
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"
        try:
            return name, _http_text(url, timeout=30.0)
        except Exception as error:  # noqa: BLE001
            log.warning("could not fetch %s: %s", url, error)
            return name, ""

    with ThreadPoolExecutor(max_workers=16) as pool:
        fetched = dict(pool.map(fetch, tasks.items()))
    return fetched


def _load_terminal_bench_2_1() -> list[CorpusTask]:
    instructions = _github_instructions(
        TERMINAL_BENCH_2_1_REPO, TERMINAL_BENCH_2_1_COMMIT, "tasks"
    )
    return [
        CorpusTask(
            corpus="Harbor:terminal-bench-2.1",
            task_spec_id="Harbor:terminal-bench-2.1/" + name,
            prompt=_clean_prompt(prompt),
            aliases=(name,),
        )
        for name, prompt in sorted(instructions.items())
    ]


def _load_terminal_bench_science() -> list[CorpusTask]:
    instructions = _github_instructions(
        TERMINAL_BENCH_SCIENCE_REPO, TERMINAL_BENCH_SCIENCE_COMMIT, "tasks"
    )
    return [
        CorpusTask(
            corpus="Harbor:terminal-bench-science",
            task_spec_id="Harbor:terminal-bench-science/" + name,
            prompt=_clean_prompt(prompt),
            aliases=(name,),
        )
        for name, prompt in sorted(instructions.items())
    ]


def _load_deep_swe() -> list[CorpusTask]:
    registry = _http_json(HARBOR_REGISTRY)
    dataset = next(
        entry for entry in registry if entry.get("name") == DEEP_SWE_DATASET and entry.get("version") == "1.1"
    )
    tasks = []
    for task in dataset["tasks"]:
        name = task["name"]
        path = task["path"]
        commit = task.get("git_commit_id") or DEEP_SWE_HARBOR_COMMIT
        url = f"https://raw.githubusercontent.com/penfever/harbor-datasets/{commit}/{path}/instruction.md"
        tasks.append((name, url))

    def fetch(item: tuple[str, str]) -> CorpusTask:
        name, url = item
        try:
            prompt = _http_text(url, timeout=30.0)
        except Exception as error:  # noqa: BLE001
            log.warning("could not fetch %s: %s", url, error)
            prompt = ""
        return CorpusTask(
            corpus="Harbor:deep-swe-litecontainer",
            task_spec_id="Harbor:deep-swe-litecontainer/" + name,
            prompt=_clean_prompt(prompt),
            repo_keys=_repo_keys_from_text(prompt),
            aliases=(name,),
        )

    with ThreadPoolExecutor(max_workers=16) as pool:
        return list(pool.map(fetch, tasks))


def load_corpora() -> dict[str, list[CorpusTask]]:
    """All corpus task records that can bind the Ricardo splits, keyed by split."""
    corpora: dict[str, list[CorpusTask]] = {}
    for split, (source_id, url) in ATLAS_SOURCES.items():
        corpora[source_id] = _load_atlas_corpus(split, url)
    corpora["Harbor:terminal-bench-2.1"] = _load_terminal_bench_2_1()
    corpora["Harbor:terminal-bench-science"] = _load_terminal_bench_science()
    corpora["Harbor:deep-swe-litecontainer"] = _load_deep_swe()
    return corpora
