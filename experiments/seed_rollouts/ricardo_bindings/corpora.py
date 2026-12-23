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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

from experiments.seed_rollouts.ricardo_bindings.config import (
    CORPUS_DEEP_SWE,
    CORPUS_SWEBENCH_PRO,
    CORPUS_SWEBENCH_SCIENCE,
    CORPUS_TERMINAL_BENCH_2_0,
    CORPUS_TERMINAL_BENCH_2_1,
    CORPUS_TERMINAL_BENCH_SCIENCE,
)

log = logging.getLogger(__name__)

ATLAS_SWEBENCH_PRO = "s3://marin-us-east-02a/marin/scratch/atlas-manager/pending-burndown-2/storage/deduped/harbor-swebench-pro/e5a9b8037f8e/v2/tasks.parquet"
ATLAS_SWEBENCH_SCIENCE = "s3://marin-us-east-02a/marin/scratch/atlas-manager/pending-burndown-2/storage/deduped/harbor-swebench-science-pi-xhigh/85f8ae82ec03/v2/tasks.parquet"
ATLAS_TERMINAL_BENCH_2_0 = "s3://marin-us-east-02a/marin/scratch/atlas-manager/pending-burndown-2/storage/deduped/harbor-terminal-bench-2.0/78a5b7b2f455/v2/tasks.parquet"
ATLAS_SOURCES = {
    CORPUS_SWEBENCH_PRO: ("swebench_pro", ATLAS_SWEBENCH_PRO),
    CORPUS_SWEBENCH_SCIENCE: ("swebench_science", ATLAS_SWEBENCH_SCIENCE),
    CORPUS_TERMINAL_BENCH_2_0: ("terminal_bench", ATLAS_TERMINAL_BENCH_2_0),
}

HARBOR_REGISTRY = (
    "https://raw.githubusercontent.com/marin-community/harbor/38742b0f9f411c95e0c01468785cac7bb77c9894/registry.json"
)
SWEBENCH_SCIENCE_DATASET = "OpenMOSS-Team/SWE-bench-Science"
SWEBENCH_SCIENCE_REVISION = "997408298e8e4d09978b1120b95c4540d1a71bcb"
SWEBENCH_SCIENCE_MANIFEST = f"https://huggingface.co/datasets/{SWEBENCH_SCIENCE_DATASET}/resolve/{SWEBENCH_SCIENCE_REVISION}/manifests/tasks.jsonl"
TERMINAL_BENCH_2_1_REPO = "harbor-framework/terminal-bench-2-1"
TERMINAL_BENCH_2_1_COMMIT = "c5ee500c185224c97cd6caff7866a990a0057f41"
TERMINAL_BENCH_SCIENCE_REPO = "harbor-framework/terminal-bench-science"
TERMINAL_BENCH_SCIENCE_COMMIT = "f81afac4f11048e77a15dfc8fb1dbfb897fea0ce"
DEEP_SWE_DATASET = "deep-swe-litecontainer"
DEEP_SWE_HARBOR_COMMIT = "2c2fbebdb78ce13705a1b9f40c60cd870ff75761"

HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
GITHUB_URL = re.compile(r"github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)")
OWNER_REPO = re.compile(r"([A-Za-z0-9_.-]+)__([A-Za-z0-9_.-]+)")
INSTANCE_PATH = re.compile(r"^instance_(?P<org>[^_]+)__(?P<rest>.+)$")
INSTANCE_SUFFIX = re.compile(r"-(?:[0-9a-f]{40}|vnan|v[0-9a-f]+(?:-|$))")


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


def clean_prompt(text: str | None) -> str:
    return HTML_COMMENT.sub(" ", text or "").strip()


def repo_variants(owner: str, repo: str) -> frozenset[str]:
    repo = repo.removesuffix(".git").strip(".,;:)'\"")
    return frozenset({f"{owner}/{repo}".lower(), f"{owner}__{repo}".lower()})


def repo_keys_from_text(text: str) -> frozenset[str]:
    """Repository keys (``owner/repo`` and ``owner__repo``) named in text."""
    keys: set[str] = set()
    for owner, repo in GITHUB_URL.findall(text or ""):
        keys.update(repo_variants(owner, repo))
    for owner, repo in OWNER_REPO.findall(text or ""):
        keys.update(repo_variants(owner, repo))
    return frozenset(keys)


def _http_text(url: str, timeout: float = 30.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def _http_json(url: str, timeout: float = 60.0) -> Any:
    return json.loads(_http_text(url, timeout=timeout))


def _fetch_many(items: list[tuple[str, str]]) -> dict[str, str]:
    """Fetch named URLs concurrently and fail closed if any corpus file is unavailable."""

    def fetch(item: tuple[str, str]) -> tuple[str, str]:
        name, url = item
        try:
            return name, _http_text(url, timeout=30.0)
        except Exception as error:
            raise RuntimeError(f"failed to fetch corpus task {url}") from error

    with ThreadPoolExecutor(max_workers=16) as pool:
        return dict(pool.map(fetch, items))


def _decode_task_json(value: Any) -> dict[str, Any]:
    return json.loads(value) if isinstance(value, str) else value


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


def _atlas_repo_keys(source_key: str, harbor_path: str, manifest: dict[str, Any] | None) -> tuple[str, ...]:
    keys: set[str] = set()
    if source_key == "swebench_pro":
        match = INSTANCE_PATH.match(harbor_path)
        if match:
            org = match.group("org")
            rest = match.group("rest")
            repo = INSTANCE_SUFFIX.split(rest, maxsplit=1)[0].strip("-")
            if org and repo:
                keys.update(repo_variants(org, repo))
    elif source_key == "swebench_science" and manifest:
        keys.update(repo_keys_from_text(str(manifest.get("repository_url") or "")))
    return tuple(sorted(keys))


def _atlas_harbor_path(task_json: dict[str, Any], task_id: Any) -> str:
    return str((task_json.get("labels") or {}).get("harbor_path") or task_id)


def _parse_atlas_task(
    row: dict[str, Any],
    corpus: str,
    source_key: str,
    task_json: dict[str, Any],
    harbor_path: str,
    manifest: dict[str, Any] | None = None,
) -> CorpusTask:
    prompt = clean_prompt(row.get("prompt") or "")
    if not prompt:
        events = (task_json.get("context") or {}).get("events") or []
        if events:
            prompt = clean_prompt(events[0].get("content") or "")
    image, digest = _image_from_task_json(task_json)
    grader = json.dumps(task_json.get("grader"), sort_keys=True) if task_json.get("grader") is not None else None
    return CorpusTask(
        corpus=corpus,
        task_spec_id=harbor_path,
        prompt=prompt,
        repo_keys=_atlas_repo_keys(source_key, harbor_path, manifest),
        aliases=tuple(sorted({harbor_path, str(row["task_id"])})),
        image=image,
        image_digest=digest,
        grader=grader,
    )


def _load_atlas_corpus(corpus: str, url: str, source_key: str) -> list[CorpusTask]:
    fs, _ = filesystem_for(url)
    with fs.open(url, "rb") as stream:
        table = pq.read_table(stream, columns=["task_id", "prompt", "task_json"])
    manifests: dict[str, dict[str, Any]] = {}
    if source_key == "swebench_science":
        for line in _http_text(SWEBENCH_SCIENCE_MANIFEST).splitlines():
            if line.strip():
                item = json.loads(line)
                manifests[str(item.get("task_path", "")).rsplit("/", 1)[-1]] = item
    tasks = []
    for row in table.to_pylist():
        task_json = _decode_task_json(row["task_json"])
        harbor_path = _atlas_harbor_path(task_json, row["task_id"])
        tasks.append(_parse_atlas_task(row, corpus, source_key, task_json, harbor_path, manifests.get(harbor_path)))
    log.info("loaded %d tasks for %s", len(tasks), corpus)
    return tasks


def _github_instruction_paths(repo: str, commit: str, root: str) -> list[tuple[str, str]]:
    tree = _http_json(f"https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1")
    items = []
    for entry in sorted(tree.get("tree", []), key=lambda item: item.get("path", "")):
        path = entry["path"]
        if entry.get("type") == "blob" and path.startswith(f"{root}/") and path.endswith("/instruction.md"):
            name = path.split("/")[-2]
            items.append((name, f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"))
    return items


def _load_github_corpus(corpus: str, repo: str, commit: str) -> list[CorpusTask]:
    fetched = _fetch_many(_github_instruction_paths(repo, commit, "tasks"))
    return [
        CorpusTask(
            corpus=corpus,
            task_spec_id=f"{corpus}/{name}",
            prompt=clean_prompt(prompt),
            aliases=(name,),
        )
        for name, prompt in sorted(fetched.items())
    ]


def _load_deep_swe() -> list[CorpusTask]:
    registry = _http_json(HARBOR_REGISTRY)
    dataset = next(
        entry for entry in registry if entry.get("name") == DEEP_SWE_DATASET and entry.get("version") == "1.1"
    )
    items = []
    for task in dataset["tasks"]:
        commit = task.get("git_commit_id") or DEEP_SWE_HARBOR_COMMIT
        url = f"https://raw.githubusercontent.com/penfever/harbor-datasets/{commit}/{task['path']}/instruction.md"
        items.append((task["name"], url))
    fetched = _fetch_many(items)
    return [
        CorpusTask(
            corpus=CORPUS_DEEP_SWE,
            task_spec_id=f"{CORPUS_DEEP_SWE}/{name}",
            prompt=clean_prompt(prompt),
            repo_keys=tuple(sorted(repo_keys_from_text(prompt))),
            aliases=(name,),
        )
        for name, prompt in sorted(fetched.items())
    ]


def load_corpora() -> dict[str, list[CorpusTask]]:
    """All corpus task records that can bind the Ricardo splits, keyed by corpus source id."""
    corpora: dict[str, list[CorpusTask]] = {}
    for source_id, (source_key, url) in ATLAS_SOURCES.items():
        corpora[source_id] = _load_atlas_corpus(source_id, url, source_key)
    corpora[CORPUS_TERMINAL_BENCH_2_1] = _load_github_corpus(
        CORPUS_TERMINAL_BENCH_2_1, TERMINAL_BENCH_2_1_REPO, TERMINAL_BENCH_2_1_COMMIT
    )
    corpora[CORPUS_TERMINAL_BENCH_SCIENCE] = _load_github_corpus(
        CORPUS_TERMINAL_BENCH_SCIENCE, TERMINAL_BENCH_SCIENCE_REPO, TERMINAL_BENCH_SCIENCE_COMMIT
    )
    corpora[CORPUS_DEEP_SWE] = _load_deep_swe()
    return corpora
