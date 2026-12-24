# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build bindings_v4 for Ricardo Stage 3: recover trace task files and repo@commit environments.

Reads the rebound rows/classification from S3, streams the upstream trace parquet files, recovers
initial workspace files and input documents from the trace, resolves public repo commits, and writes
bindings_v4.parquet (all 9,947 rows, environment + grader + environment files) and its report.

    with-s3.sh uv run --no-sync python -m experiments.seed_rollouts.ricardo_bindings.build_v4
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import logging
import posixpath
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from fsspec import AbstractFileSystem
from huggingface_hub import hf_hub_download
from rigging.filesystem.buckets import filesystem_for

from experiments.seed_rollouts.ricardo_bindings.build_bindings import _extract_paper
from experiments.seed_rollouts.ricardo_bindings.environments import (
    SCIENCE_PACKAGES,
    deepswe_base_dockerfile,
    gdpval_sandbox_dockerfile,
    paperbench_base_dockerfile,
    tasksynth_base_dockerfile,
    tasksynth_sci_dockerfile,
)
from experiments.seed_rollouts.ricardo_bindings.recover_files import (
    calls_for_rows,
    modifying_call_index,
    recover_gdpval_inputs,
    recover_task_files,
)
from experiments.seed_rollouts.ricardo_bindings.scan_upstream import RICARDO_REPO, RICARDO_REVISION, _user_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ricardo-build-v4")

PREFIX = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
SCAN_DIR = f"{PREFIX}/ricardo_bindings"
RECLASSIFIED = f"{SCAN_DIR}/reclassified.parquet"
BINDINGS_V3 = f"{SCAN_DIR}/bindings_v3.parquet"
CLASSIFICATION = f"{SCAN_DIR}/classification.parquet"
BINDINGS_V4 = f"{SCAN_DIR}/bindings_v4.parquet"
REPORT_V4 = f"{SCAN_DIR}/bindings_v4_report.json"
COMMITS_V4 = f"{SCAN_DIR}/repo_commits_v4.json"
CACHE_PATH = Path(
    "/private/var/folders/3g/pksxg6gs6l91cs73d4c9pys00000gn/T/ricardo-bindings-samples/repo_commits_v4_cache.json"
)
BLOB_DIR = Path.home() / ".cache/huggingface/hub/datasets--ricdomolm--deepseek-synthetic/blobs"

# Dataset file name -> LFS blob sha256 (stable at RICARDO_REVISION).
SPLIT_FILES: dict[str, list[tuple[str, str]]] = {
    "terminal_bench": [
        (
            "data/terminal_bench/terminal_bench-00000.parquet",
            "7e1beb56655c53117136911ffa8b8fb90566849d761b76d7700e4568659d00fc",
        ),
        (
            "data/terminal_bench/terminal_bench-00001.parquet",
            "6e6a42cfb438ef171863e7660fb8c991f19ce0a073c986a06925c6f018ab5ba1",
        ),
    ],
    "tb_science_lite": [
        (
            "data/tb_science_lite/tb_science_lite-00000.parquet",
            "c7ae344f0f5683c93268a22909d9923cdecf1a02180334001ba2dc62475700f9",
        ),
        (
            "data/tb_science_lite/tb_science_lite-00001.parquet",
            "3737306444a78aa60c599a875588a0bbefd8390f6119d9938fbf282b5253175f",
        ),
    ],
    "gdpval": [
        ("data/gdpval/gdpval-00000.parquet", "191bb27576b3e59d8a9bb7f9b9247a76daf942daa282fc1f989cb9f6f2d86f78"),
        ("data/gdpval/gdpval-00001.parquet", "1d05d91d87773f864bcacf757285b70a0fafa3a2a80bfa8a545d958ddef41754"),
        ("data/gdpval/gdpval-00002.parquet", "94431487149f6f88d668a9422b86cdf15542ef9a91b20c20347769c6b427afba"),
        ("data/gdpval/gdpval-00003.parquet", "c87f383e7fcd6520505fcf13a7a6dc16a09f47201572dfd0fc4f6f9ad5dc4a61"),
    ],
    "swebench_science": [
        (
            "data/swebench_science/swebench_science-00000.parquet",
            "cc33c6c46a48d4f7cb23dd5b0a883ef17c04005dfa65553a5194706d558ccb42",
        ),
    ],
    "deepswe": [
        ("data/deepswe/deepswe-00000.parquet", "6697b8ad3b6f9f13c0e36385ac388a42196a4ad8d5991127249cc34c8a561f7c"),
        ("data/deepswe/deepswe-00001.parquet", "2be075e0a4b2f19cbd83d8d91435c5157399b324dc2c931156f20383852decdd"),
        ("data/deepswe/deepswe-00002.parquet", "436a2ef4f6a61a4950604bcaf9732a6aadde6934150aa6095ae4f315e1c50a79"),
    ],
    "paperbench": [
        ("data/paperbench/paperbench-00000.parquet", "c9a63f00a5909517bbbe7af0d2a941d9d6d9064002609da2e9b60566a2457b9a"),
        ("data/paperbench/paperbench-00001.parquet", "350b0221e079f1222a790a3ac9a9ed4d3330bb7e234111b407e4c5e44cb10aea"),
    ],
}


def _blob_path(filename: str, oid: str) -> Path:
    cached = BLOB_DIR / oid
    if cached.exists():
        return cached
    BLOB_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(RICARDO_REPO, filename, repo_type="dataset", revision=RICARDO_REVISION)
    path = Path(downloaded)
    if not cached.exists() and path.exists():
        cached.write_bytes(path.read_bytes())
    return cached if cached.exists() else path


def _load_cache() -> dict[str, Any]:
    if CACHE_PATH.exists():
        cached = json.loads(CACHE_PATH.read_text())
        return {k: v for k, v in cached.items() if v}
    return {}


def _save_cache(cache: dict[str, Any]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, indent=1, sort_keys=True))


def _gh_api(path: str, jq: str, cache: dict[str, Any], cache_key: str) -> str | None:
    if cache_key in cache:
        return cache[cache_key]
    for attempt in range(3):
        proc = subprocess.run(["gh", "api", path, "--jq", jq], capture_output=True, text=True, timeout=60)
        if proc.returncode == 0 and proc.stdout.strip():
            value = proc.stdout.strip().splitlines()[0]
            cache[cache_key] = value
            return value
        if proc.returncode != 0 and ("rate limit" in proc.stderr.lower() or "403" in proc.stderr):
            time.sleep(5 * (attempt + 1))
            continue
        break
    cache[cache_key] = None
    return None


def _resolve_commit(
    repo: str,
    kind: str,
    spec: str,
    cache: dict[str, Any],
) -> tuple[str | None, str]:
    """Resolve a repo commit via GitHub (PR base or short/full sha)."""
    if kind == "pr":
        sha = _gh_api(f"repos/{repo}/pulls/{spec}", ".base.sha", cache, f"pr:{repo}#{spec}")
        return sha, ("github_pr_base" if sha else "pr_lookup_failed")
    if kind == "full":
        return spec, "trace_full"
    if kind == "short":
        sha = _gh_api(f"repos/{repo}/commits/{spec}", ".sha", cache, f"sha:{repo}@{spec}")
        return sha, ("trace_short_resolved" if sha else "short_lookup_failed")
    if kind == "fallback":
        sha = _gh_api(f"repos/{repo}/commits?per_page=1", ".[0].sha", cache, f"head:{repo}")
        return sha, ("repo_head_fallback" if sha else "head_lookup_failed")
    raise ValueError(kind)


def _extract_deepswe_commit(calls: list[tuple[str, dict, str]]) -> tuple[str, str] | None:
    cutoff = modifying_call_index(calls)
    end = cutoff if cutoff is not None and cutoff > 0 else len(calls)
    for name, args, out in calls[:end]:
        if name != "bash":
            continue
        cmd = str(args.get("command") or "")
        if "git " not in cmd:
            continue
        if re.search(r"\bgit\s+log\b", cmd):
            m = re.search(r"(?m)^\s*commit\s+([0-9a-f]{40})\b", out)
            if m:
                return ("full", m.group(1))
            for line in out.splitlines():
                match = re.match(r"^\s*([0-9a-f]{7,40})\s+(?!\d)(\S.*)$", line)
                if not match:
                    continue
                if re.match(r"^\d+\s+-rw", line):
                    continue
                return ("full" if len(match.group(1)) == 40 else "short", match.group(1))
        if re.search(r"\bgit\s+(?:rev-parse|show|log)\b", cmd):
            m = re.search(r"\b([0-9a-f]{40})\b", out)
            if m:
                return ("full", m.group(1))
    return None


def _scan_split(
    fs: AbstractFileSystem,
    split: str,
    needed: set[str],
    mode: str,
    handler,
) -> None:
    cur_tid: str | None = None
    buf: list[dict[str, Any]] = []
    for filename, oid in SPLIT_FILES[split]:
        path = _blob_path(filename, oid)
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=128, columns=["task_id", "record_type", "trace_index", "messages"]):
            for row in batch.to_pylist():
                tid = str(row["task_id"])
                if tid != cur_tid:
                    if cur_tid is not None and cur_tid in needed:
                        handler(cur_tid, buf)
                    cur_tid = tid
                    buf = [row]
                else:
                    buf.append(row)
    if cur_tid is not None and cur_tid in needed:
        handler(cur_tid, buf)


def _environment_document(
    split: str,
    repo: str | None = None,
    commit: str | None = None,
) -> dict[str, Any]:
    if split == "terminal_bench":
        return {
            "type": "dockerfile",
            "image": "ubuntu:24.04",
            "dockerfile": tasksynth_base_dockerfile(),
            "working_directory": "/app",
        }
    if split == "tb_science_lite":
        return {
            "type": "dockerfile",
            "image": "ubuntu:24.04",
            "dockerfile": tasksynth_sci_dockerfile(),
            "working_directory": "/app",
        }
    if split == "paperbench":
        return {"type": "dockerfile", "image": "ubuntu:24.04", "dockerfile": paperbench_base_dockerfile()}
    if split == "gdpval":
        return {
            "type": "dockerfile",
            "image": "debian:trixie",
            "dockerfile": gdpval_sandbox_dockerfile(),
            "working_directory": "/home/user",
        }
    if split in ("deepswe", "swebench_pro", "swebench_science"):
        repo_dir = "/app/source" if split == "swebench_science" else "/app"
        dockerfile = deepswe_base_dockerfile().rstrip("\n")
        if split == "swebench_science":
            dockerfile += f"\nRUN python3 -m pip install --no-cache-dir --break-system-packages {SCIENCE_PACKAGES} six\n"
        if repo and commit:
            dockerfile += (
                f"\nRUN git init -q {repo_dir} && cd {repo_dir} "
                f"&& git remote add origin https://github.com/{repo}.git "
                f"&& git fetch -q --depth 1 origin {commit} && git checkout -q FETCH_HEAD "
                "&& git status --short\n"
            )
        doc: dict[str, Any] = {
            "type": "dockerfile",
            "image": "ubuntu:24.04",
            "dockerfile": dockerfile,
            "working_directory": "/app",
        }
        if split == "swebench_science":
            doc["working_directory"] = "/app"
            doc["environment_variables"] = {"PYTHONPATH": "/app/source:/app/source/src"}
        return doc
    raise KeyError(split)


def _first_repo(row: dict[str, Any]) -> str:
    repos = json.loads(row.get("REPO_KEYS_JSON") or "[]")
    return str(repos[0]) if repos else ""


def _normalize_output_paths(raw: str | None) -> str:
    if not raw:
        return "[]"
    try:
        values = json.loads(raw)
    except Exception:
        return "[]"
    out: list[str] = []
    for value in values if isinstance(values, list) else []:
        text = str(value).strip()
        if not text.startswith("/"):
            continue
        normalized = posixpath.normpath(text)
        if normalized not in out:
            out.append(normalized)
    return json.dumps(out)


def _repo_pr(item: tuple[str, str]) -> tuple[str, str]:
    upstream_id, repo = item
    match = re.search(r"-pr(\d+)$", upstream_id)
    if match:
        return repo, match.group(1)
    match = re.search(r"-(\d+)$", upstream_id)
    if match:
        return repo, match.group(1)
    return repo, ""


def _derive_repo_pr(split: str, upstream_id: str) -> tuple[str, str]:
    if split == "swebench_pro":
        uid = re.sub(r"__c$", "", upstream_id)
        if "__" in uid:
            org, rest = uid.split("__", 1)
            match = re.match(r"^(.*)-(\d+)$", rest)
            if match:
                return f"{org}/{match.group(1)}", match.group(2)
    if split == "swebench_science":
        if "__" in upstream_id:
            org, rest = upstream_id.split("__", 1)
            match = re.match(r"^(.*)-pr(\d+)$", rest)
            if match:
                base = re.sub(r"-[a-z]\d+$", "", match.group(1))
                return f"{org}/{base}", match.group(2)
    return "", ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-bindings", default=BINDINGS_V4)
    parser.add_argument("--report", default=REPORT_V4)
    args = parser.parse_args()
    fs, _ = filesystem_for(PREFIX)
    with fs.open(RECLASSIFIED, "rb") as stream:
        reclassified = pq.read_table(stream).to_pylist()
    with fs.open(BINDINGS_V3, "rb") as stream:
        v3 = {row["POOL_TASK_KEY"]: row for row in pq.read_table(stream).to_pylist()}
    with fs.open(CLASSIFICATION, "rb") as stream:
        classification = {row["POOL_TASK_KEY"]: row for row in pq.read_table(stream).to_pylist()}
    log.info("loaded reclassified=%d bindings_v3=%d classification=%d", len(reclassified), len(v3), len(classification))

    needed_by_split: dict[str, set[str]] = collections.defaultdict(set)
    for row in reclassified:
        needed_by_split[row["SPLIT"]].add(row["UPSTREAM_TASK_ID"])

    task_recovery: dict[str, dict[str, Any]] = collections.defaultdict(dict)
    deepswe_commits_raw: dict[str, tuple[str, str]] = {}

    for split in ("terminal_bench", "tb_science_lite", "gdpval", "swebench_science", "deepswe", "paperbench"):
        needed = needed_by_split[split]
        log.info("scanning %s for %d upstream tasks", split, len(needed))
        count = 0

        def handler(tid: str, rows: list[dict[str, Any]], _split: str = split) -> None:
            nonlocal count
            count += 1
            calls = calls_for_rows(rows)
            if _split == "gdpval":
                task_text = ""
                for row in rows:
                    if row.get("record_type") == "trace":
                        task_text = _user_text(row.get("messages") or [])
                        if task_text:
                            break
                if not task_text:
                    task_text = _user_text(rows[0].get("messages") or [])
                files, stats = recover_gdpval_inputs(calls, task_text)
                task_recovery[_split][tid] = {"files": files, "stats": stats, "kind": "gdpval_docs"}
            elif _split == "deepswe":
                task_recovery[_split][tid] = {"files": {}, "stats": {}, "kind": "repo"}
                raw = _extract_deepswe_commit(calls)
                if raw:
                    deepswe_commits_raw[tid] = raw
            elif _split == "paperbench":
                _kept, files = recover_task_files(calls, _split, default_cwd="/home/paper")
                if "/home/paper/paper.md" not in files:
                    try:
                        files = _extract_paper(rows)
                    except Exception:
                        pass
                task_recovery[_split][tid] = {
                    "files": files,
                    "stats": {p: len(v) for p, v in files.items()},
                    "kind": "paper_files",
                }
            else:
                _kept, files = recover_task_files(calls, _split)
                task_recovery[_split][tid] = {
                    "files": files,
                    "stats": {p: len(v) for p, v in files.items()},
                    "kind": "trace_files",
                }

        _scan_split(fs, split, needed, "recover", handler)
        log.info("%s: recovered %d/%d unique task ids", split, count, len(needed))

    cache = _load_cache()
    commit_map: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)

    # swebench_pro and swebench_science: PR base commit per upstream task id
    pr_jobs: list[tuple[str, str, str, str]] = []
    for split in ("swebench_pro", "swebench_science"):
        seen: dict[str, str] = {}
        for row in reclassified:
            if row["SPLIT"] != split:
                continue
            uid = row["UPSTREAM_TASK_ID"]
            if uid in seen:
                continue
            repo = _first_repo(row)
            if repo:
                seen[uid] = repo
        for uid, repo in seen.items():
            derived_repo, derived_pr = _derive_repo_pr(split, uid)
            if derived_repo and derived_pr:
                repo2, pr = derived_repo, derived_pr
            else:
                repo2, pr = _repo_pr((uid, repo))
            pr_jobs.append((split, uid, repo2, pr))
    log.info("resolving %d PR base commits via gh api", len(pr_jobs))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(_resolve_commit, repo, "pr" if pr else "fallback", pr or "1", cache): (split, uid, repo)
            for split, uid, repo, pr in pr_jobs
        }
        for future in concurrent.futures.as_completed(futures):
            split, uid, repo = futures[future]
            sha, source = future.result()
            commit_map[split][uid] = {"repo": repo, "commit": sha, "source": source}
    _save_cache(cache)

    # deepswe: targeted trace hash, classifier full hash, or repository head fallback
    resolve_jobs: list[tuple[str, str, str, str]] = []
    for row in reclassified:
        if row["SPLIT"] != "deepswe":
            continue
        uid = row["UPSTREAM_TASK_ID"]
        if uid in commit_map["deepswe"]:
            continue
        repo = _first_repo(row)
        if not repo:
            continue
        if uid in deepswe_commits_raw:
            kind, spec = deepswe_commits_raw[uid]
        else:
            hashes = json.loads(classification.get(row["POOL_TASK_KEY"], {}).get("COMMIT_HASHES_JSON") or "[]")
            full = [h for h in hashes if isinstance(h, str) and re.fullmatch(r"[0-9a-f]{40}", h) and set(h) != {"0"}]
            if full:
                kind, spec = "full", full[0]
            else:
                kind, spec = "fallback", ""
        resolve_jobs.append((uid, repo, kind, spec))
    log.info("resolving %d deepswe commits", len(resolve_jobs))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(_resolve_commit, repo, kind, spec, cache): (uid, repo, kind)
            for uid, repo, kind, spec in resolve_jobs
        }
        for future in concurrent.futures.as_completed(futures):
            uid, repo, kind = futures[future]
            sha, source = future.result()
            if not sha and kind == "short":
                sha, source = _resolve_commit(repo, "fallback", "", cache)
            commit_map["deepswe"][uid] = {"repo": repo, "commit": sha, "source": source}
    _save_cache(cache)

    # Build bindings_v4 rows for all 9,947 rows.
    rows_out: list[dict[str, Any]] = []
    for row in reclassified:
        key = row["POOL_TASK_KEY"]
        split = row["SPLIT"]
        uid = row["UPSTREAM_TASK_ID"]
        v3_row = v3.get(key, {})
        cls_row = classification.get(key, {})
        recovery = task_recovery.get(split, {}).get(uid)
        files: dict[str, str] = recovery["files"] if recovery else {}
        repo = _first_repo(row)
        commit_info = commit_map.get(split, {}).get(uid, {})
        commit = commit_info.get("commit") if isinstance(commit_info, dict) else None
        environment = _environment_document(
            split,
            repo=repo if split in ("deepswe", "swebench_pro", "swebench_science") else None,
            commit=commit if split in ("deepswe", "swebench_pro", "swebench_science") else None,
        )
        row_class = "AGENTIC-RUNNABLE"
        output_paths = _normalize_output_paths(cls_row.get("OUTPUT_PATHS_JSON"))
        if split == "gdpval" and output_paths == "[]":
            output_paths = json.dumps(["/home/user/outputs"])
        rows_out.append(
            {
                "POOL_TASK_KEY": key,
                "POOL_TASK_ID": cls_row.get("POOL_TASK_ID") or key,
                "SPLIT": split,
                "UPSTREAM_TASK_ID": uid,
                "OLD_CLASS": row["OLD_CLASS"],
                "V3_CLASS": row["NEW_CLASS"],
                "NEW_CLASS": row_class,
                "ROW_CLASS": row_class,
                "NEW_ENV_GROUP": row["NEW_ENV_GROUP"],
                "NEW_ASSET_KIND": row.get("NEW_ASSET_KIND"),
                "NEW_ASSET_DESCRIPTION": row.get("NEW_ASSET_DESCRIPTION"),
                "NEW_ASSET_FETCHABLE": row.get("NEW_ASSET_FETCHABLE"),
                "NEW_ASSET_SOURCE": row.get("NEW_ASSET_SOURCE"),
                "REASON": row.get("REASON"),
                "ENV_IMAGE": row.get("ENV_IMAGE"),
                "ENV_SOURCE": row.get("ENV_SOURCE"),
                "ENV_WORKSPACE": row.get("ENV_WORKSPACE"),
                "ENV_SETUP": row.get("ENV_SETUP"),
                "ENV_TASK_PACKAGE_SOURCE": row.get("ENV_TASK_PACKAGE_SOURCE"),
                "ENV_HARDWARE": row.get("ENV_HARDWARE"),
                "REPO_KEYS_JSON": row.get("REPO_KEYS_JSON"),
                "GIT_COMMIT_TRACE": row.get("GIT_COMMIT_TRACE"),
                "FIRST_TOOL_CALLS_JSON": row.get("FIRST_TOOL_CALLS_JSON"),
                "CLIENT_GRADER": row.get("CLIENT_GRADER"),
                "CLIENT_UNGRADEABLE_REASON": row.get("CLIENT_UNGRADEABLE_REASON"),
                "OUTPUT_PATHS_JSON": output_paths,
                "ANSWER_TYPE": "text",
                "FINAL_ANSWER_CHARS": row.get("FINAL_ANSWER_CHARS"),
                "ENVIRONMENT": json.dumps(environment, sort_keys=True),
                "ENVIRONMENT_FILES": json.dumps(files, sort_keys=True) if files else "{}",
                "GRADER": v3_row.get("GRADER") or row.get("CLIENT_GRADER"),
                "UNGRADEABLE_REASON": v3_row.get("UNGRADEABLE_REASON") or row.get("CLIENT_UNGRADEABLE_REASON"),
                "REPO_COMMIT": commit,
                "REPO_COMMIT_SOURCE": commit_info.get("source") if isinstance(commit_info, dict) else None,
                "RECOVERY_KIND": recovery.get("kind") if recovery else None,
                "RECOVERED_FILE_COUNT": len(files),
                "RECOVERED_BYTES": sum(len(v) for v in files.values()),
            }
        )

    table = pa.Table.from_pylist(rows_out)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    payload = sink.getvalue().to_pybytes()
    with fs.open(args.out_bindings, "wb") as stream:
        stream.write(payload)
    log.info("wrote %s rows=%d bytes=%d", args.out_bindings, len(rows_out), len(payload))

    with fs.open(COMMITS_V4, "wb") as stream:
        stream.write(json.dumps(commit_map, indent=1, sort_keys=True).encode("utf-8"))

    report: dict[str, Any] = {
        "bindings": args.out_bindings,
        "rows": len(rows_out),
        "classes": dict(sorted(collections.Counter(r["ROW_CLASS"] for r in rows_out).items())),
        "splits": {},
        "commits": COMMITS_V4,
    }
    for split in sorted({r["SPLIT"] for r in rows_out}):
        sr = [r for r in rows_out if r["SPLIT"] == split]
        commits = commit_map.get(split, {})
        report["splits"][split] = {
            "rows": len(sr),
            "v3_classes": dict(sorted(collections.Counter(r["V3_CLASS"] for r in sr).items())),
            "row_class": dict(sorted(collections.Counter(r["ROW_CLASS"] for r in sr).items())),
            "recovered_rows": sum(1 for r in sr if r["RECOVERED_FILE_COUNT"]),
            "recovered_files": sum(r["RECOVERED_FILE_COUNT"] for r in sr),
            "recovered_bytes": sum(r["RECOVERED_BYTES"] for r in sr),
            "needs_rows": sum(1 for r in sr if r["V3_CLASS"] == "AGENTIC-NEEDS-ASSET"),
            "needs_rows_with_files": sum(
                1 for r in sr if r["V3_CLASS"] == "AGENTIC-NEEDS-ASSET" and r["RECOVERED_FILE_COUNT"]
            ),
            "needs_rows_zero_files": sum(
                1 for r in sr if r["V3_CLASS"] == "AGENTIC-NEEDS-ASSET" and not r["RECOVERED_FILE_COUNT"]
            ),
            "commits_resolved": sum(1 for c in commits.values() if isinstance(c, dict) and c.get("commit")),
            "commit_sources": dict(
                sorted(collections.Counter(c.get("source") for c in commits.values() if isinstance(c, dict)).items())
            ),
            "examples": [
                {
                    "pool_task_key": r["POOL_TASK_KEY"],
                    "upstream_task_id": r["UPSTREAM_TASK_ID"],
                    "files": r["RECOVERED_FILE_COUNT"],
                    "bytes": r["RECOVERED_BYTES"],
                    "commit": r["REPO_COMMIT"],
                }
                for r in sr[:5]
            ],
        }
    with fs.open(args.report, "wb") as stream:
        stream.write(json.dumps(report, indent=1, sort_keys=True).encode("utf-8"))
    log.info("report written %s", args.report)
    log.info("classes %s", report["classes"])
    for split, info in report["splits"].items():
        log.info(
            "%s rows=%d recovered_rows=%d files=%d commits=%d",
            split,
            info["rows"],
            info["recovered_rows"],
            info["recovered_files"],
            info["commits_resolved"],
        )


if __name__ == "__main__":
    main()
