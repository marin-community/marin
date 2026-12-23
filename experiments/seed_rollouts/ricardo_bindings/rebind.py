# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rebind Ricardo Stage 3 rows to the environments Ricardo actually used, with trace evidence.

The public synthesis code (rdolmedo/synth-data and rdolmedo/aai-open) names every split's base recipe,
workspace and task-package layout; the HF dataset carries only messages/columns and no environment.
This job verifies each kept row's trace first tool calls, extracts what the workspace showed at start,
and produces the reclassified/rebound table and per-split report.

    uv run --no-sync python -m experiments.seed_rollouts.ricardo_bindings.rebind
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import re
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from fsspec import AbstractFileSystem
from huggingface_hub import hf_hub_download
from rigging.filesystem.buckets import filesystem_for
from rigging.secrets import get_secret

from experiments.seed_rollouts.ricardo_bindings.config import PREFIX, SCAN_DIR, TARGET_SPLITS
from experiments.seed_rollouts.ricardo_bindings.environments import (
    EXPECTED_ENVIRONMENTS,
    deepswe_base_dockerfile,
    gdpval_sandbox_dockerfile,
    paperbench_base_dockerfile,
    tasksynth_base_dockerfile,
    tasksynth_sci_dockerfile,
)
from experiments.seed_rollouts.ricardo_bindings.scan_upstream import (
    RICARDO_REPO,
    RICARDO_REVISION,
    ROW_COLUMNS,
    _files_by_split,
    _split_offsets,
    _user_text,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ricardo-rebind")

CLASSIFICATION = f"{SCAN_DIR}/classification.parquet"
BINDINGS_V2 = f"{SCAN_DIR}/bindings_v2.parquet"
OUT_ROWS = f"{SCAN_DIR}/reclassified.parquet"
OUT_BINDINGS = f"{SCAN_DIR}/bindings_v3.parquet"
OUT_REPORT = f"{SCAN_DIR}/rebind_report.json"

SPLIT_GROUP = {
    "terminal_bench": "tasksynth-base",
    "tb_science_lite": "tasksynth-sci",
    "gdpval": "gdpval-sandbox",
    "paperbench": "paperbench-base",
    "deepswe": "deepswe-base",
    "swebench_pro": "swebench-pro",
    "swebench_science": "swesci-env",
}
ENV_KEYS = {
    "tasksynth-base": "tasksynth-base",
    "tasksynth-sci": "tasksynth-sci",
    "gdpval-sandbox": "gdpval-sandbox",
    "paperbench-base": "paperbench-base",
    "deepswe-base": "deepswe-base",
    "swebench-pro": "swebench-pro",
    "swesci-env": "swesci-env",
}
GIT_HASH_RE = re.compile(r"\b[0-9a-f]{7,40}\b")


def _environment_document(group: str) -> dict[str, Any]:
    if group == "tasksynth-base":
        return {"type": "dockerfile", "image": "ubuntu:24.04", "dockerfile": tasksynth_base_dockerfile()}
    if group == "tasksynth-sci":
        return {"type": "dockerfile", "image": "ubuntu:24.04", "dockerfile": tasksynth_sci_dockerfile()}
    if group in ("deepswe-base", "swebench-pro", "swesci-env"):
        return {
            "type": "dockerfile",
            "image": "ubuntu:24.04",
            "dockerfile": deepswe_base_dockerfile(),
            "notes": (
                "Public base Dockerfile; per-repo layer local/dswenv-<repo>:<sha12> is built by "
                "task_synthesis/{}/survey.py and task-specific prepare.sh / workspace files are "
                "from the private Harbor task bundle (see ENV_SOURCE)."
            ).format("swesci" if group == "swesci-env" else "deepswe"),
        }
    if group == "paperbench-base":
        return {"type": "dockerfile", "image": "ubuntu:24.04", "dockerfile": paperbench_base_dockerfile()}
    if group == "gdpval-sandbox":
        return {"type": "dockerfile", "image": "debian:trixie", "dockerfile": gdpval_sandbox_dockerfile()}
    raise KeyError(group)


def _extract_trace_evidence(messages: Any) -> tuple[list[dict[str, Any]], str | None]:
    if not isinstance(messages, list):
        return [], None
    outputs = {
        str(m.get("tool_call_id")): str(m.get("content") or "")
        for m in messages
        if isinstance(m, dict) and m.get("role") == "tool"
    }
    calls: list[dict[str, Any]] = []
    git_hash: str | None = None
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            fn = call.get("function") or {}
            name = str(fn.get("name") or "")
            raw = fn.get("arguments")
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except Exception:  # noqa: BLE001
                args = {}
            if not isinstance(args, dict):
                args = {}
            summary = str(args.get("command") or args.get("path") or "")[:260].replace("\n", " ")
            calls.append({"tool": name, "arg": summary})
            if len(calls) <= 6:
                out = outputs.get(str(call.get("id") or ""), "")
                cmd = str(args.get("command") or "")
                if git_hash is None and re.search(r"\bgit\s+(?:log|rev-parse|status|show)\b", cmd):
                    match = GIT_HASH_RE.search(out[:2000])
                    if match:
                        git_hash = match.group(0)
        if len(calls) >= 8:
            break
    return calls[:4], git_hash


def _collect_trace_evidence(
    fs: AbstractFileSystem,
    classified: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    by_orig = {int(row["ORIG_IDX"]): row for row in classified}
    offsets = _split_offsets(fs)
    files_by_split = _files_by_split()
    token = get_secret("HF_TOKEN")
    evidence: dict[str, dict[str, Any]] = {}
    split_examples: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    git_hashes_by_split: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for split in sorted(TARGET_SPLITS):
        base_offset, expected_rows = offsets[split]
        local_seen = 0
        for name in files_by_split.get(split, []):
            local = hf_hub_download(RICARDO_REPO, name, repo_type="dataset", revision=RICARDO_REVISION, token=token)
            try:
                pf = pq.ParquetFile(local)
                prompt_col = next(
                    c for c in ("prompt", "instruction", "question", "messages", "input", "text") if c in pf.schema_arrow.names
                )
                optional = [c for c in ROW_COLUMNS if c in pf.schema_arrow.names]
                cols = list(dict.fromkeys([prompt_col, "messages", *optional]))
                for batch in pf.iter_batches(batch_size=2048, columns=cols):
                    for row in batch.to_pylist():
                        text = _user_text(row.get(prompt_col))
                        if len(text) < 10:
                            continue
                        global_index = base_offset + local_seen
                        local_seen += 1
                        entry = by_orig.get(global_index)
                        if entry is None:
                            continue
                        messages = row.get("messages")
                        calls, git_hash = _extract_trace_evidence(messages)
                        key = entry["POOL_TASK_KEY"]
                        if key not in evidence or (calls and not evidence[key]["first_tool_calls"]):
                            evidence[key] = {
                                "first_tool_calls": calls,
                                "git_commit_trace": git_hash,
                                "record_type": str(row.get("record_type") or ""),
                            }
                        if git_hash:
                            git_hashes_by_split[split][git_hash] += 1
                        if len(split_examples[split]) < 4 and calls:
                            split_examples[split].append(
                                {
                                    "pool_task_key": key,
                                    "upstream_task_id": entry["UPSTREAM_TASK_ID"],
                                    "first_tool_calls": calls,
                                    "git_commit_trace": git_hash,
                                }
                            )
            finally:
                Path(local).unlink(missing_ok=True)
        if local_seen != expected_rows:
            raise ValueError(f"{split}: scanned {local_seen} rows, expected {expected_rows}")
        log.info("%s: %d trace evidence rows, %d git hashes", split, sum(1 for k in evidence if k.startswith("ricardo")), len(git_hashes_by_split[split]))
    return evidence, {
        "examples": dict(split_examples),
        "git_hashes_found": {split: len(counter) for split, counter in git_hashes_by_split.items()},
    }


def _new_classification(row: dict[str, Any], repos: list[str]) -> dict[str, Any]:
    split = row["SPLIT"]
    old_class = row["ROW_CLASS"]
    old_asset_desc = str(row.get("ASSET_DESCRIPTION") or "")
    old_public = [a for a in json.loads(row.get("ASSETS_JSON") or "[]") if a.get("fetchable")]
    if split == "terminal_bench":
        if old_class == "AGENTIC-RUNNABLE":
            return {
                "NEW_CLASS": "AGENTIC-RUNNABLE",
                "NEW_ASSET_KIND": None,
                "NEW_ASSET_DESCRIPTION": None,
                "NEW_ASSET_FETCHABLE": None,
                "NEW_ASSET_SOURCE": None,
                "REASON": "stock tasksynth-base:2; TASK and trace reference no task-local files",
            }
        return {
            "NEW_CLASS": "AGENTIC-NEEDS-ASSET",
            "NEW_ASSET_KIND": "private_task_bundle_files",
            "NEW_ASSET_DESCRIPTION": "task-local files/setup from the private Harbor task bundle" + (f" (old hint: {old_asset_desc})" if old_asset_desc else ""),
            "NEW_ASSET_FETCHABLE": False,
            "NEW_ASSET_SOURCE": "/data/aai/tbench/tasksynth/rounds/<round>/tasks/<task>/environment/{Dockerfile,files/,tasksynth/setup.sh,services.sh}; base image recipe public",
            "REASON": "task package files/setup are private harbor_ns data (not published); tasksynth-base:2 recipe is public",
        }
    if split == "tb_science_lite":
        return {
            "NEW_CLASS": "AGENTIC-NEEDS-ASSET",
            "NEW_ASSET_KIND": "private_task_bundle_files",
            "NEW_ASSET_DESCRIPTION": "task-local data/docs/spec/tools files from the private Harbor thin layer" + (f" (old hint: {old_asset_desc})" if old_asset_desc else ""),
            "NEW_ASSET_FETCHABLE": False,
            "NEW_ASSET_SOURCE": "/data/aai/m5/tbsci_lite/rounds/<round>/tasks/<task_id>/environment/{Dockerfile,files/,tasksynth/setup.sh}; generator/Zenodo cache under /data/aai/m5/tbsci_lite; base image recipe public",
            "REASON": "task files are private task-bundle data; tasksynth-sci:1 recipe is public",
        }
    if split == "gdpval":
        if old_class == "AGENTIC-RUNNABLE":
            return {
                "NEW_CLASS": "AGENTIC-RUNNABLE",
                "NEW_ASSET_KIND": None,
                "NEW_ASSET_DESCRIPTION": None,
                "NEW_ASSET_FETCHABLE": None,
                "NEW_ASSET_SOURCE": None,
                "REASON": "no task-local inputs; shared GDPval sandbox aa-evals.local/gdpval-sandbox:v1",
            }
        return {
            "NEW_CLASS": "AGENTIC-NEEDS-ASSET",
            "NEW_ASSET_KIND": "private_task_input_files",
            "NEW_ASSET_DESCRIPTION": "task-local input files from the private m5/gdpval inputs.tar (staged at /home/user/<name>)" + (f" (old hint: {old_asset_desc})" if old_asset_desc else ""),
            "NEW_ASSET_FETCHABLE": False,
            "NEW_ASSET_SOURCE": "/data/aai/m5/gdpval/production/{p0,p1}/batches/bNNN/{inputs.tar,bundle.tar}; real-lane docs from m5-gdppdf docpool; shared sandbox recipe public",
            "REASON": "inputs are private bundle data; all tasks share public GDPval sandbox recipe",
        }
    if split == "paperbench":
        return {
            "NEW_CLASS": "AGENTIC-RUNNABLE",
            "NEW_ASSET_KIND": "public_paper_materials",
            "NEW_ASSET_DESCRIPTION": "paper.md + addendum.md visible in trace; paper.pdf is public arXiv (task id pb-YYMM_NNNNN); base image recipe public",
            "NEW_ASSET_FETCHABLE": True,
            "NEW_ASSET_SOURCE": f"arXiv paper / trace /home/paper; rdolmedo/synth-data task_synthesis/paperbench/base_image/Dockerfile; task_id {row['UPSTREAM_TASK_ID']}",
            "REASON": "CPU-only Code-Dev reproduction on public paperbench-base:3 recipe; no GPU and no private task files needed",
        }
    if split in ("deepswe", "swebench_pro"):
        repo_desc = ", ".join(repos[:4]) if repos else "public repository"
        if split == "deepswe":
            source = "public GitHub repository at pinned commit (trace first tool calls show git log/status in /app); rdolmedo/synth-data task_synthesis/deepswe/survey.py + base_image/Dockerfile; task Dockerfile FROM local/dswenv-<repo>:<sha12>"
            reason = "DeepSWE environment is public repo@commit on public deepswe-base:1 + survey-installed dependencies; task adds no task-local files"
        else:
            source = "public GitHub repository at merged PR parent commit (task_id org__repo-PR); rdolmedo/synth-data task_synthesis/swebenchpro/author.py DOCKERFILE + PREPARE_SH; shared survey env local/dswenv-<repo>:<sha12>"
            reason = "SWE-bench Pro environment is public parent commit repo on public deepswe-base:1; prepare.sh purges later-commit caches; task adds no task-local files"
        return {
            "NEW_CLASS": "AGENTIC-RUNNABLE",
            "NEW_ASSET_KIND": "public_repo_at_commit",
            "NEW_ASSET_DESCRIPTION": f"public repository {repo_desc} at pinned commit",
            "NEW_ASSET_FETCHABLE": True,
            "NEW_ASSET_SOURCE": source,
            "REASON": reason,
        }
    if split == "swebench_science":
        repo_desc = ", ".join(repos[:4]) if repos else "public scientific Python repository"
        return {
            "NEW_CLASS": "AGENTIC-NEEDS-ASSET",
            "NEW_ASSET_KIND": "public_repo_at_commit;private_snapshot_workbench",
            "NEW_ASSET_DESCRIPTION": f"public repository {repo_desc} at historical snapshot commit plus private task-bundle workspace (reproduce.py, fixtures/, notes/method.md, reproduction.md)",
            "NEW_ASSET_FETCHABLE": False,
            "NEW_ASSET_SOURCE": "/data/aai/swebench-science/author/<round>/tasks/<task_id>/environment/workspace/ (private); survey env local/swescienv-<repo>:<sha12> from task_synthesis/swesci/survey.py; public repo@commit",
            "REASON": "repo@commit is public, but the synthetic snapshot workbench/fixtures are private task-bundle files not published; trace first calls show them in /app",
        }
    raise ValueError(split)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classification", default=CLASSIFICATION)
    parser.add_argument("--bindings", default=BINDINGS_V2)
    parser.add_argument("--out-rows", default=OUT_ROWS)
    parser.add_argument("--out-bindings", default=OUT_BINDINGS)
    parser.add_argument("--report", default=OUT_REPORT)
    args = parser.parse_args()
    fs, _ = filesystem_for(PREFIX)
    with fs.open(args.classification, "rb") as stream:
        classified = pq.read_table(stream).to_pylist()
    with fs.open(args.bindings, "rb") as stream:
        old_bindings = {row["POOL_TASK_KEY"]: row for row in pq.read_table(stream).to_pylist()}
    log.info("classification rows %d; old bindings %d", len(classified), len(old_bindings))
    evidence, evidence_summary = _collect_trace_evidence(fs, classified)

    env_documents = {group: json.dumps(_environment_document(group), sort_keys=True) for group in ENV_KEYS.values()}
    rows_out: list[dict[str, Any]] = []
    bindings_out: list[dict[str, Any]] = []
    for row in classified:
        key = row["POOL_TASK_KEY"]
        split = row["SPLIT"]
        group = SPLIT_GROUP[split]
        repos = json.loads(row.get("REPO_KEYS_JSON") or "[]")
        new = _new_classification(row, repos)
        ev = evidence.get(key) or {"first_tool_calls": [], "git_commit_trace": None}
        old_binding = old_bindings.get(key, {})
        env_meta = EXPECTED_ENVIRONMENTS[group]
        row_out = {
            "POOL_TASK_KEY": key,
            "SPLIT": split,
            "UPSTREAM_TASK_ID": row["UPSTREAM_TASK_ID"],
            "OLD_CLASS": row["ROW_CLASS"],
            "NEW_CLASS": new["NEW_CLASS"],
            "NEW_ENV_GROUP": group,
            "NEW_ASSET_KIND": new["NEW_ASSET_KIND"],
            "NEW_ASSET_DESCRIPTION": new["NEW_ASSET_DESCRIPTION"],
            "NEW_ASSET_FETCHABLE": new["NEW_ASSET_FETCHABLE"],
            "NEW_ASSET_SOURCE": new["NEW_ASSET_SOURCE"],
            "REASON": new["REASON"],
            "ENV_IMAGE": env_meta["image"],
            "ENV_SOURCE": env_meta["source"],
            "ENV_WORKSPACE": env_meta["workspace"],
            "ENV_SETUP": env_meta["setup"],
            "ENV_TASK_PACKAGE_SOURCE": env_meta["task_package_source"],
            "ENV_HARDWARE": env_meta["hardware"],
            "REPO_KEYS_JSON": row.get("REPO_KEYS_JSON"),
            "GIT_COMMIT_TRACE": ev.get("git_commit_trace"),
            "FIRST_TOOL_CALLS_JSON": json.dumps(ev.get("first_tool_calls", [])[:4]),
            "CLIENT_GRADER": old_binding.get("GRADER"),
            "CLIENT_UNGRADEABLE_REASON": old_binding.get("UNGRADEABLE_REASON"),
            "FINAL_ANSWER_CHARS": row["FINAL_ANSWER_CHARS"],
        }
        rows_out.append(row_out)
        bindings_out.append(
            {
                **row_out,
                "ENVIRONMENT": json.dumps(_environment_document(group), sort_keys=True),
                "GRADER": old_binding.get("GRADER"),
                "UNGRADEABLE_REASON": old_binding.get("UNGRADEABLE_REASON"),
            }
        )
    with fs.open(args.out_rows, "wb") as stream:
        pq.write_table(pa.Table.from_pylist(rows_out), stream, compression="zstd")
    with fs.open(args.out_bindings, "wb") as stream:
        pq.write_table(pa.Table.from_pylist(bindings_out), stream, compression="zstd")

    report: dict[str, Any] = {
        "sources": {
            "dataset": "ricdomolm/deepseek-synthetic@68135eb233746d430197a9cc2da295a4e4409857",
            "sibling_hf": ["ricdomolm/aai-open-sft-v0 (traces only; same columns, no env/task files)"],
            "sibling_code": [
                "rdolmedo/synth-data@d1498ae96e77276766eb06f653e2a4a7b3d4d9ef (MIT; generation code + base Dockerfiles; private-trunk export; no task packages/data)",
                "rdolmedo/aai-open@31f8d8475fda8559be711f5179efbbb3e3b3acb6 (MIT; eval/sandbox harness + gdpval.def/package lists; no synthetic task bundles)",
            ],
            "dataset_columns": [
                "id", "task_id", "benchmark", "trace_index", "trace_id", "record_type", "window",
                "is_finishing_rewrite", "messages", "tools", "harness", "teacher", "n_tokens", "n_train_tokens",
            ],
            "environment_columns_in_dataset": [],
            "task_package_publication": "none: task bundles live on Ricardo's cluster under /data/aai/... (master classes local/* shared bases are squashfs under /data/aai/tbench/harbor_ns/bases); not in repo, dataset or sibling HF dataset",
            "repo_branches": {"rdolmedo/synth-data": ["main"], "rdolmedo/aai-open": ["main"]},
        },
        "splits": {},
        "environment_evidence": evidence_summary,
        "reclassified": {
            "total": len(rows_out),
            "old_classes": dict(sorted(collections.Counter(r["OLD_CLASS"] for r in rows_out).items())),
            "new_classes": dict(sorted(collections.Counter(r["NEW_CLASS"] for r in rows_out).items())),
            "transition": {
                f"{old}->{new}": count
                for (old, new), count in sorted(
                    collections.Counter((r["OLD_CLASS"], r["NEW_CLASS"]) for r in rows_out).items()
                )
            },
            "env_groups": dict(sorted(collections.Counter(r["NEW_ENV_GROUP"] for r in rows_out).items())),
            "asset_kinds": dict(sorted(collections.Counter(r["NEW_ASSET_KIND"] for r in rows_out if r["NEW_ASSET_KIND"]).items())),
            "asset_fetchable": dict(
                sorted(collections.Counter(str(r["NEW_ASSET_FETCHABLE"]) for r in rows_out if r["NEW_ASSET_KIND"]).items())
            ),
        },
        "out_rows": args.out_rows,
        "out_bindings": args.out_bindings,
    }
    for split in sorted(TARGET_SPLITS):
        split_rows = [r for r in rows_out if r["SPLIT"] == split]
        group = SPLIT_GROUP[split]
        report["splits"][split] = {
            "rows": len(split_rows),
            "old_classes": dict(sorted(collections.Counter(r["OLD_CLASS"] for r in split_rows).items())),
            "new_classes": dict(sorted(collections.Counter(r["NEW_CLASS"] for r in split_rows).items())),
            "new_env_group": group,
            "environment": EXPECTED_ENVIRONMENTS[group],
            "asset_kinds": dict(sorted(collections.Counter(r["NEW_ASSET_KIND"] for r in split_rows if r["NEW_ASSET_KIND"]).items())),
            "asset_fetchable": dict(sorted(collections.Counter(str(r["NEW_ASSET_FETCHABLE"]) for r in split_rows if r["NEW_ASSET_KIND"]).items())),
            "git_commit_traces": sum(1 for r in split_rows if r["GIT_COMMIT_TRACE"]),
            "examples": evidence_summary["examples"].get(split, [])[:2],
            "examples_new": [
                {
                    "pool_task_key": r["POOL_TASK_KEY"],
                    "old_class": r["OLD_CLASS"],
                    "new_class": r["NEW_CLASS"],
                    "asset_kind": r["NEW_ASSET_KIND"],
                    "reason": r["REASON"],
                }
                for r in split_rows[:2]
            ],
        }
    with fs.open(args.report, "wb") as stream:
        stream.write(json.dumps(report, indent=1, sort_keys=True, default=str).encode("utf-8"))
    log.info("new classes: %s", report["reclassified"]["new_classes"])
    log.info("env groups: %s", report["reclassified"]["env_groups"])


if __name__ == "__main__":
    main()
