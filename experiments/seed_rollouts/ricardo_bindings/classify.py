# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Classify every held Ricardo Stage 3 row from its TASK text and trace tool calls.

Classes:
- AGENTIC-RUNNABLE: needs a sandbox we can provide from the standard image groups.
- AGENTIC-NEEDS-ASSET: needs a repo/dataset/paper/service/binary asset the row references.
- CHAT: answerable from text alone; trace tool use is incidental.

Run in-region over the upstream split files next to the pool:

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --no-wait \
      --cpu 8 --memory 32GB --disk 80GB --secret-ref secret/tasks/users/me/hf --egress-policy egress_policy_cluster -- \
      uv run --no-sync python -m experiments.seed_rollouts.ricardo_bindings.classify
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from fsspec import AbstractFileSystem
from huggingface_hub import hf_hub_download
from rigging.filesystem.buckets import filesystem_for
from rigging.secrets import get_secret

from experiments.seed_rollouts.ricardo_bindings.config import (
    PREFIX,
    SCAN_DIR,
    TARGET_SPLITS,
)
from experiments.seed_rollouts.ricardo_bindings.match import parse_task_repos
from experiments.seed_rollouts.ricardo_bindings.scan_upstream import (
    POOL,
    RICARDO_REPO,
    RICARDO_REVISION,
    ROW_COLUMNS,
    _files_by_split,
    _split_offsets,
    _user_text,
    pool_kept_rows,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ricardo-classify")

CLASSIFICATION = f"{SCAN_DIR}/classification.parquet"
REPORT = f"{SCAN_DIR}/classification_report.json"

PATH_RE = re.compile(r"`?(/(?:app|workspace|home|root|tmp|mnt|data|output|outputs|results?|opt|srv)/[A-Za-z0-9_.\-/]+)`?")
RELATIVE_INPUT_RE = re.compile(
    r"(?<![\w/])((?:data|docs|fixtures|assets|samples|templates|references?|inputs?|source)/[A-Za-z0-9_.\-/]+)"
)
URL_RE = re.compile(r"https?://[^\s`\"'<>)\]}]+")
PIP_RE = re.compile(r"(?:pip3?|uv\s+pip|python3?\s+-m\s+pip)\s+install\s+([^\n;&|]+)")
APT_RE = re.compile(r"(?:apt-get|apt)\s+install\s+([^\n;&|]+)")
NPM_RE = re.compile(r"npm\s+(?:install|i)\s+([^\n;&|]+)")
GO_RE = re.compile(r"go\s+get\s+([^\n;&|]+)")
GIT_CLONE_RE = re.compile(r"git\s+clone\s+(?:[^\s]+\.git|[^\s]+/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+))")
FILE_WRITE_RE = re.compile(
    r"(?:>|>>|tee\s+|-o\s+|--output\s+|cat\s*>\s*|mkdir\s+-p\s+)(`?/(?:app|workspace|home|root|tmp|mnt)/[A-Za-z0-9_.\-/]+)"
)
READ_COMMAND_RE = re.compile(r"^(?:cat|head|tail|sed\s+-n|less|more|grep|rg)\b")
OUTPUT_PATH_HINT = re.compile(
    r"/(?:out|output|outputs|submission|submissions|deliverables?|results?|answer(?:\.txt)?)(?:/|$)"
)
INPUT_PATH_HINT = re.compile(
    r"/(?:data|input|inputs|reference|references|fixtures?|paper|docs|include|assets|templates?|samples?)(?:/|$)"
)
OUTPUT_VERB = re.compile(
    r"\b(?:write|writes|writing|save|saves|saving|create|creates|creating|deliver|delivers|delivering|"
    r"produce|produces|producing|output|outputs|generate|generates|generating|store|place|put|submit|"
    r"emit|build|builds|building|report\s+to|return|returns|update|updates|modify|modifies|add|adds)\b"
)
OUTPUT_DEADLINE = 100
INPUT_VERB = re.compile(
    r"\b(?:provided|given|supplied|attached|located|under|available|read|reads|reading|see|from|uses|contains|"
    r"files? (?:are|is) in|data (?:are|is) in|here are their paths|unchanged)\b",
    re.I,
)
REPO_PHRASES = re.compile(
    r"(?:a code repository is available|repository is available|code repository|repo(?:sitory)?\s+under\s+`?/app|"
    r"package\s+under\s+`?/app|existing (?:file|code|repo|module|implementation)|current implementation|legacy\s+`|"
    r"under\s+`?/app`?[^\n]{0,80}(?:package|module|source|repository)|"
    r"pull request|PR description|Fix\s+[^\n]{0,120}in\s+`?/app|Repair\s+[^\n]{0,120}in\s+`?/app|"
    r"working on a pinned snapshot|historical snapshot|source snapshot|leave\s+[^\n]{0,60}unchanged|"
    r"update\s+`?/app/[^\s`]+|modify\s+`?/app/[^\s`]+)"
)
CODE_FILE_RE = re.compile(
    r"\.(?:py|c|cc|cpp|h|hpp|js|ts|tsx|jsx|rs|go|java|kt|rb|php|sh|bash|sql|tex|lean|r|jl|hs|scala|cs)(?:\b|`)"
)
GPU_RE = re.compile(r"\b(?:gpu|cuda|nvidia|torch|tensorflow|jax|tpu|fp16|bf16|epochs?|fine[- ]?tun(?:e|ing)|train(?:ing)?\s+(?:a\s+)?model|tpu|cuda_graph)\b", re.I)
CHAT_PHRASES = re.compile(
    r"\b(?:explain|explanation|summarize|summary|describe|discuss|compare|evaluate|recommend|advice|"
    r"what (?:is|are|does)|why\s|how\s+would|give (?:a|an|your)|list the|state the|answer the question)\b",
    re.I,
)
PROMPT_FILE_MENTION = re.compile(
    r"\b(?:provided|given|supplied|attached|available in|here are their paths|files? (?:are|is) (?:in|at)|"
    r"located at|under `?/|data (?:are|is) in|everything is under|see `?/|read `?/|"
    r"input files?|reference files?|supporting files?)\b",
    re.I,
)
BASE_PACKAGES = frozenset(
    {
        "numpy",
        "pandas",
        "scipy",
        "sympy",
        "matplotlib",
        "scikit-learn",
        "sklearn",
        "pillow",
        "python-pptx",
        "python-docx",
        "openpyxl",
        "pypdf",
        "pypdf2",
        "rdkit",
        "requests",
        "beautifulsoup4",
        "lxml",
        "h5py",
        "xarray",
        "networkx",
        "statsmodels",
        "seaborn",
        "pyyaml",
        "jinja2",
        "tabulate",
        "attrs",
        "pydantic",
        "tqdm",
    }
)
SPECIAL_PACKAGE_HINTS = {
    "torch": "gpu",
    "tensorflow": "gpu",
    "jax": "gpu",
    "cupy": "gpu",
    "trl": "gpu",
    "transformers": "gpu",
    "vllm": "gpu",
    "ninja": "python-science",
    "cmake": "python-science",
    "gcc": "python-science",
    "g++": "python-science",
}
SPLIT_ENV_DEFAULT = {
    "gdpval": "ricardo-office",
    "paperbench": "ricardo-ml",
    "tb_science_lite": "ricardo-science",
    "terminal_bench": "ricardo-science",
    "deepswe": "ricardo-science",
    "swebench_pro": "ricardo-science",
    "swebench_science": "ricardo-science",
}
NO_GPU_RE = re.compile(r"\bno\s+gpu\b|\bwithout\s+(?:a\s+)?gpu\b|\bcpu[- ]only\b", re.I)
COMMIT_RE = re.compile(r"\b[0-9a-f]{40}\b")
GENERIC_DIRS = {
    "/app",
    "/workspace",
    "/home/user",
    "/home/user/work",
    "/home/user/outputs",
    "/app/out",
    "/app/output",
    "/app/outputs",
    "/workspace/out",
    "/workspace/output",
    "/home/paper",
}
COMMAND_TOOL_NAMES = frozenset({"bash", "shell", "exec", "run", "terminal", "cmd"})


@dataclass
class TraceFeatures:
    tool_calls: int = 0
    bash_calls: int = 0
    write_calls: int = 0
    edit_calls: int = 0
    read_calls: int = 0
    commands: list[str] = field(default_factory=list)
    files_written: set[str] = field(default_factory=set)
    files_read: set[str] = field(default_factory=set)
    packages: set[str] = field(default_factory=set)
    repos: set[str] = field(default_factory=set)
    urls: set[str] = field(default_factory=set)
    final_answer: str = ""
    trace_seen: bool = False
    read_contents: dict[str, int] = field(default_factory=dict)
    cat_files: set[str] = field(default_factory=set)
    commit_hashes: set[str] = field(default_factory=set)

    def add_command(self, command: str) -> None:
        command = command.strip()
        if not command:
            return
        self.commands.append(command[:1000])
        for regex in (PIP_RE, APT_RE, NPM_RE, GO_RE):
            for match in regex.findall(command):
                for raw in re.split(r"[\s,]+", match):
                    token = raw.strip().strip("'\"")
                    if token and not token.startswith("-") and not token.startswith("="):
                        self.packages.add(token.split("[", 1)[0].lower())
        for match in GIT_CLONE_RE.findall(command):
            if match:
                self.repos.add(match.lower())
        for match in URL_RE.findall(command):
            self.urls.add(match.rstrip(".,;)'\""))
        for match in FILE_WRITE_RE.findall(command):
            self.files_written.add(match)

    def observe(self, messages: Any) -> None:
        if not isinstance(messages, list):
            return
        pending_reads: dict[str, str] = {}
        for message in messages:
            if not isinstance(message, dict):
                continue
            if message.get("role") == "assistant":
                content = str(message.get("content") or "").strip()
                if content:
                    self.final_answer = content
                for call in message.get("tool_calls") or []:
                    if not isinstance(call, dict):
                        continue
                    self.tool_calls += 1
                    function = call.get("function") or {}
                    name = str(function.get("name") or "").lower()
                    arguments_raw = function.get("arguments")
                    try:
                        arguments = json.loads(arguments_raw) if isinstance(arguments_raw, str) else arguments_raw
                    except Exception:  # noqa: BLE001
                        arguments = {}
                    if not isinstance(arguments, dict):
                        arguments = {}
                    if name in COMMAND_TOOL_NAMES:
                        command = str(arguments.get("command") or arguments.get("cmd") or "")
                        self.bash_calls += 1
                        self.add_command(command)
                        for match in re.finditer(r"\bcat\s+([^\s;|&`]+)", command):
                            target = match.group(1).strip("'\"")
                            if target and not target.startswith("-") and target != ">" and "/dev/" not in target:
                                self.cat_files.add(target)
                    elif name in {"write", "create", "apply_patch"}:
                        self.write_calls += 1
                        path = arguments.get("path") or arguments.get("file_path") or arguments.get("file")
                        if path:
                            self.files_written.add(str(path))
                    elif name == "edit":
                        self.edit_calls += 1
                        path = arguments.get("path") or arguments.get("file_path") or arguments.get("file")
                        if path:
                            self.files_written.add(str(path))
                    elif name == "read":
                        self.read_calls += 1
                        path = arguments.get("path") or arguments.get("file_path") or arguments.get("file")
                        if path:
                            self.files_read.add(str(path))
                            if call.get("id"):
                                pending_reads[str(call["id"])] = str(path)
                    else:
                        command = str(arguments.get("command") or "")
                        if command:
                            self.bash_calls += 1
                            self.add_command(command)
                        path = arguments.get("path") or arguments.get("file_path")
                        if path:
                            self.files_read.add(str(path))
            elif message.get("role") == "tool":
                content = str(message.get("content") or "")
                call_id = str(message.get("tool_call_id") or "")
                if call_id in pending_reads:
                    path = pending_reads.pop(call_id)
                    if content and not content.startswith("Read image"):
                        self.read_contents[path] = len(content)
                for match in COMMIT_RE.findall(content[:20000]):
                    self.commit_hashes.add(match)


def _extract_paths(task: str) -> tuple[list[str], list[str]]:
    outputs: list[str] = []
    inputs: list[str] = []
    for match in PATH_RE.finditer(task):
        raw = match.group(1).rstrip(".,;:)]}")
        if raw in GENERIC_DIRS or raw == "/":
            continue
        prefix = task[max(0, match.start() - OUTPUT_DEADLINE) : match.start()]
        clause = re.split(r"(?<=[.;])\s+|\n", prefix)[-1].lower()
        if OUTPUT_PATH_HINT.search(raw):
            looks_output = True
        elif INPUT_PATH_HINT.search(raw) and not re.search(
            r"\b(?:write|save|create|deliver|produce|output|generate|store|place|put|submit|emit|report)\b", clause
        ):
            looks_output = False
        else:
            looks_output = bool(OUTPUT_VERB.search(clause)) and not INPUT_VERB.search(clause)
        if looks_output:
            outputs.append(raw)
        else:
            inputs.append(raw)
    # Path mentions anywhere in text with input phrases are data inputs.
    if not inputs and PROMPT_FILE_MENTION.search(task):
        for raw in PATH_RE.findall(task):
            raw = raw.rstrip(".,;:)]}")
            if raw not in GENERIC_DIRS and raw not in outputs and not OUTPUT_PATH_HINT.search(raw):
                inputs.append(raw)
    for raw in RELATIVE_INPUT_RE.findall(task):
        raw = raw.rstrip(".,;:)]}")
        if raw not in outputs:
            inputs.append(raw)
    return sorted(set(outputs)), sorted(set(inputs))


def _looks_chat(task: str, features: TraceFeatures, output_paths: list[str], input_paths: list[str], split: str) -> bool:
    low = task.lower()
    if output_paths or input_paths:
        return False
    if split in {"swebench_pro", "swebench_science", "deepswe", "paperbench", "tb_science_lite"}:
        return False
    if features.write_calls or features.edit_calls or features.files_written:
        return False
    if ENGINEERING_VERB.search(low):
        return False
    if features.bash_calls > 6:
        return False
    return bool(CHAT_PHRASES.search(task)) or features.tool_calls == 0


ENGINEERING_VERB = re.compile(
    r"\b(?:implement|build|write|create|fix|repair|modify|update|compile|run\s+`|execute|generate|produce|"
    r"deliver|save|output|test|debug|refactor|add|remove|delete|install|configure|train|reproduce|render|"
    r"calculate|compute|analyze|analyse|plot|chart|solve)\b",
    re.I,
)


def _needs_gpu(task: str, features: TraceFeatures) -> bool:
    low = task.lower()
    if NO_GPU_RE.search(task):
        return False
    gpu_packages = any(pkg in {"torch", "tensorflow", "jax", "cuda", "cupy"} for pkg in features.packages)
    mentions_hardware = bool(GPU_RE.search(task))
    training_commands = any(
        re.search(r"\b(?:nvidia-smi|torchrun|deepspeed|accelerate\s+launch|python[^\n]*train)\b", command)
        for command in features.commands
    )
    # paperbench's CPU-only Code-Dev traces inspect torch installations but run no training.
    if any("paper.md" in path or "/home/paper" in path for path in features.files_read | {" ".join(features.commands)}):
        return training_commands and not gpu_packages
    return gpu_packages or mentions_hardware or training_commands


def _env_group(task: str, features: TraceFeatures, split: str) -> str:
    low = task.lower()
    if split == "gdpval":
        return "ricardo-office"
    if _needs_gpu(task, features):
        return "gpu"
    if "pdflatex" in low or "tikz" in low or "latex" in low or ".tex" in low:
        return "latex"
    if "three.js" in low or "chromium" in low or "puppeteer" in low:
        return "ricardo-node"
    if re.search(r"\b(?:node|npm|javascript|typescript|jsx|tsx)\b", low):
        return "ricardo-node"
    return SPLIT_ENV_DEFAULT.get(split, "ricardo-science")


def _classify_row(
    task: str,
    split: str,
    upstream_task_id: str,
    features: TraceFeatures,
) -> dict[str, Any]:
    output_paths, input_paths = _extract_paths(task)
    low = task.lower()
    repo_keys = sorted(set(features.repos) | {key for key in _task_repo_keys(upstream_task_id)})
    needs_repo = split in {"swebench_pro", "swebench_science", "deepswe"} or bool(REPO_PHRASES.search(task))
    if needs_repo and not repo_keys:
        repo_keys = sorted(_task_repo_keys(upstream_task_id))
    needs_gpu = _needs_gpu(task, features)
    has_code_file = bool(CODE_FILE_RE.search(task))
    # Assets.
    assets: list[dict[str, Any]] = []
    paperbench_cpu = split == "paperbench" and not needs_gpu
    if split == "paperbench":
        assets.append(
            {
                "kind": "paper_trace" if paperbench_cpu else "paper",
                "description": (
                    f"paper.md + addendum recovered from the trace into ENVIRONMENT_FILES ({upstream_task_id})"
                    if paperbench_cpu
                    else f"research paper PDF/markdown + addendum ({upstream_task_id})"
                ),
                "fetchable": True,
            }
        )
    if needs_repo:
        assets.append(
            {
                "kind": "repository",
                "description": f"code repository {', '.join(repo_keys[:4]) or 'under /app'}",
                "fetchable": bool(repo_keys),
            }
        )
    missing_paths = [
        path
        for path in input_paths
        if path not in output_paths and not any(path.startswith(prefix) for prefix in ("/home/paper",))
    ]
    if missing_paths:
        assets.append(
            {
                "kind": "task_files",
                "description": "task-local input files: " + ", ".join(missing_paths[:8]),
                "fetchable": False,
            }
        )
    if split == "gdpval" and not missing_paths and "here are their paths" in low:
        assets.append(
            {
                "kind": "task_files",
                "description": "task-local reference/input files (not carried on the row)",
                "fetchable": False,
            }
        )
    fetchable_urls = sorted(url for url in features.urls if "github" in url or "huggingface" in url or "arxiv" in url)
    if features.repos and not needs_repo:
        assets.append(
            {
                "kind": "repository",
                "description": "trace clones/fetches repository: " + ", ".join(sorted(features.repos)[:4]),
                "fetchable": True,
            }
        )
    if fetchable_urls and not assets:
        assets.append(
            {
                "kind": "download",
                "description": "trace downloads public URLs: " + ", ".join(fetchable_urls[:4]),
                "fetchable": True,
            }
        )
    packages = sorted(features.packages)
    special_packages = sorted(pkg for pkg in packages if pkg not in BASE_PACKAGES and pkg not in {"git", "curl", "build-essential", "python3", "sqlite3", "libreoffice", "make", "gcc", "g++"})
    if special_packages and not assets:
        # Non-standard installs are fetchable package installs, but are not in the smallest base image set.
        assets.append(
            {
                "kind": "package",
                "description": "packages beyond the base image: " + ", ".join(special_packages[:8]),
                "fetchable": True,
            }
        )
    if special_packages and assets:
        for asset in assets:
            if asset["kind"] in {"repository", "download"}:
                asset["description"] += "; extra packages: " + ", ".join(special_packages[:5])
    if _looks_chat(task, features, output_paths, input_paths, split):
        row_class = "CHAT"
        env_group = "none"
        reason = "answerable from text alone; trace tool use incidental"
        assets = []
        needs_repo = False
    elif paperbench_cpu:
        row_class = "AGENTIC-RUNNABLE"
        env_group = "ricardo-ml"
        reason = "CPU-only Code-Dev reproduction; paper.md + addendum recovered from trace into ENVIRONMENT_FILES"
    elif assets:
        row_class = "AGENTIC-NEEDS-ASSET"
        env_group = _env_group(task, features, split)
        reason = "; ".join(f"{item['kind']}: {item['description']}" for item in assets)
    else:
        row_class = "AGENTIC-RUNNABLE"
        env_group = _env_group(task, features, split)
        reason = "self-contained task; standard image tools suffice"
    if needs_gpu and row_class != "CHAT" and not any(item["kind"] in {"gpu", "paper"} for item in assets):
        assets.append({"kind": "gpu", "description": "needs GPU/CUDA training", "fetchable": False})
        row_class = "AGENTIC-NEEDS-ASSET"
        env_group = "gpu"
        reason = "; ".join(f"{item['kind']}: {item['description']}" for item in assets)
    elif needs_gpu and row_class != "CHAT":
        row_class = "AGENTIC-NEEDS-ASSET"
        env_group = "gpu"
        assets = [item for item in assets if item["kind"] != "paper"]
        assets.append({"kind": "gpu", "description": "needs GPU/CUDA training", "fetchable": False})
        reason = "; ".join(f"{item['kind']}: {item['description']}" for item in assets)
    return {
        "ROW_CLASS": row_class,
        "ENV_GROUP": env_group,
        "ASSET_KIND": ";".join(sorted({item["kind"] for item in assets})) or None,
        "ASSET_DESCRIPTION": "; ".join(item["description"] for item in assets)[:2000] or None,
        "ASSET_FETCHABLE": any(bool(item.get("fetchable")) for item in assets) if assets else None,
        "ASSETS_JSON": json.dumps(assets, sort_keys=True),
        "REQUIRED_PACKAGES_JSON": json.dumps(packages, sort_keys=True),
        "NEEDS_REPO": needs_repo,
        "NEEDS_GPU": needs_gpu,
        "HAS_CODE_FILE": has_code_file,
        "INPUT_PATHS_JSON": json.dumps(input_paths, sort_keys=True),
        "OUTPUT_PATHS_JSON": json.dumps(output_paths, sort_keys=True),
        "REPO_KEYS_JSON": json.dumps(repo_keys, sort_keys=True),
        "URLS_JSON": json.dumps(sorted(features.urls)[:20], sort_keys=True),
        "REASON": reason,
    }


def _task_repo_keys(task_id: str) -> tuple[str, ...]:
    return parse_task_repos(task_id)


def _collect_features(
    fs: AbstractFileSystem,
    pool: dict[int, dict[str, Any]],
    split_counts: dict[str, int],
) -> tuple[dict[str, TraceFeatures], list[dict[str, Any]], collections.Counter[str]]:
    token = get_secret("HF_TOKEN")
    offsets = _split_offsets(fs)
    files_by_split = _files_by_split()
    features: dict[str, TraceFeatures] = {}
    kept_entries: list[dict[str, Any]] = []
    seen_counts: collections.Counter[str] = collections.Counter()
    verified = 0
    for split in sorted(TARGET_SPLITS):
        base_offset, expected_rows = offsets[split]
        local_seen = 0
        for name in files_by_split.get(split, []):
            local = hf_hub_download(RICARDO_REPO, name, repo_type="dataset", revision=RICARDO_REVISION, token=token)
            try:
                parquet = pq.ParquetFile(local)
                schema_names = parquet.schema_arrow.names
                prompt_column = next((column for column in ("prompt", "instruction", "question", "messages", "input", "text") if column in schema_names), None)
                if prompt_column is None:
                    raise ValueError(f"{name} has no prompt column: {schema_names}")
                optional = [column for column in ROW_COLUMNS if column in schema_names]
                columns = list(dict.fromkeys([prompt_column, *optional]))
                for batch in parquet.iter_batches(batch_size=2048, columns=columns):
                    for row in batch.to_pylist():
                        text = _user_text(row.get(prompt_column))
                        if len(text) < 10:
                            continue
                        local_seen += 1
                        global_index = base_offset + local_seen - 1
                        upstream_task_id = str(row.get("task_id") or row.get("id") or "").strip()
                        task_features = features.get(upstream_task_id)
                        if task_features is None:
                            task_features = TraceFeatures()
                            features[upstream_task_id] = task_features
                        trace_row = str(row.get("record_type") or "") == "trace"
                        if trace_row or not task_features.trace_seen:
                            messages = row.get("messages")
                            task_features.observe(messages)
                            if trace_row:
                                task_features.trace_seen = True
                        pool_row = pool.get(global_index)
                        if pool_row is None:
                            continue
                        if split != str(pool_row["BENCHMARK"]):
                            raise ValueError(f"row {global_index}: {split} != pool split {pool_row['BENCHMARK']}")
                        if text != str(pool_row["TASK"]):
                            raise ValueError(f"upstream row {global_index} ({pool_row['POOL_TASK_KEY']}) does not match pool text")
                        verified += 1
                        kept_entries.append(
                            {
                                "POOL_TASK_KEY": pool_row["POOL_TASK_KEY"],
                                "POOL_TASK_ID": pool_row["TASK_ID"],
                                "SPLIT": split,
                                "ORIG_IDX": global_index,
                                "UPSTREAM_TASK_ID": upstream_task_id,
                                "TASK": str(pool_row["TASK"]),
                                "RECORD_TYPE": str(row.get("record_type") or ""),
                            }
                        )
            finally:
                Path(local).unlink(missing_ok=True)
        if local_seen != expected_rows:
            raise ValueError(f"{split}: scanned {local_seen} rows, expected {expected_rows}")
        seen_counts[split] = local_seen
    expected_target = sum(int(split_counts.get(split, 0)) for split in TARGET_SPLITS)
    if verified != expected_target:
        raise ValueError(f"verified {verified} rows but the 7 target splits hold {expected_target}")
    if len(kept_entries) != expected_target:
        raise ValueError(f"recorded {len(kept_entries)} rows but the 7 target splits hold {expected_target}")
    return features, kept_entries, seen_counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=CLASSIFICATION)
    parser.add_argument("--report", default=REPORT)
    args = parser.parse_args()

    fs, _ = filesystem_for(PREFIX)
    pool, split_counts = pool_kept_rows(fs)
    features, kept_entries, seen_counts = _collect_features(fs, pool, split_counts)
    rows: list[dict[str, Any]] = []
    for entry in kept_entries:
        task_features = features.get(entry["UPSTREAM_TASK_ID"]) or TraceFeatures()
        classified = _classify_row(entry["TASK"], entry["SPLIT"], entry["UPSTREAM_TASK_ID"], task_features)
        final_answer = task_features.final_answer
        rows.append(
            {
                "POOL_TASK_KEY": entry["POOL_TASK_KEY"],
                "POOL_TASK_ID": entry["POOL_TASK_ID"],
                "SPLIT": entry["SPLIT"],
                "ORIG_IDX": entry["ORIG_IDX"],
                "UPSTREAM_TASK_ID": entry["UPSTREAM_TASK_ID"],
                "TASK_SHA256": hashlib.sha256(entry["TASK"].encode()).hexdigest(),
                "TASK_HEAD": " ".join(entry["TASK"].split())[:300],
                **classified,
                "TOOL_CALLS": task_features.tool_calls,
                "BASH_CALLS": task_features.bash_calls,
                "WRITE_CALLS": task_features.write_calls,
                "EDIT_CALLS": task_features.edit_calls,
                "READ_CALLS": task_features.read_calls,
                "FILES_WRITTEN_JSON": json.dumps(sorted(task_features.files_written)[:20], sort_keys=True),
                "FILES_READ_JSON": json.dumps(sorted(task_features.files_read)[:20], sort_keys=True),
                "FULL_READ_PATHS_JSON": json.dumps(sorted(task_features.read_contents), sort_keys=True),
                "CAT_FILES_JSON": json.dumps(sorted(task_features.cat_files)[:40], sort_keys=True),
                "COMMIT_HASHES_JSON": json.dumps(sorted(task_features.commit_hashes)[:10], sort_keys=True),
                "COMMANDS_SAMPLE_JSON": json.dumps(task_features.commands[:8], sort_keys=True)[:4000],
                "FINAL_ANSWER": final_answer[:12000],
                "FINAL_ANSWER_CHARS": len(final_answer),
            }
        )

    table = pa.Table.from_pylist(rows)
    with fs.open(args.out, "wb") as stream:
        pq.write_table(table, stream)
    split_report: dict[str, Any] = {}
    for split in sorted(TARGET_SPLITS):
        split_rows = [row for row in rows if row["SPLIT"] == split]
        class_counts = collections.Counter(row["ROW_CLASS"] for row in split_rows)
        env_counts = collections.Counter(row["ENV_GROUP"] for row in split_rows)
        asset_counts = collections.Counter(row["ASSET_KIND"] for row in split_rows if row["ASSET_KIND"])
        fetchable = collections.Counter(str(row["ASSET_FETCHABLE"]) for row in split_rows if row["ASSET_KIND"])
        examples: dict[str, list[dict[str, Any]]] = {}
        for cls in ("AGENTIC-RUNNABLE", "AGENTIC-NEEDS-ASSET", "CHAT"):
            examples[cls] = [
                {
                    "pool_task_key": row["POOL_TASK_KEY"],
                    "upstream_task_id": row["UPSTREAM_TASK_ID"],
                    "env_group": row["ENV_GROUP"],
                    "asset": row["ASSET_DESCRIPTION"],
                    "task_head": row["TASK_HEAD"][:180],
                }
                for row in [r for r in split_rows if r["ROW_CLASS"] == cls][:4]
            ]
        split_report[split] = {
            "kept_rows": len(split_rows),
            "classes": dict(sorted(class_counts.items())),
            "env_groups": dict(sorted(env_counts.items())),
            "asset_kinds": dict(sorted(asset_counts.items())),
            "asset_fetchable": dict(sorted(fetchable.items())),
            "gpu_rows": sum(1 for row in split_rows if row["NEEDS_GPU"]),
            "examples": examples,
        }
    report = {
        "pool": POOL,
        "upstream_rows_by_split": dict(sorted(seen_counts.items())),
        "total_rows": len(rows),
        "classes": dict(sorted(collections.Counter(row["ROW_CLASS"] for row in rows).items())),
        "env_groups": dict(sorted(collections.Counter(row["ENV_GROUP"] for row in rows).items())),
        "splits": split_report,
    }
    with fs.open(args.report, "wb") as stream:
        stream.write(json.dumps(report, indent=1, sort_keys=True).encode("utf-8"))
    log.info("classification: %s", report["classes"])
    log.info("env groups: %s", report["env_groups"])
    for split, entry in split_report.items():
        log.info("%s: %s env=%s", split, entry["classes"], entry["env_groups"])


if __name__ == "__main__":
    main()
