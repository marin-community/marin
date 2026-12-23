# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build per-row Ricardo bindings (environment group + reference judge grader) and the proof shard.

Reads the in-region classification parquet, builds one serialized TaskSpec grader per row from the
trace's final answer (JudgeSpec over Together GLM-5.3-Flash reference rubric), assigns the smallest
image group, and extracts the few trace-carried input files needed to make a 2-task proof shard per
split runnable through the standard agentic runner.

    uv run --no-sync python -m experiments.seed_rollouts.ricardo_bindings.build_bindings
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from fsspec import AbstractFileSystem
from huggingface_hub import hf_hub_download
from pydantic import TypeAdapter
from rigging.filesystem.buckets import filesystem_for
from rigging.secrets import get_secret
from taskcompendium.models import Grader

from experiments.seed_rollouts.agentic.teachers import teachers
from experiments.seed_rollouts.ricardo_bindings.classify import _files_by_split
from experiments.seed_rollouts.ricardo_bindings.config import PREFIX, SCAN_DIR, TARGET_SPLITS
from experiments.seed_rollouts.ricardo_bindings.environments import environment_document
from experiments.seed_rollouts.ricardo_bindings.scan_upstream import (
    RICARDO_REPO,
    RICARDO_REVISION,
    _split_offsets,
    _user_text,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ricardo-bindings")

POOL = f"{PREFIX}/seed_tasks.filtered.mode.parquet"
CLASSIFICATION = f"{SCAN_DIR}/classification.parquet"
OUT_BINDINGS = f"{SCAN_DIR}/bindings_v2.parquet"
OUT_REPORT = f"{SCAN_DIR}/bindings_v2_report.json"
PROOF_DIR = f"{SCAN_DIR}/proof"
JUDGE_MODEL = "zai-org/GLM-5.3-Flash"
GRADER_ADAPTER: TypeAdapter[Grader] = TypeAdapter(Grader)

PROOF_TASKS: dict[str, dict[str, dict[str, Any]]] = {
    "terminal_bench": {
        "ricardo_stage_3:318393": {"group": "ricardo-science"},
        "ricardo_stage_3:318407": {"group": "ricardo-science"},
    },
    "gdpval": {
        "ricardo_stage_3:67259": {"group": "ricardo-office", "output_paths": ["/home/user/outputs"]},
        "ricardo_stage_3:67274": {"group": "ricardo-office", "output_paths": ["/home/user/outputs"]},
    },
    "paperbench": {
        "ricardo_stage_3:199072": {"group": "ricardo-ml", "paper": True, "output_paths": ["/home/submission"]},
        "ricardo_stage_3:199140": {"group": "ricardo-ml", "paper": True, "output_paths": ["/home/submission"]},
    },
    "tb_science_lite": {
        "ricardo_stage_3:312242": {"group": "ricardo-science", "read_files": True, "output_paths": ["/app/output"]},
        "ricardo_stage_3:312437": {"group": "ricardo-science", "read_files": True, "output_paths": ["/app/output"]},
    },
    "deepswe": {
        "ricardo_stage_3:27600": {
            "group": "ricardo-science",
            "repo": "9001/copyparty",
            "commit": "a0a2d5211d7196c5fdc485a58b3e4fb94aa0b177",
            "repo_dir": "/app",
        },
        "ricardo_stage_3:27607": {
            "group": "ricardo-science",
            "repo": "9001/copyparty",
            "commit": "a0a2d5211d7196c5fdc485a58b3e4fb94aa0b177",
            "repo_dir": "/app",
        },
    },
    "swebench_pro": {
        "ricardo_stage_3:300496": {
            "group": "ricardo-science",
            "repo": "Avaiga/taipy",
            "commit": "baed8d4df96d53b9b8003c98fc12621b2fb0bac2",
            "repo_dir": "/app",
        },
        "ricardo_stage_3:300542": {
            "group": "ricardo-science",
            "repo": "EleutherAI/lm-evaluation-harness",
            "commit": "73202a2ea8d94cb7e58ce85935c0c2e05cd0b140",
            "repo_dir": "/app",
        },
    },
    "swebench_science": {
        "ricardo_stage_3:307408": {
            "group": "ricardo-science",
            "repo": "adrn/gala",
            "commit": "f7d256939759107e88077c1055d004451a6e6d46",
            "repo_dir": "/app/source",
            "snapshot": "gala634",
            "pythonpath": "/app/source/src",
        },
        "ricardo_stage_3:307485": {
            "group": "ricardo-science",
            "repo": "alleninstitute/bmtk",
            "commit": "889c55dddb5d961c3680f71de7550ee35de75d94",
            "repo_dir": "/app/source",
            "snapshot": "bmtk375",
            "pythonpath": "/app/source",
            "extra_pip": ["six"],
            "setup_commands": ["cd /app/fixtures && python3 build_fixtures.py"],
        },
    },
}


def judge_grader(final_answer: str) -> dict[str, Any]:
    """The serialized standard TaskSpec judge grader carrying the trace's final result as reference."""
    grader = {
        "kind": "verifyit",
        "mode": "judge",
        "parameters": {
            "rubric": "reference",
            "references": [final_answer],
            "question": "Grade the candidate response against the reference final result of this task.",
            "model": JUDGE_MODEL,
        },
    }
    GRADER_ADAPTER.validate_json(json.dumps(grader))
    return grader


def _collect_proof_rows(
    fs: AbstractFileSystem, proof_keys: dict[str, dict[str, str]]
) -> dict[str, list[dict[str, Any]]]:
    """Read only the upstream rows of the proof tasks, grouped by (split, upstream task id)."""
    wanted = {
        (split, task_id)
        for split, entries in proof_keys.items()
        for task_id in {v["upstream"] for v in entries.values()}
    }
    offsets = _split_offsets(fs)
    files_by_split = _files_by_split()
    token = get_secret("HF_TOKEN")
    found: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for split in sorted(TARGET_SPLITS):
        _, expected_rows = offsets[split]
        split_ids = {task_id for s, task_id in wanted if s == split}
        if not split_ids:
            continue
        local_seen = 0
        for name in files_by_split.get(split, []):
            local = hf_hub_download(RICARDO_REPO, name, repo_type="dataset", revision=RICARDO_REVISION, token=token)
            try:
                pf = pq.ParquetFile(local)
                cols = [
                    c
                    for c in ("prompt", "instruction", "question", "messages", "input", "text", "task_id", "record_type")
                    if c in pf.schema_arrow.names
                ]
                prompt_col = next(
                    c
                    for c in ("prompt", "instruction", "question", "messages", "input", "text")
                    if c in pf.schema_arrow.names
                )
                for batch in pf.iter_batches(batch_size=2048, columns=cols):
                    for row in batch.to_pylist():
                        text = _user_text(row.get(prompt_col))
                        if len(text) < 10:
                            continue
                        local_seen += 1
                        tid = str(row.get("task_id") or "").strip()
                        if tid not in split_ids:
                            continue
                        found[(split, tid)].append(row)
            finally:
                Path(local).unlink(missing_ok=True)
        if local_seen != expected_rows:
            raise ValueError(f"{split}: scanned {local_seen} rows, expected {expected_rows}")
    missing = [(s, t) for s, t in wanted if not found.get((s, t))]
    if missing:
        raise KeyError(f"missing upstream rows for proof tasks: {missing}")
    return found


def _tool_calls(rows: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any], str]]:
    """Every bash/read tool call in the task's trace rows, paired with its output, deduplicated by call id."""
    seen: set[str] = set()
    calls: list[tuple[str, dict[str, Any], str]] = []
    # Prefer the trace row first so complete outputs precede summary/window snapshots.
    ordered = sorted(rows, key=lambda row: 0 if str(row.get("record_type") or "") == "trace" else 1)
    for row in ordered:
        messages = row.get("messages")
        if not isinstance(messages, list):
            continue
        outputs = {
            str(m.get("tool_call_id")): str(m.get("content") or "")
            for m in messages
            if isinstance(m, dict) and m.get("role") == "tool"
        }
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                call_id = str(call.get("id") or "")
                if call_id in seen:
                    continue
                if call_id:
                    seen.add(call_id)
                function = call.get("function") or {}
                name = str(function.get("name") or "").lower()
                raw = function.get("arguments")
                try:
                    args = json.loads(raw) if isinstance(raw, str) else raw
                except Exception:
                    args = {}
                if not isinstance(args, dict):
                    args = {}
                calls.append((name, args, outputs.get(call_id, "")))
    return calls


def _split_marked(text: str, marker: str) -> str:
    if marker not in text:
        raise ValueError(f"marker {marker!r} missing from trace output")
    return text.split(marker, 1)[1]


def _extract_paper(rows: list[dict[str, Any]]) -> dict[str, str]:
    calls = _tool_calls(rows)
    lines_by_number: dict[int, str] = {}
    full: str | None = None
    total_lines: int | None = None
    for name, args, output in calls:
        if name != "bash" or not output:
            continue
        command = str(args.get("command") or "")
        if re.search(r"\bcat\s+/home/paper/paper\.md\b", command) and "sed -n" not in command:
            if len(output) > 1000:
                full = output.strip("\n") + "\n"
        wc = re.match(r"^\s*(\d+)\s+/home/paper/paper\.md\s*$", output.splitlines()[0] if output.splitlines() else "")
        if wc:
            total_lines = int(wc.group(1))
        for match in re.finditer(r"sed\s+-n\s+'(\d+),(\d+)p'\s+/home/paper/paper\.md", command):
            start, end = int(match.group(1)), int(match.group(2))
            body = output
            head_lines = body.splitlines()
            if head_lines and re.match(r"^\d+\s+/home/paper/paper\.md\s*$", head_lines[0]):
                body = "\n".join(head_lines[1:])
            chunk = body.splitlines()
            if not chunk:
                continue
            for offset, line in enumerate(chunk):
                number = start + offset
                if number > end:
                    break
                if number in lines_by_number and lines_by_number[number] != line:
                    # Earlier overlapping sed ranges can duplicate the boundary line; keep the first copy.
                    if lines_by_number[number] != "":
                        continue
                lines_by_number[number] = line
    if full is not None and total_lines is not None and len(full.splitlines()) >= total_lines - 2:
        paper = full
    else:
        if not lines_by_number:
            raise ValueError("no paper.md content found in trace")
        if total_lines is None:
            total_lines = max(lines_by_number)
        missing = [n for n in range(1, total_lines + 1) if n not in lines_by_number]
        if missing:
            raise ValueError(f"paper.md trace reads miss {len(missing)} lines starting at {missing[0]}")
        paper = "\n".join(lines_by_number[n] for n in range(1, total_lines + 1)) + "\n"
    addendum = None
    for name, args, output in calls:
        if name != "bash" or not output:
            continue
        command = str(args.get("command") or "")
        if "cat /home/paper/addendum.md" not in command:
            continue
        text = output
        if "---ADDENDUM---" in text:
            text = text.split("---ADDENDUM---", 1)[1]
        elif "\n---\n" in text:
            segments = text.split("\n---\n")
            candidates = [s for s in segments if len(s.strip()) > 150 and not s.lstrip().startswith(("total ", "http"))]
            if not candidates:
                raise ValueError("addendum markers found but no text segment")
            text = max(candidates, key=len)
        text = text.strip("\n") + "\n"
        if len(text) > 150:
            addendum = text
            break
    if addendum is None:
        raise ValueError("no addendum.md content found in trace")
    return {"/home/paper/paper.md": paper, "/home/paper/addendum.md": addendum}


def _extract_read_files(rows: list[dict[str, Any]], wanted_paths: list[str]) -> dict[str, str]:
    wanted = set(wanted_paths)
    files: dict[str, str] = {}
    calls = _tool_calls(rows)
    # Some tools use read with a path; also accept exact matching bash cat for the same path.
    for name, args, output in calls:
        if name == "read":
            path = str(args.get("path") or args.get("file_path") or "")
            if path in wanted and output and path not in files:
                files[path] = output if output.endswith("\n") else output + "\n"
        elif name == "bash":
            command = str(args.get("command") or "")
            match = re.match(r"^\s*cat\s+(\S+)\s*$", command)
            if match:
                path = match.group(1)
                if path in wanted and output and path not in files:
                    files[path] = output if output.endswith("\n") else output + "\n"
    missing = wanted - files.keys()
    if missing:
        raise KeyError(f"could not reconstruct read-tool files from trace: {sorted(missing)}")
    return files


def _extract_snapshot(rows: list[dict[str, Any]], snapshot: str) -> dict[str, str]:
    calls = _tool_calls(rows)
    if snapshot == "gala634":
        output = next(
            (
                out
                for name, args, out in calls
                if name == "bash"
                and "cat reproduce.py" in str(args.get("command") or "")
                and "fixtures/models.json" in str(args.get("command") or "")
            ),
            "",
        )
        if not output:
            raise ValueError("gala634 reproduce.py command missing")
        markers = [
            ("\n--- reproduction.md ---\n", "reproduction.md"),
            ("\n--- notes/method.md ---\n", "notes/method.md"),
            ("\n--- fixtures/models.json ---\n", "fixtures/models.json"),
            ("\n--- fixtures/field_points.csv ---\n", "fixtures/field_points.csv"),
        ]
        parts: dict[str, str] = {}
        cursor_start = 0
        for marker, path in markers:
            position = output.find(marker, cursor_start)
            if position < 0:
                raise ValueError(f"gala634 marker missing: {marker!r}")
            if path == "reproduction.md":
                parts["reproduce.py"] = output[cursor_start:position].strip("\n") + "\n"
            parts[path] = output[position + len(marker) :].split("\n--- ", 1)[0].strip("\n") + "\n"
            cursor_start = position + len(marker)
        # Re-split cleanly at every marker boundary.
        points = []
        for marker, path in markers:
            position = output.find(marker, cursor_start := 0)
            points.append((position, marker, path))
        points.sort()
        ordered: dict[str, str] = {"reproduce.py": output[: points[0][0]].strip("\n") + "\n"}
        for index, (position, marker, path) in enumerate(points):
            start = position + len(marker)
            end = points[index + 1][0] if index + 1 < len(points) else len(output)
            ordered[path] = output[start:end].strip("\n") + "\n"
        # The trace prints the header and the 20 sample positions; reproduce.py evaluates these points.
        return {f"/app/{path}": content for path, content in ordered.items()}
    if snapshot == "bmtk375":
        out1 = next(
            (
                out
                for name, args, out in calls
                if name == "bash"
                and "cat notes/method.md" in str(args.get("command") or "")
                and "cat reproduce.py" in str(args.get("command") or "")
            ),
            "",
        )
        if not out1 or "\n--- reproduce.py ---\n" not in out1:
            raise ValueError("bmtk375 reproduce/method command missing")
        method, reproduce = out1.split("\n--- reproduce.py ---\n", 1)
        out2 = next(
            (
                out
                for name, args, out in calls
                if name == "bash"
                and "build_fixtures.py" in str(args.get("command") or "")
                and "model_params" in str(args.get("command") or "")
            ),
            "",
        )
        if not out2:
            raise ValueError("bmtk375 fixtures command missing")
        files = {
            "/app/notes/method.md": method.strip("\n") + "\n",
            "/app/reproduce.py": reproduce.strip("\n") + "\n",
        }
        first_marker = out2.find("\n---fixtures/model_params/")
        if first_marker < 0:
            raise ValueError("bmtk375 model_params marker missing")
        files["/app/fixtures/build_fixtures.py"] = out2[:first_marker].strip("\n") + "\n"
        remainder = out2[first_marker + 1 :]
        if "---nodes\n" not in remainder:
            raise ValueError("bmtk375 nodes marker missing")
        params_blob, nodes_blob = remainder.split("---nodes\n", 1)
        for part in re.split(r"(?=---fixtures/model_params/)", params_blob):
            part = part.strip("\n")
            if not part.startswith("---fixtures/model_params/"):
                continue
            header, body = part.split("\n", 1)
            filename = header.removeprefix("---fixtures/")
            body = body.strip("\n") + "\n"
            json.loads(body)
            files[f"/app/fixtures/{filename}"] = body
        files["/app/fixtures/network/lgn_node_types.csv"] = nodes_blob.strip("\n") + "\n"
        expected_params = {
            "/app/fixtures/model_params/lgn_sOFF_TF4.json",
            "/app/fixtures/model_params/lgn_sON_TF4.json",
            "/app/fixtures/model_params/lgn_tOFF_TF15.json",
            "/app/fixtures/model_params/lgn_tOFF_TF4.json",
            "/app/fixtures/model_params/lgn_tON_TF8.json",
        }
        missing = expected_params - files.keys()
        if missing:
            raise ValueError(f"bmtk375 model_params missing from trace: {sorted(missing)}")
        return files
    raise KeyError(f"unknown snapshot {snapshot!r}")


def _proof_pool_rows(fs: AbstractFileSystem, keys: set[str]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with fs.open(POOL, "rb") as stream:
        pf = pq.ParquetFile(stream)
        schema = pf.schema_arrow
        for batch in pf.iter_batches(batch_size=32768, columns=schema.names):
            for row in batch.to_pylist():
                if row["POOL_TASK_KEY"] in keys:
                    rows[row["POOL_TASK_KEY"]] = row
    missing = keys - rows.keys()
    if missing:
        raise KeyError(f"pool lacks proof rows: {sorted(missing)}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classification", default=CLASSIFICATION)
    parser.add_argument("--bindings", default=OUT_BINDINGS)
    parser.add_argument("--report", default=OUT_REPORT)
    parser.add_argument("--proof-dir", default=PROOF_DIR)
    args = parser.parse_args()

    fs, _ = filesystem_for(PREFIX)
    with fs.open(args.classification, "rb") as stream:
        classified = pq.read_table(stream).to_pylist()
    by_key = {row["POOL_TASK_KEY"]: row for row in classified}
    log.info("classification rows: %d", len(classified))

    # Resolve upstream task ids for the proof rows and read only those upstream rows.
    proof_keys: dict[str, dict[str, dict[str, str]]] = {}
    for split, tasks in PROOF_TASKS.items():
        proof_keys[split] = {}
        for key in tasks:
            if key not in by_key:
                raise KeyError(f"proof key {key} not in classification")
            proof_keys[split][key] = {"upstream": by_key[key]["UPSTREAM_TASK_ID"]}
    upstream_rows = _collect_proof_rows(fs, proof_keys)

    # Build the binding rows and the proof asset map.
    bindings: list[dict[str, Any]] = []
    proof_assets: dict[str, dict[str, str]] = {}
    proof_environments: dict[str, str] = {}
    for row in classified:
        key = row["POOL_TASK_KEY"]
        final = str(row.get("FINAL_ANSWER") or "").strip()
        if final:
            grader = judge_grader(final)
            grader_json = json.dumps(grader, sort_keys=True)
            ungradeable = None
        else:
            grader_json = json.dumps(
                {"kind": "none", "reason": "trace has no visible final answer to carry as a reference"},
                sort_keys=True,
            )
            GRADER_ADAPTER.validate_json(grader_json)
            ungradeable = "trace has no visible final answer reference"
        group = row["ENV_GROUP"]
        environment = None
        if group != "gpu":
            try:
                environment = json.dumps(environment_document(group), sort_keys=True)
            except Exception:
                environment = None
        bindings.append(
            {
                "POOL_TASK_KEY": key,
                "POOL_TASK_ID": row["POOL_TASK_ID"],
                "SPLIT": row["SPLIT"],
                "UPSTREAM_TASK_ID": row["UPSTREAM_TASK_ID"],
                "ROW_CLASS": row["ROW_CLASS"],
                "ENV_GROUP": group,
                "IMAGE_GROUP": group if group != "latex" else "latex(reuse)",
                "ASSET_KIND": row["ASSET_KIND"],
                "ASSET_DESCRIPTION": row["ASSET_DESCRIPTION"],
                "ASSET_FETCHABLE": row["ASSET_FETCHABLE"],
                "ASSETS_JSON": row["ASSETS_JSON"],
                "REPO_KEYS_JSON": row["REPO_KEYS_JSON"],
                "COMMIT_HASHES_JSON": row["COMMIT_HASHES_JSON"],
                "INPUT_PATHS_JSON": row["INPUT_PATHS_JSON"],
                "OUTPUT_PATHS_JSON": row["OUTPUT_PATHS_JSON"],
                "REQUIRED_PACKAGES_JSON": row["REQUIRED_PACKAGES_JSON"],
                "NEEDS_REPO": row["NEEDS_REPO"],
                "NEEDS_GPU": row["NEEDS_GPU"],
                "ENVIRONMENT": environment,
                "GRADER": grader_json,
                "UNGRADEABLE_REASON": ungradeable,
                "FINAL_ANSWER_CHARS": row["FINAL_ANSWER_CHARS"],
                "REASON": row["REASON"],
            }
        )

    for split, tasks in PROOF_TASKS.items():
        for key, spec in tasks.items():
            upstream_id = proof_keys[split][key]["upstream"]
            rows = upstream_rows[(split, upstream_id)]
            files: dict[str, str] = {}
            if spec.get("paper"):
                files = _extract_paper(rows)
            if spec.get("read_files"):
                wanted = json.loads(by_key[key]["FULL_READ_PATHS_JSON"] or "[]")
                if not wanted:
                    wanted = json.loads(by_key[key]["INPUT_PATHS_JSON"] or "[]")
                files = _extract_read_files(rows, wanted)
            if spec.get("snapshot"):
                files = _extract_snapshot(rows, spec["snapshot"])
            if files:
                proof_assets[key] = files
            document = environment_document(
                spec["group"],
                repo=spec.get("repo"),
                commit=spec.get("commit"),
                repo_dir=spec.get("repo_dir", "/app"),
            )
            if spec.get("pythonpath"):
                document["environment_variables"] = {"PYTHONPATH": spec["pythonpath"]}
            if spec.get("extra_pip"):
                # Public repo dependencies missing from the shared science image (e.g. bmtk imports six).
                packages = " ".join(spec["extra_pip"])
                document["dockerfile"] = (
                    document["dockerfile"].rstrip("\n") + f"\nRUN pip install --no-cache-dir {packages}\n"
                )
            if spec.get("setup_commands"):
                document["setup_commands"] = list(spec["setup_commands"])
            if spec.get("output_paths"):
                document["working_directory"] = document.get("working_directory") or "/app"
            proof_environments[key] = json.dumps(document, sort_keys=True)
            log.info(
                "proof %s %s: group=%s files=%d env_chars=%d",
                split,
                key,
                spec["group"],
                len(files),
                len(proof_environments[key]),
            )

    # Publish the binding table.
    with fs.open(args.bindings, "wb") as stream:
        pq.write_table(pa.Table.from_pylist(bindings), stream)

    # Publish the small proof pool revision and one single-shard manifest per split.
    proof_keys_all = {key for tasks in PROOF_TASKS.values() for key in tasks}
    base_rows = _proof_pool_rows(fs, proof_keys_all)
    teacher = teachers()["deepseek-v4.1-flash-1214"]
    added = [
        ("VERIFIER_RESOURCES", pa.string()),
        ("OUTPUT_PATHS", pa.string()),
        ("ANSWER_TYPE", pa.string()),
    ]
    pool_rows: list[dict[str, Any]] = []
    for split, tasks in PROOF_TASKS.items():
        for key, spec in tasks.items():
            base = dict(base_rows[key])
            final = str(by_key[key].get("FINAL_ANSWER") or "").strip()
            base.update(
                {
                    "ENVIRONMENT": proof_environments[key],
                    "ENVIRONMENT_FILES": (
                        json.dumps(proof_assets.get(key, {}), sort_keys=True) if proof_assets.get(key) else None
                    ),
                    "GRADER": json.dumps(judge_grader(final), sort_keys=True) if final else None,
                    "TASK": str(base["TASK"]),
                    "MODE": "agentic",
                    "MODE_BASIS": "blueprint_ready",
                    "BENCHMARK": split,
                    "VERIFIER_RESOURCES": None,
                    "OUTPUT_PATHS": json.dumps(spec.get("output_paths") or []),
                    "ANSWER_TYPE": "text",
                }
            )
            pool_rows.append(base)
    with fs.open(POOL, "rb") as stream:
        base_schema = pq.read_schema(stream)
    extra = [(name, kind) for name, kind in added if name not in base_schema.names]
    extended = pa.schema([*base_schema, *[pa.field(name, kind) for name, kind in extra]])
    # Keep columns in the exact order of base schema, replacing ENVIRONMENT with the proof environment document.
    proof_pool_table = pa.Table.from_pylist(pool_rows, schema=extended)
    sink = pa.BufferOutputStream()
    pq.write_table(proof_pool_table, sink, compression="zstd")
    payload = sink.getvalue().to_pybytes()
    proof_pool_path = f"{args.proof_dir}/pool.parquet"
    proof_pool_revision = hashlib.sha256(payload).hexdigest()
    with fs.open(proof_pool_path, "wb") as stream:
        stream.write(payload)
    log.info("proof pool %s revision %s rows %d", proof_pool_path, proof_pool_revision, len(pool_rows))

    manifest_files: dict[str, str] = {}
    for split, tasks in PROOF_TASKS.items():
        keys = list(tasks)
        shard = {
            "shard_id": f"pilot-ricardo-stage3-{split}",
            "source": "Ricardo Stage 3",
            "teacher": "deepseek-v4.1-flash-1214",
            "teacher_repo": teacher.repo,
            "teacher_revision": teacher.revision,
            "teacher_license": teacher.license,
            "region": "cw-rno2a",
            "agentic": True,
            "harness": "pi",
            "runner": "shard",
            "task_ids": [str(base_rows[key]["TASK_ID"]) for key in keys],
            "task_keys": keys,
            "atlas_source_id": None,
            "license_lineage": None,
            "sandbox_org": "rl",
            "runner_stream": 0,
            "pass": 1,
            "queue_position": 1,
            "pool": proof_pool_path,
            "pool_revision": proof_pool_revision,
            "endpoint": "/serve/teacher-deepseek",
        }
        path = f"{args.proof_dir}/manifests/{split}.parquet"
        with fs.open(path, "wb") as stream:
            pq.write_table(pa.Table.from_pylist([shard]), stream)
        manifest_files[split] = path

    # Report per split / class / image group / grader coverage and proof selection.
    report: dict[str, Any] = {
        "bindings": args.bindings,
        "proof_pool": proof_pool_path,
        "proof_pool_revision": proof_pool_revision,
        "proof_manifests": manifest_files,
        "judge_model": JUDGE_MODEL,
        "total_rows": len(bindings),
        "classes": dict(sorted(collections.Counter(row["ROW_CLASS"] for row in bindings).items())),
        "image_groups": dict(sorted(collections.Counter(row["IMAGE_GROUP"] for row in bindings).items())),
        "grader_coverage": {
            "with_reference_judge": sum(1 for row in bindings if row["UNGRADEABLE_REASON"] is None),
            "no_reference": sum(1 for row in bindings if row["UNGRADEABLE_REASON"] is not None),
        },
        "splits": {},
    }
    for split in sorted(TARGET_SPLITS):
        split_rows = [row for row in bindings if row["SPLIT"] == split]
        examples = {}
        for cls in ("AGENTIC-RUNNABLE", "AGENTIC-NEEDS-ASSET", "CHAT"):
            examples[cls] = [
                {
                    "pool_task_key": row["POOL_TASK_KEY"],
                    "upstream_task_id": row["UPSTREAM_TASK_ID"],
                    "env_group": row["ENV_GROUP"],
                    "asset": row["ASSET_DESCRIPTION"],
                    "task_head": by_key[row["POOL_TASK_KEY"]]["TASK_HEAD"][:180],
                }
                for row in [r for r in split_rows if r["ROW_CLASS"] == cls][:3]
            ]
        report["splits"][split] = {
            "rows": len(split_rows),
            "classes": dict(sorted(collections.Counter(row["ROW_CLASS"] for row in split_rows).items())),
            "image_groups": dict(sorted(collections.Counter(row["IMAGE_GROUP"] for row in split_rows).items())),
            "assets": dict(
                sorted(collections.Counter(row["ASSET_KIND"] for row in split_rows if row["ASSET_KIND"]).items())
            ),
            "asset_fetchable": dict(
                sorted(
                    collections.Counter(str(row["ASSET_FETCHABLE"]) for row in split_rows if row["ASSET_KIND"]).items()
                )
            ),
            "gpu_rows": sum(1 for row in split_rows if row["NEEDS_GPU"]),
            "judged_rows": sum(1 for row in split_rows if row["UNGRADEABLE_REASON"] is None),
            "no_reference_rows": sum(1 for row in split_rows if row["UNGRADEABLE_REASON"] is not None),
            "examples": examples,
            "proof_tasks": [
                {
                    "pool_task_key": key,
                    "upstream_task_id": proof_keys[split][key]["upstream"],
                    "group": spec["group"],
                    "environment_files": sorted(proof_assets.get(key, {}).keys()),
                    "repo": spec.get("repo"),
                    "commit": spec.get("commit"),
                }
                for key, spec in PROOF_TASKS[split].items()
            ],
        }
    with fs.open(args.report, "wb") as stream:
        stream.write(json.dumps(report, indent=1, sort_keys=True, default=str).encode("utf-8"))
    log.info("bindings: %s", report["classes"])
    log.info("image groups: %s", report["image_groups"])
    log.info("grader coverage: %s", report["grader_coverage"])


if __name__ == "__main__":
    main()
