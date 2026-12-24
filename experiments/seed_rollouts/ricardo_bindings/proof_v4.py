# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the v4 proof pool and per-group manifests for newly runnable Ricardo rows."""

from __future__ import annotations

import hashlib
import json
import logging

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

from experiments.seed_rollouts.agentic.teachers import teachers
from experiments.seed_rollouts.ricardo_bindings.config import PREFIX, SCAN_DIR
from experiments.seed_rollouts.ricardo_bindings.environments import environment_document

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ricardo-proof-v4")

POOL = f"{PREFIX}/seed_tasks.filtered.mode.parquet"
BINDINGS_V4 = f"{SCAN_DIR}/bindings_v4.parquet"
PROOF_DIR = f"{SCAN_DIR}/proof_v4"
POOL_OUT = f"{PROOF_DIR}/pool.parquet"
REPORT_OUT = f"{PROOF_DIR}/proof_v4_report.json"

GROUPS: dict[str, dict[str, object]] = {
    "terminal_bench_v4": {
        "split": "terminal_bench",
        "keys": ["ricardo_stage_3:318314", "ricardo_stage_3:318507"],
    },
    "tb_science_lite_v4": {
        "split": "tb_science_lite",
        "keys": ["ricardo_stage_3:312242", "ricardo_stage_3:312437"],
    },
    "gdpval_v4": {
        "split": "gdpval",
        "keys": ["ricardo_stage_3:67313", "ricardo_stage_3:79733"],
    },
    "swebench_science_v4": {
        "split": "swebench_science",
        "keys": ["ricardo_stage_3:307408", "ricardo_stage_3:307485"],
    },
    "deepswe_v4": {
        "split": "deepswe",
        "keys": ["ricardo_stage_3:27600", "ricardo_stage_3:27607"],
    },
    "swebench_pro_v4": {
        "split": "swebench_pro",
        "keys": ["ricardo_stage_3:300496", "ricardo_stage_3:300542"],
    },
    "paperbench_fix": {
        "split": "paperbench",
        "keys": ["ricardo_stage_3:199078", "ricardo_stage_3:199140"],
        "env_override": "minimal_paperbench",
    },
}


def _read_rows(fs, path: str, keys: set[str] | None = None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with fs.open(path, "rb") as stream:
        pf = pq.ParquetFile(stream)
        for batch in pf.iter_batches(batch_size=32768):
            for row in batch.to_pylist():
                key = row.get("POOL_TASK_KEY")
                if keys is None or key in keys:
                    out[key] = row
    return out


def main() -> None:
    fs, _ = filesystem_for(PREFIX)
    all_keys = {key for spec in GROUPS.values() for key in spec["keys"]}
    bindings = _read_rows(fs, BINDINGS_V4, all_keys)
    base_rows = _read_rows(fs, POOL, all_keys)
    missing = all_keys - bindings.keys()
    if missing:
        raise KeyError(f"bindings_v4 lacks {sorted(missing)}")
    missing_pool = all_keys - base_rows.keys()
    if missing_pool:
        raise KeyError(f"pool lacks {sorted(missing_pool)}")

    teacher = teachers()["deepseek-v4.1-flash-1214"]
    added = [("VERIFIER_RESOURCES", pa.string()), ("OUTPUT_PATHS", pa.string()), ("ANSWER_TYPE", pa.string())]
    pool_rows: list[dict] = []
    group_manifest_paths: dict[str, str] = {}
    group_report: dict[str, dict] = {}
    for _group, spec in GROUPS.items():
        keys = list(spec["keys"])
        for key in keys:
            base = dict(base_rows[key])
            binding = bindings[key]
            env_text = binding["ENVIRONMENT"]
            if spec.get("env_override") == "minimal_paperbench":
                doc = environment_document("ricardo-ml")
                doc["working_directory"] = "/app"
                env_text = json.dumps(doc, sort_keys=True)
            files = binding.get("ENVIRONMENT_FILES")
            if not files:
                files = "{}"
            base.update(
                {
                    "ENVIRONMENT": env_text,
                    "ENVIRONMENT_FILES": files,
                    "GRADER": binding.get("GRADER") or base.get("GRADER"),
                    "TASK": str(base["TASK"]),
                    "MODE": "agentic",
                    "MODE_BASIS": "blueprint_ready",
                    "BENCHMARK": spec["split"],
                    "VERIFIER_RESOURCES": None,
                    "OUTPUT_PATHS": binding.get("OUTPUT_PATHS_JSON") or "[]",
                    "ANSWER_TYPE": "text",
                }
            )
            pool_rows.append(base)

    with fs.open(POOL, "rb") as stream:
        base_schema = pq.read_schema(stream)
    extra = [(name, kind) for name, kind in added if name not in base_schema.names]
    extended = pa.schema([*base_schema, *[pa.field(name, kind) for name, kind in extra]])
    table = pa.Table.from_pylist(pool_rows, schema=extended)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    payload = sink.getvalue().to_pybytes()
    with fs.open(POOL_OUT, "wb") as stream:
        stream.write(payload)
    revision = hashlib.sha256(payload).hexdigest()
    log.info("wrote proof pool %s revision %s rows=%d", POOL_OUT, revision, len(pool_rows))

    for group, spec in GROUPS.items():
        keys = list(spec["keys"])
        shard = {
            "shard_id": f"pilot-ricardo-v4-{group}",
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
            "pool": POOL_OUT,
            "pool_revision": revision,
            "endpoint": "/serve/teacher-deepseek",
        }
        path = f"{PROOF_DIR}/manifests/{group}.parquet"
        with fs.open(path, "wb") as stream:
            pq.write_table(pa.Table.from_pylist([shard]), stream)
        group_manifest_paths[group] = path
        group_report[group] = {
            "split": spec["split"],
            "task_keys": keys,
            "task_ids": [str(base_rows[key]["TASK_ID"]) for key in keys],
            "manifest": path,
            "file_counts": {key: len(json.loads(bindings[key].get("ENVIRONMENT_FILES") or "{}")) for key in keys},
            "env_override": spec.get("env_override"),
        }

    report = {
        "pool": POOL_OUT,
        "pool_revision": revision,
        "manifests": group_manifest_paths,
        "groups": group_report,
    }
    with fs.open(REPORT_OUT, "wb") as stream:
        stream.write(json.dumps(report, indent=1, sort_keys=True).encode("utf-8"))
    log.info("wrote report %s", REPORT_OUT)


if __name__ == "__main__":
    main()
