# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Classify every TaskTrove MultiChallenge task against the three repair patterns with the #155 teacher.

Runs as an in-region Iris CPU task in ``cw-rno2a`` (the region that serves ``/serve/teacher-deepseek``).
It downloads the pinned ``tasks.parquet`` for both configs, asks
``teacher-deepseek-v4.1-flash-1214`` about each task's hidden checklist, applies the deterministic
repair decision, and writes every decision beside the model and checkpoint it came from.

The concurrency stays at ``CONCURRENCY`` in-flight requests, well under the teacher's production
placement, so the #155 rollout throughput is not cut. Progress is checkpointed to the artifact path
every ``CHECKPOINT_EVERY`` classified tasks so a preemption loses only the current batch.
"""

import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.pipeline.models import ImportRejection

from experiments.post_training.task_curation.datasets.tasktrove.archives import TASKTROVE_REPO, TASKTROVE_REVISION
from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import unpack_task_binary
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.artifacts import RNO2A_ARTIFACT_ROOT
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.qc import (
    QC_ENDPOINT,
    QC_JUDGE_SPEC_ID,
    QC_MODEL,
    QC_REVISION,
)
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.repair import (
    TaskClassification,
    classification_prompt,
    decide_repair,
    parse_classification,
    unclassified,
)
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.sources import (
    CONFIG,
    VANILLA_CONFIG,
    TaskMaterial,
    task_material,
)
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.teacher import TeacherPool

CONFIGS = (CONFIG, VANILLA_CONFIG)
CONCURRENCY = 14
"""In-flight classifier requests, spread across every teacher replica; production allows 28 per stream."""
MAX_ATTEMPTS = 3
REQUEST_TIMEOUT = 240.0
MAX_COMPLETION_TOKENS = 1600
RETRY_COMPLETION_TOKENS = 3200
CHECKPOINT_EVERY = 100


def classify(pool: TeacherPool, material: TaskMaterial) -> TaskClassification:
    """One task's classification, retried with the parse error so the model can correct its reply."""
    prompt = classification_prompt(material.conversation, material.criteria)
    problem = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        content = (
            prompt
            if not problem
            else f"{prompt}\n\nYour previous reply was rejected: {problem}\nReturn only the JSON object."
        )
        try:
            reply = pool.pick().chat.completions.create(
                model=QC_MODEL,
                messages=[{"role": "user", "content": content}],
                temperature=0.0,
                max_tokens=MAX_COMPLETION_TOKENS if attempt == 1 else RETRY_COMPLETION_TOKENS,
                extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
            )
            return parse_classification(reply.choices[0].message.content or "", len(material.criteria))
        except ValueError as error:
            problem = f"{type(error).__name__}: {error}"
        except Exception as error:
            problem = f"transport {type(error).__name__}: {error}"
            time.sleep(min(30.0, 2.0**attempt))
    return unclassified(problem)


def config_rows(config: str) -> list[dict[str, Any]]:
    """Every decoded row of one config, ordered by archive path for a stable panel."""
    local = hf_hub_download(
        repo_id=TASKTROVE_REPO,
        repo_type="dataset",
        filename=f"{config}/tasks.parquet",
        revision=TASKTROVE_REVISION,
    )
    return sorted(pq.read_table(local).to_pylist(), key=lambda row: row["path"])


def write_artifact(path: str, receipt: dict[str, Any]) -> None:
    StoragePath(path).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


def classify_config(pool: TeacherPool, config: str, receipt: dict[str, Any], output: str) -> dict[str, Any]:
    rows = config_rows(config)
    materials: list[TaskMaterial] = []
    rejected: Counter[str] = Counter()
    for row in rows:
        material = task_material(unpack_task_binary(row, None), config)
        if isinstance(material, ImportRejection):
            rejected[material.reason] += 1
            continue
        materials.append(material)
    print(f"[classify] {config}: {len(rows)} rows, {len(materials)} classifiable, rejected={dict(rejected)}", flush=True)

    started = time.time()
    decisions: dict[str, dict[str, Any]] = {}
    stats: Counter[str] = Counter()
    done = 0
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
        futures = {executor.submit(classify, pool, material): material for material in materials}
        for future in as_completed(futures):
            material = futures[future]
            classification = future.result()
            decision = decide_repair(material.path, material.criteria, classification)
            stats["classified"] += 1
            if classification.unclassified:
                stats["unclassified"] += 1
            for finding in classification.findings:
                if finding.verdict.value != "ok":
                    stats[f"flagged:{finding.verdict.value}"] += 1
            if classification.missing_history_reason is not None:
                stats["flagged:missing_history"] += 1
            if decision is None:
                stats["kept_clean"] += 1
            else:
                decisions[material.path] = decision.document()
                stats["repaired" if not decision.discarded else "discarded"] += 1
                stats[f"action:{decision.action.value}"] += 1
                stats[f"pattern:{decision.pattern.value}"] += 1
            done += 1
            if done % 25 == 0 or done == len(materials):
                rate = done / max(1.0, time.time() - started)
                print(
                    f"[classify] {config}: {done}/{len(materials)} in {time.time() - started:.0f}s "
                    f"({rate:.2f}/s) {dict(sorted(stats.items()))}",
                    flush=True,
                )
            if done % CHECKPOINT_EVERY == 0:
                receipt["configs"][config] = {
                    "config": config,
                    "rows": len(rows),
                    "classifiable": len(materials),
                    "rejected": dict(rejected),
                    "partial": True,
                    "stats": dict(sorted(stats.items())),
                    "tasks": dict(sorted(decisions.items())),
                }
                write_artifact(output, receipt)

    elapsed = round(time.time() - started, 1)
    if stats["unclassified"] > 0.05 * max(1, len(materials)):
        raise RuntimeError(f"{config}: {stats['unclassified']} unclassified tasks in {len(materials)}")
    print(f"[classify] DONE {config} in {elapsed}s: {dict(sorted(stats.items()))}", flush=True)
    return {
        "config": config,
        "rows": len(rows),
        "classifiable": len(materials),
        "rejected": dict(rejected),
        "elapsed_seconds": elapsed,
        "stats": dict(sorted(stats.items())),
        "tasks": dict(sorted(decisions.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=CONFIGS, action="append", help="Classify only these configs.")
    parser.add_argument("--endpoint", default=QC_ENDPOINT, help="Teacher endpoint name to classify against.")
    parser.add_argument("--merge", action="append", default=[], help="Merge these finished artifacts into --output.")
    parser.add_argument("--output", default=f"{RNO2A_ARTIFACT_ROOT}/classifications.json")
    args = parser.parse_args()
    configure_coreweave_s3()
    if args.merge:
        merged = None
        for path in args.merge:
            record = json.loads(StoragePath(path).read_text())
            if merged is None:
                merged = record
            else:
                merged["configs"].update(record["configs"])
        assert merged is not None
        write_artifact(args.output, merged)
        print(f"merged={args.merge} -> {args.output}", flush=True)
        print("MERGE OK", flush=True)
        return
    configs = tuple(args.config) if args.config else CONFIGS
    teacher = TeacherPool(endpoint=args.endpoint, timeout=REQUEST_TIMEOUT)
    bases = teacher.bases
    receipt: dict[str, Any] = {
        "schema": 1,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tasktrove": {"repo": TASKTROVE_REPO, "revision": TASKTROVE_REVISION},
        "model": {
            "served": QC_MODEL,
            "repo": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            "revision": QC_REVISION,
            "endpoint": args.endpoint,
            "replicas": bases,
            "concurrency": CONCURRENCY,
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
            "reasoning_effort": "low",
            "judge_spec": QC_JUDGE_SPEC_ID,
        },
        "configs": {},
    }
    for config in configs:
        receipt["configs"][config] = classify_config(teacher, config, receipt, args.output)
        write_artifact(args.output, receipt)
    encoded = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    write_artifact(args.output, receipt)
    print(f"artifact={args.output} sha256={hashlib.sha256(encoded.encode()).hexdigest()}", flush=True)
    print("CLASSIFY OK", flush=True)


if __name__ == "__main__":
    main()
