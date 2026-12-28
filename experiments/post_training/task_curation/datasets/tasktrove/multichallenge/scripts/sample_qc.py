# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the pinned SAMPLE QC over the published repaired MultiChallenge releases.

Runs as an in-region Iris CPU task. It reads each private release back, draws a deterministic
100-task panel per source, asks the pinned ``multichallenge.qc.QC_JUDGE`` contract
(``deepseek-v4.1-flash-1214`` on the #155 teacher endpoint) whether any of the three defects remains,
and writes both the summary counts and one finding per non-good task.

A record is valid only when its reviewer is ``QC_JUDGE_SPEC_ID``. A panel that returns more than 5%
unknown verdicts fails the run, so no receipt is written from an unanswered review.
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
from taskcompendium.models import TaskSpec
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.artifacts import RNO2A_ARTIFACT_ROOT
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.qc import (
    QC_ENDPOINT,
    QC_JUDGE,
    QC_JUDGE_SPEC_ID,
    QC_MODEL,
    QC_REVISION,
    judge_reference,
)
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.repair import (
    RepairPattern,
    json_object,
)
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.scripts.release import (
    RELEASE_REPOS,
    hugging_face_token,
)
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.sources import CONTEXT_FILE
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.teacher import TeacherPool

SAMPLE_SIZE = 100
CONCURRENCY = 6
MAX_ATTEMPTS = 3
DEFAULT_ARTIFACT = f"{RNO2A_ARTIFACT_ROOT}/classifications.json"
VERDICT_ORDER = ("unknown", "good", "some_issues", "bad")
PATTERNS = frozenset(pattern.value for pattern in RepairPattern)


def panel(config: str, revisions: dict[str, str], token: str) -> list[TaskSpec]:
    local = hf_hub_download(
        repo_id=RELEASE_REPOS[config],
        filename="tasks.parquet",
        revision=revisions[config],
        repo_type="dataset",
        token=token,
    )
    rows = pq.read_table(local).to_pylist()
    rows.sort(key=lambda row: hashlib.sha256(row["task_id"].encode()).hexdigest())
    return [TaskSpec.model_validate_json(row["task_spec"]) for row in rows[:SAMPLE_SIZE]]


def task_view(task: TaskSpec) -> tuple[str, tuple[str, ...], str]:
    """The solver prompt, the repaired checklist and the judge's reference transcript."""
    prompt = task.context.events[0]
    criteria = tuple(str(value) for value in getattr(task.grader, "parameters", {}).get("criteria", ()))
    context = next(
        (resource for resource in task.resources.verifier if resource.path == CONTEXT_FILE),
        None,
    )
    transcript = resource_bytes(context).decode("utf-8", "replace") if context is not None else ""
    return str(getattr(prompt, "content", "")), criteria, transcript


def audit_prompt(criteria: tuple[str, ...], transcript: str) -> str:
    numbered = "\n".join(f"[{index}] {criterion}" for index, criterion in enumerate(criteria))
    return f"""CONVERSATION:
{transcript}

CHECKLIST:
{numbered}"""


def parse_audit(text: str, criteria_count: int) -> dict[str, Any]:
    document = json_object(text)
    verdict = str(document.get("verdict", "")).strip().lower()
    if verdict not in VERDICT_ORDER:
        raise ValueError(f"QC verdict {verdict!r} is not one of {VERDICT_ORDER}")
    entries = document.get("criteria")
    if not isinstance(entries, list) or len(entries) != criteria_count:
        raise ValueError(f"QC reply must hold {criteria_count} criteria entries")
    patterns = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each QC criterion entry must be an object")
        index = entry.get("index")
        if not isinstance(index, int) or isinstance(index, bool):
            raise ValueError(f"QC criterion index {index!r} must be an integer")
        pattern = str(entry.get("pattern", "")).strip().lower()
        if pattern not in PATTERNS | {"none"}:
            raise ValueError(f"unknown QC pattern {pattern!r}")
        patterns.append({"index": index, "pattern": pattern, "reason": str(entry.get("reason") or "").strip()})
    patterns.sort(key=lambda entry: entry["index"])
    indices = [entry["index"] for entry in patterns]
    if indices != list(range(criteria_count)):
        expected = list(range(criteria_count))
        raise ValueError(f"QC criteria must cover each checklist index exactly once: expected {expected}, got {indices}")
    missing = document.get("missing_history") or {}
    flag = bool(missing.get("flag")) if isinstance(missing, dict) else False
    return {
        "verdict": verdict,
        "criteria": patterns,
        "missing_history": {
            "flag": flag,
            "reason": str(missing.get("reason") or "").strip() if isinstance(missing, dict) else "",
        },
        "summary": str(document.get("summary") or "").strip(),
    }


def review(pool: TeacherPool, task: TaskSpec) -> dict[str, Any]:
    _, criteria, transcript = task_view(task)
    request = audit_prompt(criteria, transcript)
    problem = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        content = (
            request
            if not problem
            else f"{request}\n\nYour previous reply was rejected: {problem}\nReturn only the JSON object."
        )
        try:
            reply = pool.pick().chat.completions.create(
                model=QC_MODEL,
                messages=[{"role": "system", "content": QC_JUDGE.system_prompt}, {"role": "user", "content": content}],
                temperature=0.0,
                max_tokens=QC_JUDGE.max_completion_tokens,
                extra_body={"chat_template_kwargs": {"reasoning_effort": QC_JUDGE.reasoning_effort}},
            )
            text = reply.choices[0].message.content or ""
        except Exception as error:
            problem = f"transport {type(error).__name__}: {error}"
            time.sleep(min(30.0, 2.0**attempt))
            continue
        try:
            return parse_audit(text, len(criteria))
        except ValueError as error:
            print(
                f"[qc] {task.id}: rejected reply ({error}) finish={reply.choices[0].finish_reason} raw={text[:400]!r}",
                flush=True,
            )
            problem = f"{type(error).__name__}: {error}"
    raise RuntimeError(f"QC did not return a parseable audit after {MAX_ATTEMPTS} attempts: {problem}")


def raise_verdict(verdict: str, patterns: list[dict[str, Any]], missing_history: bool) -> str:
    """A flagged criterion or a reported missing history is at least ``some_issues``."""
    flagged = missing_history or any(entry["pattern"] != "none" for entry in patterns)
    if flagged and VERDICT_ORDER.index(verdict) < VERDICT_ORDER.index("some_issues"):
        return "some_issues"
    return verdict


def run_config(pool: TeacherPool, config: str, revisions: dict[str, str], token: str) -> dict[str, Any]:
    tasks = panel(config, revisions, token)
    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
        futures = {executor.submit(review, pool, task): task for task in tasks}
        for done, future in enumerate(as_completed(futures), start=1):
            task = futures[future]
            try:
                audit = future.result()
            except Exception as error:
                audit = {
                    "verdict": "unknown",
                    "criteria": [],
                    "missing_history": {"flag": False, "reason": ""},
                    "summary": f"reviewer unavailable: {type(error).__name__}: {error}",
                }
            audit["verdict"] = raise_verdict(audit["verdict"], audit["criteria"], audit["missing_history"]["flag"])
            results[task.id] = audit
            if done % 10 == 0 or done == len(tasks):
                print(f"[qc] {config}: {done}/{len(tasks)} reviewed", flush=True)
    verdicts = Counter(audit["verdict"] for audit in results.values())
    pattern_counts = Counter(
        entry["pattern"] for audit in results.values() for entry in audit["criteria"] if entry["pattern"] != "none"
    )
    issue_ids = [task_id for task_id, audit in results.items() if audit["verdict"] != "good"]
    findings = [
        {
            "task_id": task_id,
            "verdict": results[task_id]["verdict"],
            "summary": results[task_id]["summary"],
            "missing_history": results[task_id]["missing_history"],
            "criteria": [entry for entry in results[task_id]["criteria"] if entry["pattern"] != "none"],
        }
        for task_id in issue_ids
    ]
    missing = sum(1 for audit in results.values() if audit["missing_history"]["flag"])
    flagged = sum(1 for audit in results.values() if any(entry["pattern"] != "none" for entry in audit["criteria"]))
    print(
        f"[qc] {config}: panel={len(tasks)} verdicts={dict(verdicts)} patterns={dict(pattern_counts)} "
        f"flagged_tasks={flagged} missing_history={missing}",
        flush=True,
    )
    if verdicts.get("unknown", 0) > 0.05 * len(tasks):
        raise RuntimeError(f"{config}: {verdicts['unknown']} unknown QC verdicts in {len(tasks)}")
    return {
        "config": config,
        "release": f"{RELEASE_REPOS[config]}@{revisions[config]}",
        "sample_size": len(tasks),
        "judge": judge_reference(),
        "verdict_counts": dict(verdicts),
        "issue_count": len(findings),
        "pattern_counts": dict(pattern_counts),
        "missing_history_tasks": missing,
        "flagged_tasks": flagged,
        "findings": findings,
        "panel": [task.id for task in tasks],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classifications", default=DEFAULT_ARTIFACT)
    parser.add_argument("--config", choices=tuple(RELEASE_REPOS), action="append", help="Review only these configs.")
    parser.add_argument("--endpoint", default=QC_ENDPOINT, help="Teacher endpoint name to review against.")
    parser.add_argument("--receipts", default=f"{RNO2A_ARTIFACT_ROOT}/release-receipt.json")
    parser.add_argument("--output", default=f"{RNO2A_ARTIFACT_ROOT}/qc-sample.json")
    args = parser.parse_args()
    configure_coreweave_s3()
    token = hugging_face_token()
    print(f"[qc] reading classifications {args.classifications}", flush=True)
    artifact = json.loads(StoragePath(args.classifications).read_text())
    print(f"[qc] reading release receipt {args.receipts}", flush=True)
    releases = json.loads(StoragePath(args.receipts).read_text())["releases"]
    configs = tuple(args.config) if args.config else tuple(RELEASE_REPOS)
    revisions = {config: releases[config]["revision"] for config in configs}
    print(f"[qc] resolving teacher {args.endpoint}", flush=True)
    teacher = TeacherPool(endpoint=args.endpoint, timeout=300.0)
    bases = teacher.bases
    receipt: dict[str, Any] = {
        "schema": 1,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reviewer": {
            "spec_id": QC_JUDGE_SPEC_ID,
            "served": QC_MODEL,
            "repo": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            "revision": QC_REVISION,
            "endpoint": args.endpoint,
            "replicas": bases,
        },
        "classification_artifact": hashlib.sha256(json.dumps(artifact, sort_keys=True).encode()).hexdigest(),
        "configs": {config: run_config(teacher, config, revisions, token) for config in configs},
    }
    output = StoragePath(args.output)
    if output.exists():
        existing = json.loads(output.read_text())
        existing.setdefault("configs", {}).update(receipt["configs"])
        receipt = existing
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    for config, summary in receipt["configs"].items():
        print(
            f"[qc] {config}: verdict={summary['verdict_counts']} findings={summary['issue_count']} "
            f"patterns={summary['pattern_counts']}",
            flush=True,
        )
    print(f"qc_receipt={args.output} judge_spec={QC_JUDGE_SPEC_ID}", flush=True)
    print("QC OK", flush=True)


if __name__ == "__main__":
    main()
