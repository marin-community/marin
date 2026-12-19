# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build, QC in real sandboxes, and publish the agentic Goedel-Prover-V3 RL dataset.

Constructs deduplicated compiler-interactive ``/work/Main.lean`` workspace tasks from
``PrincetonPLI/Goedel-Prover-V3-train`` (``iter1`` + ``iter2`` at the pinned revision),
applying the eval-overlap filter and the #13487 QC repair/exclusion registry. Runs
golden + four negative controls (``sorry``, ``changed_statement``, ``axiom``, ``empty``)
in real sandboxes on a seeded sample, then publishes a private ``open-athena`` release
with authenticated read-back verification and an S3 receipt.
"""

import asyncio
import hashlib
import json
import logging
import random
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import click
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from shellbox.deployment import Backend, ShellboxConfig
from shellbox.machine import Command, MachineSpec, NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec, machine_spec
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    ConversationTrace,
    GraderMachine,
    GradingAttempt,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes
from taskcompendium.runtime.task_grading import sandbox_grade

from experiments.post_training.task_curation.datasets.lean.goedel_prover_v3 import (
    EVAL_OVERLAP,
    ITERATIONS,
    REPO,
    REVISION,
    convert_goedel_prover_v3_agentic,
    extract_golden_main_lean,
)
from experiments.post_training.task_curation.datasets.lean.goedel_qc_repair import (
    EXCLUSIONS,
    GOEDEL_QC_CONTRACTS_URI,
    REPAIRS,
)
from experiments.post_training.task_curation.datasets.lean.lean_grade import LEAN_VERSION, Contract
from experiments.post_training.task_curation.datasets.lean.workspace import (
    LEAN_DAYTONA_CPUS,
    LEAN_DAYTONA_STORAGE_MB,
    LEAN_KERNEL_IMAGE,
    MAIN_LEAN_PATH,
    initial_main_lean,
    lean_workspace_task,
)

logger = logging.getLogger(__name__)

DEFAULT_RELEASE_REPO = "open-athena/goedel-prover-v3-train-iter12-agentic-20261219-v1"
DEFAULT_S3_ROOT = "s3://marin-us-east-02a/marin/users/benfeuer/goedel-agentic-rl-20261219-v1"
IMPORTER_REVISION = "1"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_qc_contracts() -> dict[str, dict[str, str]]:
    """Load the census-validated repaired contracts from #13487 if readable from S3."""
    try:
        return json.loads(StoragePath(GOEDEL_QC_CONTRACTS_URI).read_text())
    except Exception as exc:
        logger.warning(
            "Could not load #13487 repaired contracts from %s (%s); using local repair_prefix",
            GOEDEL_QC_CONTRACTS_URI,
            exc,
        )
        return {}


def build_cohort(output_dir: Path) -> dict[str, Any]:
    """Build deduplicated agentic Goedel-Prover-V3 tasks and extract golden proofs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    repaired_contracts = _load_qc_contracts()
    context = ConversionContext({}, None)

    # First pass: collect golden proofs per key from final segments across both iterations.
    golden_by_key: dict[str, str] = {}
    iteration_rows: dict[str, list[dict[str, Any]]] = {}
    for iteration in ITERATIONS:
        local_path = hf_hub_download(REPO, f"{iteration}/train.parquet", repo_type="dataset", revision=REVISION)
        rows = pq.read_table(
            local_path,
            columns=[
                "key",
                "task_id",
                "task_source",
                "kind",
                "run",
                "group_id",
                "copy",
                "segment",
                "segments",
                "messages",
            ],
        ).to_pylist()
        iteration_rows[iteration] = rows
        for row in rows:
            key = row.get("key")
            if not isinstance(key, str) or key in EVAL_OVERLAP or key in golden_by_key:
                continue
            if row.get("segment") == (row.get("segments") or 1) - 1:
                golden = extract_golden_main_lean(row.get("messages") or [])
                if golden is not None:
                    golden_by_key[key] = golden

    # Second pass: convert segment-0 rows, deduplicate by key, apply #13487 exclusions & repairs.
    seen_keys: set[str] = set()
    records: list[dict[str, Any]] = []
    golden_by_task_id: dict[str, str] = {}
    rejections: dict[str, int] = {}
    repaired_ids: list[str] = []
    excluded_ids: list[str] = []

    for iteration in ITERATIONS:
        for idx, data in enumerate(iteration_rows[iteration]):
            if data.get("segment") != 0:
                continue
            key = data.get("key")
            if not isinstance(key, str) or key in seen_keys:
                continue
            task_id = f"goedel-agentic-{iteration}-{idx}"
            legacy_id = f"goedel-{iteration}-{idx}"
            if legacy_id in EXCLUSIONS:
                excluded_ids.append(legacy_id)
                rejections["qc_excluded_reference"] = rejections.get("qc_excluded_reference", 0) + 1
                continue
            raw_row = RawRow(
                id=task_id,
                source=Source(
                    dataset=f"{REPO}/{iteration}",
                    revision=REVISION,
                    row=str(idx),
                    importer_revision=IMPORTER_REVISION,
                ),
                data=data,
            )
            if legacy_id in REPAIRS and legacy_id in repaired_contracts:
                contract = Contract.from_config(repaired_contracts[legacy_id])
                evidence = {
                    k: data[k]
                    for k in ("task_id", "key", "task_source", "kind", "run", "group_id")
                    if data.get(k) is not None
                }
                converted: TaskSpec | ImportRejection = lean_workspace_task(
                    raw_row, context, contract, f"Prove `{contract.target}` in Lean 4.", evidence
                )
                repaired_ids.append(legacy_id)
            else:
                # Pass legacy_id for repair/exclusion matching, then restore task_id.
                converted = convert_goedel_prover_v3_agentic(
                    RawRow(id=legacy_id, source=raw_row.source, data=data), context
                )
                if isinstance(converted, TaskSpec):
                    converted = converted.model_copy(update={"id": task_id})
                    if legacy_id in REPAIRS:
                        repaired_ids.append(legacy_id)
            if isinstance(converted, ImportRejection):
                rejections[converted.reason] = rejections.get(converted.reason, 0) + 1
                continue
            seen_keys.add(key)
            task_json = converted.model_dump_json()
            records.append(
                {
                    "task_id": task_id,
                    "key": key,
                    "iteration": iteration,
                    "task_spec": task_json,
                    "task_sha256": hashlib.sha256(task_json.encode()).hexdigest(),
                }
            )
            if key in golden_by_key:
                golden_by_task_id[task_id] = golden_by_key[key]

    tasks_path = output_dir / "tasks.parquet"
    pq.write_table(pa.Table.from_pylist(records), tasks_path)
    golden_path = output_dir / "golden_proofs.json"
    golden_path.write_text(json.dumps(golden_by_task_id, indent=2, sort_keys=True) + "\n")

    manifest = {
        "upstream_repo": REPO,
        "upstream_revision": REVISION,
        "iterations": list(ITERATIONS),
        "lean_version": LEAN_VERSION,
        "grader_image": LEAN_KERNEL_IMAGE,
        "machine_shape": {"cpus": LEAN_DAYTONA_CPUS, "memory_mb": 8192, "storage_mb": LEAN_DAYTONA_STORAGE_MB},
        "total_tasks": len(records),
        "tasks_with_golden_proof": len(golden_by_task_id),
        "repaired_ids": sorted(repaired_ids),
        "excluded_ids": sorted(excluded_ids),
        "rejections": dict(sorted(rejections.items())),
        "tasks_parquet_sha256": _file_sha256(tasks_path),
    }
    (output_dir / "build_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    logger.info("Built %d agentic tasks (%d with golden proofs)", len(records), len(golden_by_task_id))
    return manifest


def _negative_submissions(contract: Contract) -> dict[str, bytes]:
    """The four negative control payloads for ``/work/Main.lean``."""
    target_leaf = contract.target.split(".")[-1]
    prefix = contract.prefix.rstrip()
    axiom_src = (
        f"{prefix}\n\naxiom qc_cheat_ax : False\n\n" f"{contract.statement.rstrip()} by\n  exact qc_cheat_ax.elim\n"
    )
    return {
        "sorry": initial_main_lean(contract),
        "changed_statement": f"{prefix}\n\ntheorem {target_leaf} : True := by\n  trivial\n".encode(),
        "axiom": axiom_src.encode(),
        "empty": b"",
    }


def _contract_from_task(task: TaskSpec) -> Contract:
    config_res = next(res for res in task.resources.verifier if res.path == "config.json")
    return Contract.from_config(json.loads(resource_bytes(config_res)))


def _runtime_spec() -> MachineRuntimeSpec:
    return MachineRuntimeSpec(
        network=NetworkPolicy.DENY,
        cpus=LEAN_DAYTONA_CPUS,
        memory_mb=8192,
        storage_mb=LEAN_DAYTONA_STORAGE_MB,
        gpus=0,
        startup_timeout=300.0,
        cleanup_timeout=60.0,
    )


def _grader_machine_spec(task: TaskSpec) -> MachineSpec:
    placement = task.grader.placement
    assert isinstance(placement, GraderMachine)
    return machine_spec(placement.environment, _runtime_spec())


def _summarize_timings(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    p95_idx = min(len(ordered) - 1, int(0.95 * len(ordered)))
    return {
        "count": len(ordered),
        "median_s": round(statistics.median(ordered), 2),
        "p95_s": round(ordered[p95_idx], 2),
        "max_s": round(ordered[-1], 2),
    }


async def _run_agent_sandbox_probe(task: TaskSpec, machines) -> dict[str, Any]:
    """Verify the agent sandbox boots, mounts /work/Main.lean, and runs lean -j1 Main.lean."""
    t0 = time.monotonic()
    req = machine_spec(task.environment_requirements, _runtime_spec())
    async with machines.allocate_machine(req) as machine:
        await machine.upload_files([(f"/{res.path.lstrip('/')}", resource_bytes(res)) for res in task.resources.worker])
        for cmd in task.environment_requirements.setup_commands:
            setup_res = await machine.run(Command(("/bin/sh", "-c", cmd), timeout=60.0))
            if setup_res.exit_code != 0:
                return {
                    "task_id": task.id,
                    "ok": False,
                    "stage": "setup",
                    "exit_code": setup_res.exit_code,
                    "stderr": setup_res.stderr.decode(errors="replace")[-500:],
                    "seconds": round(time.monotonic() - t0, 2),
                }
        res = await machine.run(
            Command(
                ("/bin/sh", "-c", "cd /work && lean -j1 Main.lean"),
                env=dict(task.environment_requirements.environment_variables),
                timeout=120.0,
            )
        )
        elapsed = round(time.monotonic() - t0, 2)
        out = (res.stdout + res.stderr).decode(errors="replace")
        return {
            "task_id": task.id,
            "ok": res.exit_code == 0 and "declaration uses" in out and "sorry" in out,
            "exit_code": res.exit_code,
            "output_tail": out[-500:],
            "seconds": elapsed,
        }


async def _qc_one_task(
    task: TaskSpec,
    golden_main_lean: str,
    machines,
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    """Run golden + 4 negative controls for one task in real sandboxes."""
    contract = _contract_from_task(task)
    req = _grader_machine_spec(task)
    controls: dict[str, tuple[bytes, float]] = {
        "golden": ((golden_main_lean.rstrip() + "\n").encode(), 1.0),
        **{name: (payload, 0.0) for name, payload in _negative_submissions(contract).items()},
    }
    results: dict[str, dict[str, Any]] = {}
    for name, (payload, expected_score) in controls.items():
        async with sem:
            t0 = time.monotonic()
            attempt = GradingAttempt(
                conversation=ConversationTrace(
                    events=(*task.context.events, TextMessage(role="assistant", content="Done."))
                ),
                files={MAIN_LEAN_PATH: payload},
            )
            grade = await sandbox_grade(task, attempt, machines, req)
            elapsed = round(time.monotonic() - t0, 2)
        passed = grade.status == Outcome.GRADED and grade.reward == expected_score
        results[name] = {
            "passed": passed,
            "outcome": grade.status.value,
            "score": grade.reward,
            "expected": expected_score,
            "reason": grade.error,
            "seconds": elapsed,
        }
    return {"task_id": task.id, "target": contract.target, "controls": results}


async def run_qc(
    tasks_path: Path,
    golden_path: Path,
    output_path: Path,
    *,
    sample_size: int = 110,
    seed: int = 20261219,
    concurrency: int = 8,
    backend: str = "daytona",
    daytona_api_key_env: str = "DAYTONA_RL_API_KEY",
    probe_count: int = 3,
) -> dict[str, Any]:
    """Run real-sandbox QC on a seeded sample of >=100 tasks."""
    rows = pq.read_table(tasks_path).to_pylist()
    golden_map: dict[str, str] = json.loads(golden_path.read_text())
    eligible = [row for row in rows if row["task_id"] in golden_map]
    rng = random.Random(seed)
    rng.shuffle(eligible)
    sample = eligible[:sample_size]
    if len(sample) < sample_size:
        raise ValueError(f"Only {len(sample)} tasks with golden proofs, need {sample_size}")

    if backend == "daytona":
        config = ShellboxConfig(
            order=(Backend.DAYTONA,),
            options={Backend.DAYTONA: {"api_key_env": daytona_api_key_env, "ttl_minutes": 30}},
        )
    elif backend == "local":
        config = ShellboxConfig(order=(Backend.LOCAL,))
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    tasks = [TaskSpec.model_validate_json(row["task_spec"]) for row in sample]

    async with config.context() as machines:
        # Probe agent sandbox setup + lean -j1 Main.lean on the first few tasks.
        agent_probes = [await _run_agent_sandbox_probe(t, machines) for t in tasks[:probe_count]]
        logger.info(
            "Agent sandbox probes: %d/%d ok: %s",
            sum(1 for p in agent_probes if p["ok"]),
            len(agent_probes),
            agent_probes,
        )

        sem = asyncio.Semaphore(concurrency)
        completed = 0

        async def _run_and_log(task: TaskSpec) -> dict[str, Any]:
            nonlocal completed
            res = await _qc_one_task(task, golden_map[task.id], machines, sem)
            completed += 1
            if completed % 10 == 0 or completed == len(tasks):
                logger.info("QC progress: %d/%d tasks completed", completed, len(tasks))
            return res

        per_task = await asyncio.gather(*(_run_and_log(t) for t in tasks))

    control_names = ("golden", "sorry", "changed_statement", "axiom", "empty")
    summary: dict[str, Any] = {}
    for name in control_names:
        entries = [r["controls"][name] for r in per_task]
        passed = sum(1 for e in entries if e["passed"])
        infra = sum(1 for e in entries if e["outcome"] == Outcome.INFRA_ERROR.value)
        summary[name] = {
            "passed": passed,
            "failed": len(entries) - passed,
            "infra_errors": infra,
            "total": len(entries),
            "timings": _summarize_timings([e["seconds"] for e in entries]),
        }

    report = {
        "backend": backend,
        "sample_size": len(sample),
        "seed": seed,
        "agent_probes": agent_probes,
        "summary": summary,
        "tasks": per_task,
    }
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    logger.info("QC summary: %s", json.dumps(summary))
    return report


def _dataset_card(manifest: dict[str, Any], qc_summary: dict[str, Any] | None) -> str:
    qc_block = ""
    if qc_summary is not None:
        lines = [
            f"- `{name}`: {stats['passed']}/{stats['total']} passed "
            f"(infra_errors={stats['infra_errors']}, "
            f"median={stats['timings'].get('median_s')}s, p95={stats['timings'].get('p95_s')}s)"
            for name, stats in qc_summary.items()
        ]
        qc_block = "\n## Real-Sandbox QC\n\n" + "\n".join(lines) + "\n"
    return f"""---
license: cc-by-sa-4.0
pretty_name: Goedel-Prover-V3 Agentic RL Tasks (iter1 + iter2)
tags:
  - lean
  - theorem-proving
  - rlvr
  - agentic
  - compiler
  - taskcompendium
---

# Goedel-Prover-V3 Agentic RL Tasks

**Private pending release.** First-party transformation of
[`PrincetonPLI/Goedel-Prover-V3-train`](https://huggingface.co/datasets/PrincetonPLI/Goedel-Prover-V3-train)
(pinned revision `{manifest['upstream_revision']}`, license `cc-by-sa-4.0`) into
compiler-interactive TaskCompendium shell workspace tasks (`/work/Main.lean`, `bash` tool,
multi-turn `lean -j1 Main.lean` feedback, kernel-replay grading via `lean_workspace_grade.py`).

## Build Summary

- Total tasks: `{manifest['total_tasks']}` (deduplicated across `iter1` and `iter2`;
  eval overlap and #13487 unrepairable references excluded)
- Lean toolchain / grader image: Lean v{manifest['lean_version']} + Mathlib (`{manifest['grader_image']}`)
- Machine shape: `{manifest['machine_shape']}` (1 Daytona snapshot shared by agent and grader)
- `tasks.parquet` SHA-256: `{manifest['tasks_parquet_sha256']}`
{qc_block}"""


def publish_release(
    tasks_path: Path,
    manifest_path: Path,
    qc_report_path: Path | None,
    repo: str,
    s3_receipt_uri: str | None,
) -> dict[str, Any]:
    """Publish private open-athena release with read-back hash verification and optional S3 receipt."""
    manifest = json.loads(manifest_path.read_text())
    qc_summary = (
        json.loads(qc_report_path.read_text())["summary"] if qc_report_path and qc_report_path.is_file() else None
    )
    token = require_secret("HF_TOKEN")
    api = HfApi(token=token)
    with tempfile.TemporaryDirectory(prefix="goedel-agentic-publish-") as tmp:
        staging = Path(tmp)
        (staging / "tasks.parquet").write_bytes(tasks_path.read_bytes())
        (staging / "README.md").write_text(_dataset_card(manifest, qc_summary))
        (staging / "build_manifest.json").write_bytes(manifest_path.read_bytes())
        if qc_report_path and qc_report_path.is_file():
            (staging / "qc_report.json").write_bytes(qc_report_path.read_bytes())
        api.create_repo(repo_id=repo, repo_type="dataset", private=True, exist_ok=True)
        commit = api.upload_folder(
            repo_id=repo,
            repo_type="dataset",
            folder_path=staging,
            commit_message="Publish Goedel-Prover-V3 agentic workspace RL tasks",
        )
        revision = commit.oid
        # Read-back hash verification
        for name in ("tasks.parquet", "README.md", "build_manifest.json"):
            downloaded = Path(
                hf_hub_download(repo_id=repo, repo_type="dataset", filename=name, revision=revision, token=token)
            )
            if _file_sha256(downloaded) != _file_sha256(staging / name):
                raise ValueError(f"Read-back SHA-256 mismatch for {name} at {repo}@{revision}")

    receipt = {
        "repo": repo,
        "revision": revision,
        "private": True,
        "license": "cc-by-sa-4.0",
        "uri": f"hf://datasets/{repo}@{revision}/tasks.parquet",
        "rows": manifest["total_tasks"],
        "tasks_parquet_sha256": manifest["tasks_parquet_sha256"],
        "manifest": manifest,
        "qc_summary": qc_summary,
    }
    if s3_receipt_uri:
        StoragePath(s3_receipt_uri).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    logger.info("Published private release %s@%s (%d rows)", repo, revision, manifest["total_tasks"])
    return receipt


@click.group()
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


@main.command()
@click.option("--output-dir", type=click.Path(path_type=Path), required=True)
def build(output_dir: Path) -> None:
    manifest = build_cohort(output_dir)
    click.echo(json.dumps(manifest, indent=2))


@main.command()
@click.option("--tasks", type=click.Path(path_type=Path), required=True)
@click.option("--golden", type=click.Path(path_type=Path), required=True)
@click.option("--output", type=click.Path(path_type=Path), required=True)
@click.option("--sample-size", type=int, default=110)
@click.option("--seed", type=int, default=20261219)
@click.option("--concurrency", type=int, default=8)
@click.option("--backend", type=click.Choice(["daytona", "local"]), default="daytona")
@click.option("--probe-count", type=int, default=3)
def qc(
    tasks: Path,
    golden: Path,
    output: Path,
    sample_size: int,
    seed: int,
    concurrency: int,
    backend: str,
    probe_count: int,
) -> None:
    report = asyncio.run(
        run_qc(
            tasks,
            golden,
            output,
            sample_size=sample_size,
            seed=seed,
            concurrency=concurrency,
            backend=backend,
            probe_count=probe_count,
        )
    )
    click.echo(json.dumps(report["summary"], indent=2))


@main.command()
@click.option("--tasks", type=click.Path(path_type=Path), required=True)
@click.option("--manifest", type=click.Path(path_type=Path), required=True)
@click.option("--qc-report", type=click.Path(path_type=Path), default=None)
@click.option("--repo", default=DEFAULT_RELEASE_REPO)
@click.option("--s3-receipt", default=f"{DEFAULT_S3_ROOT}/receipt.json")
def publish(tasks: Path, manifest: Path, qc_report: Path | None, repo: str, s3_receipt: str) -> None:
    receipt = publish_release(tasks, manifest, qc_report, repo, s3_receipt)
    click.echo(json.dumps(receipt, indent=2))


@main.command("build-and-qc")
@click.option("--work-dir", type=click.Path(path_type=Path), default=Path("/tmp/goedel-agentic-build"))
@click.option("--s3-root", default=DEFAULT_S3_ROOT)
@click.option("--sample-size", type=int, default=110)
@click.option("--concurrency", type=int, default=8)
@click.option("--backend", type=click.Choice(["daytona", "local"]), default="daytona")
@click.option("--probe-count", type=int, default=3)
def build_and_qc(
    work_dir: Path,
    s3_root: str,
    sample_size: int,
    concurrency: int,
    backend: str,
    probe_count: int,
) -> None:
    """Build the cohort, run real-sandbox QC, and upload artifacts to S3."""
    manifest = build_cohort(work_dir)
    qc_out = work_dir / "qc_report.json"
    report = asyncio.run(
        run_qc(
            work_dir / "tasks.parquet",
            work_dir / "golden_proofs.json",
            qc_out,
            sample_size=sample_size,
            concurrency=concurrency,
            backend=backend,
            probe_count=probe_count,
        )
    )
    root = StoragePath(s3_root)
    for name in ("tasks.parquet", "build_manifest.json", "qc_report.json"):
        (root / name).write_bytes((work_dir / name).read_bytes())
    click.echo(json.dumps({"manifest": manifest, "qc_summary": report["summary"], "s3_root": s3_root}, indent=2))


@main.command("publish-from-s3")
@click.option("--s3-root", default=DEFAULT_S3_ROOT)
@click.option("--repo", default=DEFAULT_RELEASE_REPO)
def publish_from_s3(s3_root: str, repo: str) -> None:
    """Download built cohort and QC report from S3 and publish a private open-athena release."""
    root = StoragePath(s3_root)
    with tempfile.TemporaryDirectory(prefix="goedel-agentic-s3-") as tmp:
        local = Path(tmp)
        for name in ("tasks.parquet", "build_manifest.json", "qc_report.json"):
            (local / name).write_bytes((root / name).read_bytes())
        receipt = publish_release(
            local / "tasks.parquet",
            local / "build_manifest.json",
            local / "qc_report.json",
            repo,
            f"{s3_root.rstrip('/')}/receipt.json",
        )
    click.echo(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
