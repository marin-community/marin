#!/usr/bin/env python3
"""Promote Atlas v2 sources from a stage-wave catalog through QC and Phase 2 in one job.

Per source, in order:
  1. Stage 7 QC with the pinned Together ``zai-org/GLM-5.3-Flash`` profile
     (``sha256:20f7ddee…``) unless the catalog already carries a valid ``qc_review`` receipt;
  2. Phase 2: ``decontaminate`` (pinned Datakit keys; skipped for eval-only sources), then
     ``commit_db`` (publish the final task artifact and promote the row to ``Available``).

The mutated catalog is uploaded after every source, so a later wave or the live-Postgres
promotion sees the finished receipts.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import traceback
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

import click
import fsspec
from rigging.filesystem.transfer import copy
from rigging.secrets import get_secret

from experiments.datakit.decontam.config import CPU_SCORE_WORKERS
from experiments.post_training.atlas_v2.adapters.datakit_decontamination import (
    DEFAULT_TEXT_FIELD,
    open_datakit_decontaminator,
)
from experiments.post_training.atlas_v2.adapters.s3_store import open_object_store
from experiments.post_training.atlas_v2.adapters.source_specs import convert_rl_data_source
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import StageName, slug
from experiments.post_training.atlas_v2.stages.commit_db import run_commit_db
from experiments.post_training.atlas_v2.stages.decontaminate import (
    LocalSmokeDecontaminator,
    run_decontaminate,
)
from experiments.post_training.task_curation.sources import all_sources
from marin.inference.openai_chat import OpenAIChatClient

import _qc_rerun_tg as qc_harness

TOGETHER_BASE_URL = "https://api.together.xyz/v1"


def upload(uri: str, path: Path) -> None:
    copy(str(path), uri)


@click.command()
@click.option("--db-uri", required=True, help="Stage-wave catalog to advance.")
@click.option("--sources", required=True, help="Comma-separated source ids.")
@click.option("--results-prefix", required=True)
@click.option("--wave", required=True)
@click.option("--storage-root", required=True)
@click.option("--decon-keys-path", required=True)
@click.option("--spec-commit-sha", required=True)
@click.option("--worker-commit-sha", required=True)
@click.option("--qc", type=click.Choice(["pinned", "reuse"]), default="pinned")
@click.option("--score-workers", type=click.Choice(["provider", "cpu"]), default="provider")
@click.option("--qc-out-prefix", default=None)
def main(
    db_uri: str,
    sources: str,
    results_prefix: str,
    wave: str,
    storage_root: str,
    decon_keys_path: str,
    spec_commit_sha: str,
    worker_commit_sha: str,
    qc: str,
    score_workers: str,
    qc_out_prefix: str | None,
) -> None:
    local_dir = Path(tempfile.mkdtemp())
    local_db = local_dir / "atlas_v2.db"
    copy(db_uri, str(local_db))
    print(f"[wave:{wave}] catalog {db_uri} -> {local_db} ({local_db.stat().st_size} bytes)", flush=True)

    raw_map = all_sources()
    source_ids = [sid.strip() for sid in sources.split(",") if sid.strip()]
    db = LocalAtlasDb(str(local_db))
    store = open_object_store(storage_root)
    qc_prefix = qc_out_prefix or f"{results_prefix.rstrip('/')}/{wave}/qc"
    chat_client = OpenAIChatClient(
        base_url=TOGETHER_BASE_URL,
        token=get_secret("TOGETHER_API_KEY") or os.environ.get("TOGETHER_API_KEY", ""),
        timeout=300.0,
    )

    out_db_uri = f"{results_prefix.rstrip('/')}/{wave}/atlas_v2.db"
    state: dict[str, Any] = {"wave": wave, "done": {}, "failed": {}, "updated_at": time.time()}
    for index, source_id in enumerate(source_ids, 1):
        print(f"[wave:{wave}] ({index}/{len(source_ids)}) start {source_id}", flush=True)
        started = time.time()
        try:
            spec = convert_rl_data_source(raw_map[source_id], spec_commit_sha=spec_commit_sha)
            run_id = uuid.uuid4()
            executed: list[str] = []
            qc_summary: dict[str, Any] | None = None

            existing_qc = db.get_valid_receipt(source_id, StageName.QC_REVIEW)
            pinned_existing = existing_qc is not None and bool(existing_qc.input_pin.get("judge_spec_id"))
            if existing_qc is None or (qc == "pinned" and not pinned_existing):
                dedup = db.get_valid_receipt(source_id, StageName.DEDUP)
                if dedup is None:
                    raise RuntimeError("no valid dedup receipt to draw the QC panel from")
                entry = {
                    "source_id": source_id,
                    "slug": slug(source_id),
                    "tasks_uri": dedup.output_ref["tasks_uri"],
                    "tasks_sha256": dedup.output_ref["tasks_sha256"],
                    "tasks_kind": "dedup_tasks",
                    "population": dedup.output_ref.get("unique_tasks"),
                }
                receipt = qc_harness.run_source(chat_client, entry, qc_prefix, worker_commit_sha)
                output_ref = dict(receipt["output_ref"])
                output_ref["verdict_counts"] = receipt["verdict_counts"]
                output_ref["findings"] = receipt["findings"]
                output_ref["issue_count"] = len(receipt["findings"])
                output_ref["judge_spec"] = receipt["judge_spec"]
                output_ref["judge_spec_id"] = receipt["judge_spec_id"]
                output_ref["judge_rubric_sha256"] = receipt["judge_rubric_sha256"]
                output_ref["completeness"] = receipt["completeness"]
                input_pin = dict(receipt["input_pin"])
                input_pin["judge_spec_id"] = receipt["judge_spec_id"]
                receipt_uri = f"{qc_prefix.rstrip('/')}/receipts/{entry['slug']}.json"
                receipt_fs, receipt_path = fsspec.core.url_to_fs(receipt_uri)
                with receipt_fs.open(receipt_path, "wb") as handle:
                    handle.write(json.dumps(receipt, indent=1).encode())
                with db.transaction() as tx:
                    if existing_qc is not None:
                        tx.revoke_stages(
                            source_id=source_id,
                            stages=[StageName.QC_REVIEW],
                            revoked_by_stage=StageName.QC_REVIEW.value,
                            revoked_reason="replace an unpinned QC receipt with the pinned Together profile",
                        )
                    inserted = tx.insert_stage_receipt(
                        source_id=source_id,
                        stage=StageName.QC_REVIEW,
                        stage_commit_sha=worker_commit_sha,
                        input_pin=input_pin,
                        output_ref=output_ref,
                    )
                executed.append(StageName.QC_REVIEW.value)
                qc_summary = {
                    "receipt_id": str(inserted.receipt_id),
                    "verdict": output_ref.get("qc_result"),
                    "reviewed": output_ref.get("reviewed"),
                    "findings": len(receipt["findings"]),
                    "complete": receipt["validation"]["complete"],
                    "failures": receipt["validation"]["failures"],
                }
                print(f"[wave:{wave}]   qc_review {source_id}: {qc_summary}", flush=True)
            else:
                qc_summary = {
                    "receipt_id": str(existing_qc.receipt_id),
                    "verdict": existing_qc.output_ref.get("qc_result"),
                    "reviewed": existing_qc.output_ref.get("reviewed"),
                    "reused": True,
                }
                print(f"[wave:{wave}]   qc_review {source_id}: reused {qc_summary}", flush=True)

            decontaminator = (
                LocalSmokeDecontaminator()
                if spec.intended_use == "eval"
                else open_datakit_decontaminator(
                    keys_artifact=decon_keys_path,
                    storage_root=storage_root,
                    text_field=DEFAULT_TEXT_FIELD,
                )
            )
            if score_workers == "cpu" and not isinstance(decontaminator, LocalSmokeDecontaminator):
                decontaminator = replace(
                    decontaminator, score_workers=replace(CPU_SCORE_WORKERS, extras=("pipeline",))
                )
            decon_receipt = run_decontaminate(
                db=db,
                store=store,
                source_id=source_id,
                decontaminator=decontaminator,
                run_id=run_id,
                iris_job_id=os.environ.get("IRIS_JOB_ID"),
                stage_commit_sha=worker_commit_sha,
                decontam_mode=spec.modes.decontam_mode,
                storage_root=storage_root,
            )
            executed.append(StageName.DECONTAMINATE.value)
            commit_receipt = None
            if decon_receipt.output_ref.get("disposition") == "pass":
                commit_receipt = run_commit_db(
                    db=db,
                    source=spec,
                    main_commit_sha=spec_commit_sha,
                    run_id=run_id,
                    stage_commit_sha=worker_commit_sha,
                )
                executed.append(StageName.COMMIT_DB.value)
            elapsed = round(time.time() - started, 1)
            row = db.get_registry_row(source_id)
            state["done"][source_id] = {
                "status": None if row is None else row.status.value,
                "executed_stages": executed,
                "qc": qc_summary,
                "final_task_count": None if row is None else row.final_task_count,
                "final_tasks_uri": None if row is None else row.final_tasks_uri,
                "final_tasks_sha256": None if row is None else row.final_tasks_sha256,
                "decon_input_tasks": decon_receipt.output_ref.get("input_tasks"),
                "decon_contaminated_tasks": decon_receipt.output_ref.get("contaminated_tasks"),
                "decon_disposition": decon_receipt.output_ref.get("disposition"),
                "commit_receipt_id": None if commit_receipt is None else str(commit_receipt.receipt_id),
                "elapsed_seconds": elapsed,
            }
            print(
                f"[wave:{wave}] ({index}/{len(source_ids)}) DONE {source_id} -> "
                f"{state['done'][source_id]['status']} tasks={state['done'][source_id]['final_task_count']} "
                f"({executed}) in {elapsed}s",
                flush=True,
            )
        except Exception as error:  # noqa: BLE001 - every source is reported, never fatal to the wave
            elapsed = round(time.time() - started, 1)
            state["failed"][source_id] = {
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc()[-2000:],
                "elapsed_seconds": elapsed,
            }
            print(f"[wave:{wave}] ({index}/{len(source_ids)}) FAILED {source_id} in {elapsed}s: "
                  f"{type(error).__name__}: {error}", flush=True)
            traceback.print_exc()
        state["updated_at"] = time.time()
        upload(out_db_uri, local_db)
        status_path = local_dir / "status.json"
        status_path.write_text(json.dumps(state, indent=2, sort_keys=True, default=str))
        upload(f"{results_prefix.rstrip('/')}/{wave}/status.json", status_path)

    print(f"[wave:{wave}] COMPLETE done={len(state['done'])} failed={len(state['failed'])}", flush=True)
    print(json.dumps(state, indent=2, sort_keys=True, default=str), flush=True)


if __name__ == "__main__":
    main()
