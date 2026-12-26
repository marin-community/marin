#!/usr/bin/env python3
"""Phase 2 for the repin wave: qc_review, decontaminate (CPU score workers), and commit_db.

Reads a stage-wave DB, then advances each named source through the last three stages and uploads the
mutated DB after every source, so a later stage wave or flip sees the finished receipts.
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
from rigging.filesystem.transfer import copy
from rigging.secrets import get_secret

from experiments.datakit.decontam.config import CPU_SCORE_WORKERS
from experiments.post_training.atlas_v2.adapters.datakit_decontamination import (
    DEFAULT_TEXT_FIELD,
    open_datakit_decontaminator,
)
from experiments.post_training.atlas_v2.adapters.llm_judges import QcPanelJudge
from experiments.post_training.atlas_v2.adapters.s3_store import open_object_store
from experiments.post_training.atlas_v2.adapters.source_specs import convert_rl_data_source
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import ExecutionMode, QcTier, StageName
from experiments.post_training.atlas_v2.stages.commit_db import run_commit_db
from experiments.post_training.atlas_v2.stages.decontaminate import (
    LocalSmokeDecontaminator,
    run_decontaminate,
)
from experiments.post_training.atlas_v2.stages.qc_review import run_qc_review
from experiments.post_training.task_curation.sources import all_sources
from marin.inference.openai_chat import OpenAIChatClient

TOGETHER_BASE_URL = "https://api.together.xyz/v1"
TOGETHER_QC_MODEL = "zai-org/GLM-5.3-Flash"
"""Recorded QC panel judge. The self-hosted Qwen QC server is not standing, and the same Together
GLM-5.3-Flash judge already produced this catalog's published 100-task Sample QC panels."""


def upload(uri: str, path: Path) -> None:
    copy(str(path), uri)


@click.command()
@click.option("--db-uri", required=True)
@click.option("--sources", required=True, help="Comma-separated source ids.")
@click.option("--results-prefix", required=True)
@click.option("--wave", required=True, help="Wave label; the DB is uploaded under this name.")
@click.option("--storage-root", required=True)
@click.option("--decon-keys-path", required=True)
@click.option("--spec-commit-sha", required=True)
@click.option("--worker-commit-sha", required=True)
@click.option("--qc-judge", type=click.Choice(["together", "self-hosted"]), default="together")
@click.option("--qc-endpoint", default=None, help="OpenAI-compatible base URL for a self-hosted judge.")
@click.option("--qc-model", default=TOGETHER_QC_MODEL)
@click.option("--sample-size", default=100, show_default=True, type=int)
@click.option("--score-workers", type=click.Choice(["cpu", "provider"]), default="cpu")
def main(
    db_uri: str,
    sources: str,
    results_prefix: str,
    wave: str,
    storage_root: str,
    decon_keys_path: str,
    spec_commit_sha: str,
    worker_commit_sha: str,
    qc_judge: str,
    qc_endpoint: str | None,
    qc_model: str,
    sample_size: int,
    score_workers: str,
) -> None:
    local_dir = Path(tempfile.mkdtemp())
    local_db = local_dir / "atlas_v2.db"
    copy(db_uri, str(local_db))

    raw_map = all_sources()
    source_ids = [sid.strip() for sid in sources.split(",") if sid.strip()]
    db = LocalAtlasDb(str(local_db))
    store = open_object_store(storage_root)

    if qc_judge == "together":
        token = get_secret("TOGETHER_API_KEY") or os.environ.get("TOGETHER_API_KEY")
        if not token:
            raise RuntimeError("TOGETHER_API_KEY is not available to the wave")
        chat_client = OpenAIChatClient(base_url=TOGETHER_BASE_URL, token=token, timeout=580.0)
    else:
        if not qc_endpoint:
            raise RuntimeError("a self-hosted QC judge needs --qc-endpoint")
        chat_client = OpenAIChatClient(base_url=qc_endpoint, token="local-vllm", timeout=580.0)
    judge = QcPanelJudge(chat_client, model_id=qc_model)

    out_db_uri = f"{results_prefix.rstrip('/')}/{wave}/atlas_v2.db"
    state: dict[str, Any] = {"wave": wave, "done": {}, "failed": {}, "updated_at": time.time()}
    for idx, sid in enumerate(source_ids, 1):
        print(f"[p2:{wave}] ({idx}/{len(source_ids)}) Starting {sid}", flush=True)
        t0 = time.time()
        try:
            spec = convert_rl_data_source(raw_map[sid], spec_commit_sha=spec_commit_sha)
            run_id = uuid.uuid4()
            executed: list[str] = []

            if db.get_valid_receipt(sid, StageName.QC_REVIEW) is None:
                qc = run_qc_review(
                    db=db,
                    store=store,
                    judge=judge,
                    source_id=sid,
                    run_id=run_id,
                    iris_job_id=os.environ.get("IRIS_JOB_ID"),
                    stage_commit_sha=worker_commit_sha,
                    qc_tier=QcTier.SAMPLE,
                    qc_mode=ExecutionMode.PERMISSIVE,
                    sample_size=sample_size,
                    storage_root=storage_root,
                )
                executed.append(StageName.QC_REVIEW.value)
                print(f"[p2:{wave}]   qc_review {sid}: {qc.output_ref.get('verdict')}", flush=True)

            decon = (
                LocalSmokeDecontaminator()
                if spec.intended_use == "eval"
                else open_datakit_decontaminator(
                    keys_artifact=decon_keys_path,
                    storage_root=storage_root,
                    text_field=DEFAULT_TEXT_FIELD,
                )
            )
            if score_workers == "cpu" and not isinstance(decon, LocalSmokeDecontaminator):
                decon = replace(decon, score_workers=replace(CPU_SCORE_WORKERS, extras=("pipeline",)))
            decon_receipt = run_decontaminate(
                db=db,
                store=store,
                source_id=sid,
                decontaminator=decon,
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
            elapsed = round(time.time() - t0, 1)
            reg = db.get_registry_row(sid)
            state["done"][sid] = {
                "status": None if reg is None else reg.status.value,
                "executed_stages": executed,
                "final_task_count": None if reg is None else reg.final_task_count,
                "final_tasks_uri": None if reg is None else reg.final_tasks_uri,
                "final_tasks_sha256": None if reg is None else reg.final_tasks_sha256,
                "decon_input_tasks": decon_receipt.output_ref.get("input_tasks"),
                "decon_contaminated_tasks": decon_receipt.output_ref.get("contaminated_tasks"),
                "decon_disposition": decon_receipt.output_ref.get("disposition"),
                "commit_receipt_id": None if commit_receipt is None else str(commit_receipt.receipt_id),
                "elapsed_seconds": elapsed,
            }
            print(
                f"[p2:{wave}] ({idx}/{len(source_ids)}) DONE {sid} -> {state['done'][sid]['status']}"
                f" tasks={state['done'][sid]['final_task_count']} ({executed}) in {elapsed}s",
                flush=True,
            )
        except Exception as exc:
            elapsed = round(time.time() - t0, 1)
            state["failed"][sid] = {
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-2000:],
                "elapsed_seconds": elapsed,
            }
            print(f"[p2:{wave}] ({idx}/{len(source_ids)}) FAILED {sid} in {elapsed}s: {type(exc).__name__}: {exc}", flush=True)
        state["updated_at"] = time.time()
        upload(out_db_uri, local_db)
        status_path = local_dir / "status.json"
        status_path.write_text(json.dumps(state, indent=2, sort_keys=True, default=str))
        upload(f"{results_prefix.rstrip('/')}/{wave}/status.json", status_path)

    print(f"[p2:{wave}] PHASE 2 COMPLETE: done={len(state['done'])}, failed={len(state['failed'])}", flush=True)
    print(json.dumps(state, indent=2, sort_keys=True, default=str), flush=True)


if __name__ == "__main__":
    main()
