#!/usr/bin/env python3
"""In-region prep for the 19-stale-pin re-ingest wave: copy the live registry DB and write wave manifests.

Runs inside an Iris CPU job on the same region as the marin-us-east-02a bucket, so the base DB is
copied S3-to-S3 in-region and the wave manifests never touch the Mac.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import click
import fsspec

from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import SourceStatus, StageName

REPIN_ROOT = "s3://marin-us-east-02a/marin/scratch/atlas-manager/repin-19"

PRIORITY = [
    "POLARIS-Project:Polaris-Dataset-53K",
    "PrincetonPLI:Goedel-Prover-V3-train/v3-repaired",
    "SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124",
]
REST_155 = [
    "AI-Institute-BSC:SystemVerilog-RL-12k",
    "GoedelLM:RL_dataset_V2/lean4_completion",
    "GoedelLM:RL_dataset_V2/lean4_revision",
    "Nvidia:Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1",
    "Tiger-lab:WebInstruct-verified",
    "alea-institute:alea-web-svg",
    "ccore:ThreeJS-3D-Scenes-v2",
]
REMAINING = [
    "Praha-Labs:tikz-qwen4-datikz-422k",
    "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k",
    "dattasid:draftforge-cad-engineering-drawings",
    "piyushgupta53:english-to-latex-notation-sft",
    "vinod-anbalagan:chart-reasoning-verified",
]
METADATA_ONLY = [
    "Nemotron:nemotron_ultra_rlvr1/ultra_sft_step3200_reasoning_gym",
    "TaskTrove:DCAgent__exp_rpt_curriculum-easy",
    "TaskTrove:GAIR__OpenSWE__openswe_oss",
    "TaskTrove:smartie-calibforge-rebuilt-v1",
]
WAVES = {"w1-priority": PRIORITY, "w2-155": REST_155, "w3-remaining": REMAINING}


def s3_download(uri: str, dest: Path) -> None:
    fs, path = fsspec.core.url_to_fs(uri)
    with fs.open(path, "rb") as src, dest.open("wb") as dst:
        dst.write(src.read())


def s3_upload(uri: str, data: bytes, *, attempts: int = 4) -> None:
    for attempt in range(1, attempts + 1):
        try:
            fs, path = fsspec.core.url_to_fs(uri, skip_instance_cache=True)
            with fs.open(path, "wb") as dst:
                dst.write(data)
            return
        except OSError as exc:
            if attempt == attempts:
                raise
            print(f"[prep] upload of {uri} failed ({type(exc).__name__}), retrying", flush=True)
            time.sleep(2**attempt)


@click.command()
@click.option("--base-db-uri", required=True)
@click.option("--out-prefix", default=REPIN_ROOT, show_default=True)
@click.option(
    "--reopen/--no-reopen",
    default=False,
    show_default=True,
    help="Revoke every receipt from license_check down and admit the 19 rows Pending before copying.",
)
def main(base_db_uri: str, out_prefix: str, reopen: bool) -> None:
    local = Path("/tmp/repin19_base.db")
    print(f"[prep] downloading {base_db_uri}", flush=True)
    s3_download(base_db_uri, local)

    db = LocalAtlasDb(str(local))
    report: dict[str, dict] = {}
    problems: list[str] = []
    for wave, source_ids in WAVES.items():
        for sid in source_ids:
            row = db.get_registry_row(sid)
            if row is None:
                # A row the base snapshot predates is registered Pending by spec_sync and runs all
                # nine stages; record that instead of failing the wave.
                report[sid] = {"wave": wave, "present_in_base": False, "status": "absent"}
                continue
            valid = sorted(stage.value for stage in db.get_valid_receipts(sid))
            report[sid] = {
                "wave": wave,
                "present_in_base": True,
                "status": row.status.value,
                "final_task_count": row.final_task_count,
                "final_tasks_uri": row.final_tasks_uri,
                "upstream": row.upstream,
                "valid_stages": valid,
            }
            if row.status is not SourceStatus.AVAILABLE:
                problems.append(f"{sid}: base status {row.status.value}, expected Available")

    declared = sum(len(ids) for ids in WAVES.values()) + len(METADATA_ONLY)
    if declared != 19:
        problems.append(f"wave plan covers {declared} sources, expected 19")
    overlap = [sid for wave in WAVES.values() for sid in wave] + METADATA_ONLY
    if len(set(overlap)) != len(overlap):
        problems.append("a source is assigned to two waves")
    if problems:
        raise RuntimeError("base DB is not usable for the repin wave:\n" + "\n".join(problems))

    out_base = f"{out_prefix.rstrip('/')}/base/atlas_v2_base_20261226.db"
    if reopen:
        all_ids = [sid for ids in WAVES.values() for sid in ids]
        present = [sid for sid in all_ids if db.get_registry_row(sid) is not None]
        reopened: dict[str, list[str]] = {}
        with db.transaction() as tx:
            for sid in present:
                event = tx.revoke_stages(
                    source_id=sid,
                    stages=[StageName.LICENSE_CHECK],
                    revoked_by_stage=StageName.LICENSE_CHECK.value,
                    revoked_reason="repin-19: re-decide every stage at the declared release pin",
                )
                tx.admit_registry_pending(source_id=sid)
                reopened[sid] = [stage.value for stage in event.revoked_stages]
        leftovers = {sid: sorted(stage.value for stage in db.get_valid_receipts(sid)) for sid in all_ids}
        dirty = {sid: stages for sid, stages in leftovers.items() if stages}
        if dirty:
            raise RuntimeError(f"reopened rows still hold valid receipts: {dirty}")
        out_base = f"{out_prefix.rstrip('/')}/base/atlas_v2_base_20261226_reopened.db"
        report["_reopened"] = reopened
    s3_upload(out_base, local.read_bytes())
    for wave, ids in WAVES.items():
        s3_upload(f"{out_prefix.rstrip('/')}/batches/{wave}.json", json.dumps({"batches": {wave: ids}}).encode())
    s3_upload(
        f"{out_prefix.rstrip('/')}/base/before_state.json",
        json.dumps(report, indent=2, sort_keys=True, default=str).encode(),
    )
    print(
        json.dumps(
            {
                "out_base": out_base,
                "waves": {wave: len(ids) for wave, ids in WAVES.items()},
                "before_state": report,
            },
            indent=2,
            sort_keys=True,
            default=str,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
