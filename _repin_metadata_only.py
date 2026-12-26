#!/usr/bin/env python3
"""Repin the stale rows whose served receipts already carry the declared release revision.

Four of the 19 stale pins already serve receipts minted from the revision `origin/main` declares;
only the registry's recorded upstream pin names an older or different release. This rewrites that
recorded pin and the stored digests to the declaration, leaving every stage receipt untouched, and
writes a wave DB that `flip_p2_waves.py` can promote.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import click
from rigging.filesystem.transfer import copy

from experiments.post_training.atlas_v2.adapters.source_specs import convert_rl_data_source
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.task_curation.sources import all_sources

METADATA_ONLY = [
    "Nemotron:nemotron_ultra_rlvr1/ultra_sft_step3200_reasoning_gym",
    "TaskTrove:DCAgent__exp_rpt_curriculum-easy",
    "TaskTrove:GAIR__OpenSWE__openswe_oss",
    "TaskTrove:smartie-calibforge-rebuilt-v1",
]


@click.command()
@click.option("--base-db-uri", required=True)
@click.option("--out-uri", required=True)
@click.option("--spec-commit-sha", required=True)
def main(base_db_uri: str, out_uri: str, spec_commit_sha: str) -> None:
    local = Path(tempfile.mkdtemp()) / "atlas_v2.db"
    copy(base_db_uri, str(local))
    db = LocalAtlasDb(str(local))
    sources = all_sources()
    report: dict[str, dict] = {}
    for sid in METADATA_ONLY:
        spec = convert_rl_data_source(sources[sid], spec_commit_sha=spec_commit_sha)
        before = db.get_registry_row(sid)
        if before is None:
            raise RuntimeError(f"{sid}: absent from base DB")
        stages_before = sorted(stage.value for stage in db.get_valid_receipts(sid))
        with db.transaction() as tx:
            tx.update_registry_digests(
                source_id=sid,
                upstream=spec.upstream,
                digests=spec.component_digests(),
                spec_commit_sha=spec_commit_sha,
                on_main=True,
            )
        after = db.get_registry_row(sid)
        stages_after = sorted(stage.value for stage in db.get_valid_receipts(sid))
        if stages_before != stages_after:
            raise RuntimeError(f"{sid}: repin changed valid receipts {stages_before} -> {stages_after}")
        if after is None or after.final_task_count != before.final_task_count:
            raise RuntimeError(f"{sid}: repin changed the served task count")
        report[sid] = {
            "recorded_pin_before": before.upstream,
            "recorded_pin_after": after.upstream,
            "status": after.status.value,
            "final_task_count": after.final_task_count,
            "valid_stages": stages_after,
        }
    copy(str(local), out_uri)
    print(json.dumps({"out_uri": out_uri, "repins": report}, indent=2, sort_keys=True, default=str), flush=True)


if __name__ == "__main__":
    main()
