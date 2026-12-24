#!/usr/bin/env python3
"""Reproduce one source's stage-5 start-probe refusal and print the provider's own message.

`_probe_failure_text` keeps the structured failure but the wave runner stores only the last 1500
characters of the traceback, which drops the chained SDK message. This harness wraps the prober so the
whole cause chain is printed, and runs stage 5 against a base DB that already holds stages 1-4.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

import fsspec
from rigging.secrets import get_secret
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection
from shellbox.backends.daytona.machine import DaytonaMachineFactory

from experiments.post_training.atlas_v2.adapters.daytona_env import (
    DaytonaEnvBuilder,
    DaytonaSdkBuildBackend,
    DaytonaStartProber,
)
from experiments.post_training.atlas_v2.adapters.s3_store import open_object_store
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import StageName
from experiments.post_training.atlas_v2.stages.build_env import run_build_env

DAYTONA_KEY_ENV = ACCOUNT_KEY_ENVS[Account.DATA]
STORAGE_ROOT = "s3://marin-us-east-02a/marin/scratch/atlas-manager/pending-lineage-73/storage"


class LoudStartProber(DaytonaStartProber):
    """Print the full cause chain of a refused start before re-raising it."""

    def probe_start(self, target: Any) -> Any:
        try:
            return super().probe_start(target)
        except Exception as error:
            chain: list[str] = []
            seen: set[int] = set()
            current: BaseException | None = error
            while current is not None and id(current) not in seen:
                seen.add(id(current))
                chain.append(f"{type(current).__name__}: {current}")
                current = current.__cause__ or current.__context__
            print(f"PROBE REFUSED {target.signature_digest}: " + " || ".join(chain), flush=True)
            raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-db-uri", required=True)
    parser.add_argument("--sources", nargs="+", required=True)
    args = parser.parse_args()

    local = Path(tempfile.mkdtemp()) / "diagnose.db"
    fs, path = fsspec.core.url_to_fs(args.base_db_uri)
    with fs.open(path, "rb") as src, local.open("wb") as dst:
        dst.write(src.read())

    daytona_key = get_secret(DAYTONA_KEY_ENV)
    if not daytona_key:
        raise RuntimeError(f"Missing {DAYTONA_KEY_ENV}")
    factory = DaytonaConnection(api_key=daytona_key).client_factory()
    db = LocalAtlasDb(str(local))
    store = open_object_store(STORAGE_ROOT)
    builder = DaytonaEnvBuilder(DaytonaSdkBuildBackend(client_factory=factory))
    prober = LoudStartProber(DaytonaMachineFactory(client_factory=factory))

    for source_id in args.sources:
        print(f"=== {source_id}", flush=True)
        try:
            receipt = run_build_env(
                db=db,
                store=store,
                builder=builder,
                source_id=source_id,
                run_id=uuid4(),
                iris_job_id=None,
                stage_commit_sha="diagnose",
                storage_root=STORAGE_ROOT,
                start_prober=prober,
            )
            print(f"  receipt={json.dumps(receipt.output_ref, sort_keys=True)[:2000]}", flush=True)
        except Exception as error:
            chain: list[str] = []
            seen: set[int] = set()
            current: BaseException | None = error
            while current is not None and id(current) not in seen:
                seen.add(id(current))
                chain.append(f"{type(current).__name__}: {current}")
                current = current.__cause__ or current.__context__
            print("  STAGE FAILED: " + " || ".join(chain), flush=True)
        print(f"  valid stages now: {[s.value for s in db.get_valid_receipts(source_id)]}", flush=True)


if __name__ == "__main__":
    main()
