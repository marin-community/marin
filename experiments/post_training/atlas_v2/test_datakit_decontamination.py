# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Datakit matcher, scorer boundary, and Atlas receipt policy."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from fray.current_client import set_current_client
from fray.local_backend import LocalClient
from fray.types import ResourceConfig
from marin.datakit.decon import ITEM_SCHEMA, ScoreWorkers, build_keys
from marin.datakit.decon_tables import write_table

from experiments.post_training.atlas_v2.adapters.datakit_decontamination import DatakitDecontaminator
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import ExecutionMode, SourceStatus, StageModes, StageName
from experiments.post_training.atlas_v2.runner import run_batch_pipeline
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from tests.post_training.atlas_v2.support import make_per_source_deps, make_source, write_jsonl_fixture

PRIMES = "Find the sum of all prime numbers below one hundred"
MOONS = "Which planet in our solar system has the most known moons?"
CLEAN = "Describe the way plants turn sunlight into stored chemical energy"
LOCAL_RESOURCES = ResourceConfig(cpu=1, ram="1g")


@dataclass(frozen=True)
class FixtureScorer:
    """Return predetermined scores for the two benchmark items."""

    version: str = "fixed-scores-v1"

    def load(self, items_dir: str, device: str):
        def score(pairs: pd.DataFrame) -> np.ndarray:
            return pairs["item"].map({"eval-primes": 0.9, "eval-moons": 0.2}).to_numpy()

        return score


@pytest.fixture
def local_datakit(tmp_path: Path):
    items = tmp_path / "items"
    items.mkdir()
    items_table = pa.Table.from_pylist(
        [
            {"id": "eval-primes", "eval": "math", "question": PRIMES, "choices": []},
            {"id": "eval-moons", "eval": "science", "question": MOONS, "choices": []},
        ],
        schema=ITEM_SCHEMA,
    )
    write_table(items_table, str(items / "items.parquet"))
    reference = tmp_path / "reference.parquet"
    write_table(pa.Table.from_pylist([{"id": "ref", "text": CLEAN}]), str(reference))

    with set_current_client(LocalClient()):
        keys = build_keys(
            items_dir=str(items),
            reference_shards=[str(reference)],
            output_path=str(tmp_path / "keys"),
            worker_resources=LOCAL_RESOURCES,
            max_workers=1,
        )
        yield DatakitDecontaminator(
            keys=keys,
            keys_artifact=str(tmp_path / "keys"),
            scorer=FixtureScorer(),
            score_workers=ScoreWorkers(resources=LOCAL_RESOURCES, max_workers=1, pairs_per_worker=100, extras=()),
            text_field="prompt",
            cutoff=0.6,
        )


@pytest.mark.parametrize("mode", [ExecutionMode.PERMISSIVE, ExecutionMode.STRICT])
def test_datakit_scores_candidates_and_refreshes_receipt_on_column_change(
    tmp_path: Path, local_datakit: DatakitDecontaminator, mode: ExecutionMode
) -> None:
    store = LocalObjectStore(tmp_path / "store")
    fixtures = write_jsonl_fixture(
        tmp_path / "tasks",
        [
            {"task_id": "high", "prompt": PRIMES, "reference_solution": "1060"},
            {"task_id": "low", "prompt": MOONS, "reference_solution": "Saturn"},
            {"task_id": "clean", "prompt": CLEAN, "reference_solution": "Photosynthesis"},
        ],
    )
    source = make_source(source_id="demo/decon", repo="demo/decon", modes=StageModes(decontam_mode=mode))
    deps = replace(
        make_per_source_deps(
            store=store, fixtures_by_repo={"demo/decon": fixtures}, licenses_by_repo={"demo/decon": ("MIT",)}
        ),
        decontaminator=local_datakit,
        storage_root=str(tmp_path / "atlas"),
    )
    sha = "1" * 40
    db = LocalAtlasDb(tmp_path / "atlas.db")
    try:
        outcome = run_batch_pipeline(
            db=db, deps=deps, specs=[source], stage_commit_sha=sha, main_commit_sha=sha
        ).outcomes[0]
        receipt = outcome.receipts[StageName.DECONTAMINATE]
        assert receipt.output_ref["matched_item_counts"] == {"eval-primes": 1}
        assert receipt.output_ref["contaminated_tasks"] == 1
        assert receipt.output_ref["matches_sample"][0]["max_score"] == pytest.approx(0.9)
        assert receipt.input_pin["decontamination"]["text_field"] == "prompt"
        if mode == ExecutionMode.STRICT:
            assert outcome.final_status == SourceStatus.EXCLUDED
            assert receipt.output_ref["exclusion_reason"] == "contamination-risk"
        else:
            assert outcome.final_status == SourceStatus.AVAILABLE
            rows = store.read_parquet_verified(
                receipt.output_ref["remediated_uri"], receipt.output_ref["remediated_sha256"]
            )
            assert {row["task_id"] for row in rows} == {"low", "clean"}

        revised_deps = replace(deps, decontaminator=replace(local_datakit, text_field="reference_solution"))
        revised = run_batch_pipeline(
            db=db, deps=revised_deps, specs=[source], stage_commit_sha=sha, main_commit_sha=sha
        ).outcomes[0]
        new_receipt = revised.receipts[StageName.DECONTAMINATE]
        assert revised.final_status == SourceStatus.AVAILABLE
        assert new_receipt.receipt_id != receipt.receipt_id
        assert new_receipt.input_pin["decontamination"]["text_field"] == "reference_solution"
        assert new_receipt.output_ref["contaminated_tasks"] == 0
        assert revised.receipts[StageName.COMMIT_DB].output_ref["final_task_count"] == 3
    finally:
        db.close()
