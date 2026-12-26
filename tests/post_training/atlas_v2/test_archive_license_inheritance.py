# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 2 admits an inherited migration-era license receipt.

A pin revision of an existing source inherits its ingest-time `license_check` receipt (user ruling
2026-11-27). Receipts imported from the Marina registry record that admission as
``{"legacy_import": true, "verdict": "ALLOWED"}`` instead of a modern disposition, so `archive`
must read the verdict rather than refuse the source.
"""

from pathlib import Path
from uuid import uuid4

import pytest

from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import PrerequisiteMissingError, StageName
from experiments.post_training.atlas_v2.stages.archive import LocalDirectoryUpstreamFetcher, run_archive
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from tests.post_training.atlas_v2.support import make_source, write_jsonl_fixture


def _source_with_license_receipt(tmp_path: Path, output_ref: dict[str, object]) -> tuple[LocalAtlasDb, str]:
    db = LocalAtlasDb(tmp_path / "atlas.db")
    source = make_source()
    with db.transaction() as tx:
        tx.insert_stage_receipt(
            source_id=source.source_id,
            stage=StageName.LICENSE_CHECK,
            stage_commit_sha="1" * 40,
            input_pin=source.upstream.to_dict(),
            output_ref=output_ref,
        )
    return db, source.source_id


@pytest.mark.parametrize(
    "output_ref",
    [
        {"disposition": "permit", "spdx_ids": ["mit"]},
        {"legacy_import": True, "verdict": "ALLOWED"},
    ],
)
def test_archive_accepts_inherited_permit_and_legacy_allowed_license_receipts(
    tmp_path: Path, output_ref: dict[str, object]
) -> None:
    db, source_id = _source_with_license_receipt(tmp_path, output_ref)
    source = make_source(repo="demo/math-tiny")
    fixture = write_jsonl_fixture(tmp_path / "upstream", [{"task_id": "t1", "prompt": "2+2?", "answer": "4"}])
    store = LocalObjectStore(tmp_path / "store")

    receipt = run_archive(
        db=db,
        store=store,
        fetcher=LocalDirectoryUpstreamFetcher({"demo/math-tiny": fixture}),
        source=source,
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha="2" * 40,
        storage_root=str(tmp_path / "store"),
    )

    assert receipt.output_ref["disposition"] == "pass"
    assert db.get_valid_receipt(source_id, StageName.ARCHIVE) is not None


def test_archive_refuses_a_blocked_license_receipt(tmp_path: Path) -> None:
    db, _ = _source_with_license_receipt(tmp_path, {"legacy_import": True, "verdict": "DENIED"})
    source = make_source()
    fixture = write_jsonl_fixture(tmp_path / "upstream", [{"task_id": "t1", "prompt": "2+2?", "answer": "4"}])

    with pytest.raises(PrerequisiteMissingError, match="valid permit license_check receipt required"):
        run_archive(
            db=db,
            store=LocalObjectStore(tmp_path / "store"),
            fetcher=LocalDirectoryUpstreamFetcher({"demo/math-tiny": fixture}),
            source=source,
            run_id=uuid4(),
            iris_job_id=None,
            stage_commit_sha="2" * 40,
            storage_root=str(tmp_path / "store"),
        )
