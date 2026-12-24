# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 3 hands an archive to the recipe's converter when the declared format names no archived file."""

from uuid import uuid4

from finestore.rl.status_taxonomy import ExclusionReason

from experiments.post_training.atlas_v2.adapters.s3_store import open_object_store
from experiments.post_training.atlas_v2.adapters.source_specs import convert_rl_data_source
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import (
    GraderType,
    RLSource,
    SourceFormat,
    StageName,
    TaskSpec,
)
from experiments.post_training.atlas_v2.stages.convert import ConversionResult, run_convert
from experiments.post_training.task_curation.sources import all_sources

# The declaration infers parquet from the absence of a payload extension, while the recipe reads the file.
LEAN_SOURCE = "google-deepmind:miniF2F/test"


class _RecipeConverter:
    """Reads every archived file, as a recipe-driven converter does."""

    def __init__(self, conversion: ConversionResult) -> None:
        self._conversion = conversion
        self.seen: list[str] = []

    def convert_rows(self, *, source: RLSource, raw_rows, revision: str, stage_commit_sha: str):
        raise AssertionError("a recipe-backed converter converts archived files, not parsed rows")

    def convert_archived_files(self, *, source: RLSource, archived_files, revision: str, stage_commit_sha: str):
        self.seen = [relpath for relpath, _ in archived_files]
        return self._conversion


def _convert_with(tmp_path, row_converter):
    source = convert_rl_data_source(all_sources()[LEAN_SOURCE], spec_commit_sha="HEAD")
    assert source.converter.source_format is SourceFormat.PARQUET
    store = open_object_store(str(tmp_path / "store"))
    payload_uri, payload_sha = store.write_bytes_immutable("archives/proof/Test.lean", b"theorem t : True := trivial\n")
    manifest_uri, manifest_sha = store.write_json_immutable(
        "archives/proof/manifest.json",
        {
            "files": [
                {
                    "relpath": "Test.lean",
                    "s3_uri": payload_uri,
                    "sha256": payload_sha,
                    "size": 33,
                }
            ]
        },
    )
    db = LocalAtlasDb(str(tmp_path / "atlas_v2.db"))
    with db.transaction() as tx:
        tx.insert_stage_receipt(
            source_id=source.source_id,
            stage=StageName.ARCHIVE,
            stage_commit_sha="HEAD",
            input_pin={"upstream": source.upstream.to_dict()},
            output_ref={
                "disposition": "pass",
                "manifest_uri": manifest_uri,
                "manifest_sha256": manifest_sha,
                "resolved_revision": "rev-1",
                "file_count": 1,
                "total_bytes": 33,
            },
        )
    receipt = run_convert(
        db=db,
        store=store,
        source=source,
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha="HEAD",
        row_converter=row_converter,
        storage_root=str(tmp_path / "store"),
    )
    return receipt


def test_stage_three_hands_an_archive_to_the_recipe_when_the_declared_format_names_no_file(tmp_path):
    conversion = ConversionResult(
        tasks=[TaskSpec(task_id="1", prompt="prove t : True", grader_type=GraderType.UNIT_TEST)],
        raw_rows=1,
        rejection_reasons={},
    )
    converter = _RecipeConverter(conversion)

    receipt = _convert_with(tmp_path, converter)

    assert converter.seen == ["Test.lean"]
    assert receipt.output_ref["disposition"] == "pass"
    assert receipt.output_ref["discovery"] == "recipe"
    assert receipt.output_ref["converted_rows"] == 1


def test_stage_three_still_excludes_an_unreadable_archive_without_a_recipe_converter(tmp_path):
    receipt = _convert_with(tmp_path, row_converter=None)

    assert receipt.output_ref["exclusion_reason"] is ExclusionReason.CONVERTER_FORMAT_MISMATCH
    assert "no raw files matched expected source_format='parquet'" in receipt.output_ref["error"]
