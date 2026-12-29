# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Atlas v2 carries a source's declared use and tags, and never invents a training default."""

from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest
from finestore.rl.curation import SourceOrigin
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.atlas_v2.adapters.source_specs import convert_rl_data_source
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import (
    ConverterSpec,
    DeclarationMissingError,
    SourceFormat,
    SourceStatus,
)
from experiments.post_training.atlas_v2.projection import project_api_sources
from experiments.post_training.atlas_v2.release.snapshot_db import run_snapshot_db
from experiments.post_training.atlas_v2.runner import run_batch_pipeline
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceReference
from tests.post_training.atlas_v2.support import make_per_source_deps, write_jsonl_fixture

STAGE_SHA = "1" * 40
DECLARED_EVAL_TAGS = ("eval", "source:evalchemy", "benchmark", "single-turn")


def _declared_source(*, intended_use: IntendedUse | None, tags: tuple[str, ...]) -> RlDataSource[object]:
    """A catalog declaration pinned to a local evaluator population with no registered converter."""
    return RlDataSource(
        info=SourceInfo(
            origin=SourceOrigin.EVALCHEMY,
            upstream_dataset="eval-tiny",
            upstream_name="Eval Tiny",
            build_path="Evalchemy",
            data_restriction=DataRestriction.OPEN,
            intended_use=intended_use,
            tags=tags,
            dataset=SourceReference("demo/eval-tiny", "a" * 40, "https://example.invalid/demo/eval-tiny"),
        )
    )


def test_declared_eval_source_projects_as_eval_and_an_undeclared_source_fails(
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
    tmp_path: Path,
) -> None:
    declared = _declared_source(intended_use=IntendedUse.EVAL, tags=DECLARED_EVAL_TAGS)
    spec = convert_rl_data_source(declared, spec_commit_sha=STAGE_SHA)
    assert spec.intended_use == "eval"
    assert spec.tags == sorted({*DECLARED_EVAL_TAGS, "atlas-v2"})

    # The fixture is JSONL, so run the same declaration facts through the JSONL converter.
    fixture_spec = replace(
        spec,
        converter=ConverterSpec(name="jsonl_default", source_format=SourceFormat.JSONL, version="v1"),
    )
    fixture_dir = write_jsonl_fixture(
        tmp_path / "eval_tiny",
        [{"task_id": "t1", "prompt": "What is 2 + 2?", "answer": "4", "reference_solution": "4"}],
    )
    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/eval-tiny": fixture_dir},
        licenses_by_repo={"demo/eval-tiny": ("Apache-2.0",)},
    )
    outcome = run_batch_pipeline(
        db=atlas_db,
        deps=deps,
        specs=[fixture_spec],
        stage_commit_sha=STAGE_SHA,
        main_commit_sha=STAGE_SHA,
    ).outcomes[0]
    assert outcome.final_status == SourceStatus.AVAILABLE

    snapshot = run_snapshot_db(
        db=atlas_db,
        specs=[fixture_spec],
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha=STAGE_SHA,
        main_commit_sha=STAGE_SHA,
    )
    projected = {row["id"]: row for row in project_api_sources(atlas_db, str(snapshot.output_ref["load_id"]))["sources"]}
    promoted = projected[fixture_spec.source_id]
    assert promoted["intended_use"] == "eval"
    assert promoted["is_benchmark"] is True
    assert promoted["tags"] == sorted({*DECLARED_EVAL_TAGS, "atlas-v2"})
    assert atlas_db.get_registry_declarations([fixture_spec.source_id])[fixture_spec.source_id] == (
        "eval",
        DECLARED_EVAL_TAGS,
    )

    # A declaration that states no use has no spec, and never becomes training data.
    undeclared = _declared_source(intended_use=None, tags=DECLARED_EVAL_TAGS)
    with pytest.raises(ValueError, match="states no intended use"):
        convert_rl_data_source(undeclared, spec_commit_sha=STAGE_SHA)

    # A derived row carries no declaration of its own and no spec reconciles it: the freeze refuses
    # it rather than publishing an invented training use.
    with atlas_db.transaction() as tx:
        tx.upsert_registry_status(
            source_id="demo/eval-tiny:derived",
            status=SourceStatus.AVAILABLE,
            parent_source_id=fixture_spec.source_id,
        )
    with pytest.raises(DeclarationMissingError, match="declares no intended use"):
        run_snapshot_db(
            db=atlas_db,
            specs=[fixture_spec],
            run_id=uuid4(),
            iris_job_id=None,
            stage_commit_sha=STAGE_SHA,
            main_commit_sha=STAGE_SHA,
        )
