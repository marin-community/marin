# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exact-pair CPU measurement and immutable release evidence consumption."""

import dataclasses
import json
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from taskcompendium.identity import canonical_sha256
from taskcompendium.source_fingerprints import DuplicateLabel, SourceFingerprint

from experiments.post_training.task_curation.release_stages import __main__ as entrypoint
from experiments.post_training.task_curation.release_stages import identity_backend_compose as compose
from experiments.post_training.task_curation.release_stages import identity_overlap_refresh as refresh
from experiments.post_training.task_curation.release_stages.graph import _stage_receipt
from experiments.post_training.task_curation.release_stages.identity_overlap_refresh import (
    RECEIPT_REFERENCE,
    IdentityOverlapInputs,
    IdentityOverlapReceipt,
    IdentityOverlapScope,
    measure_requested_pairs,
    refresh_root,
    verified_refresh,
)
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, seal_json
from experiments.post_training.task_curation.source_population_cache import CONTENT_SCHEMA
from experiments.post_training.task_curation.task_neighbors import SAMPLE_SIZE, TaskContent
from experiments.post_training.task_curation.tests.test_release_identity_backend_compose import (
    TARGETS,
    _build,
    _fingerprint,
    _review,
)


def _paths(tmp_path: Path, fingerprints: dict[str, SourceFingerprint]) -> dict[str, Path]:
    result = {}
    for index, (source, fp) in enumerate(fingerprints.items()):
        rows = [
            TaskContent(
                task_id=f"{source}:{i}",
                instruction_hash=canonical_sha256(f"question-{i}"),
                text=f"What is {i} plus seven?",
                reference_hash=canonical_sha256(f"answer-{i + 7}"),
                tests_hash=canonical_sha256("math-test"),
                state_hash=canonical_sha256("no-state"),
            )
            for i in range(fp.task_count)
        ]
        path = tmp_path / f"prepared-{index}.parquet"
        pq.write_table(pa.Table.from_pylist([asdict(row) for row in rows], schema=CONTENT_SCHEMA), path)
        result[source] = path
    return result


def _scope(tmp_path: Path) -> IdentityOverlapScope:
    fingerprints = {
        source: _fingerprint(source).model_copy(update={"instruction_minhash": [1]})
        for source in ("Test:A", "Test:B", "Test:C", "Test:D")
    }
    return IdentityOverlapScope(
        plan=seal_json(str(tmp_path / "plan.json"), {"source_revision": "a" * 40}),
        release_id="fixture",
        snapshot_id="snapshot",
        source_revision="a" * 40,
        output_root=str(tmp_path / "identity-backend"),
        pairs=(("Test:A", "Test:B"), ("Test:C", "Test:D")),
        fingerprints=fingerprints,
    )


def _receipt(tmp_path: Path, scope: IdentityOverlapScope, reviews, *, mutation: str = ""):
    root = refresh_root(scope.output_root)
    inputs = IdentityOverlapInputs(
        scope=scope,
        producer_revision="b" * 40,
        producer_tree_sha="c" * 40,
        cluster="cw-us-east-02a",
        artifact_root=root,
        expected_pairs=len(scope.pairs),
    )
    if mutation == "foreign-plan":
        inputs = inputs.model_copy(update={"scope": scope.model_copy(update={"release_id": "foreign"})})
    inputs_ref = seal_json(str(tmp_path / "inputs.json"), inputs.model_dump(mode="json"))
    rows = [row.model_dump(mode="json") for row in reviews]
    if mutation == "partial":
        rows = rows[:-1]
    if mutation == "foreign-population":
        rows[0]["measurement"]["left_inputs_sha256"] = "f" * 64
    survey = seal_json(
        str(tmp_path / "measured.json"),
        {"fingerprints": {key: fp.model_dump(mode="json") for key, fp in scope.fingerprints.items()}, "reviews": rows},
    )
    receipt = IdentityOverlapReceipt(
        inputs=inputs_ref,
        scope_sha256=canonical_sha256(inputs.scope.model_dump(mode="json")),
        producer_revision=inputs.producer_revision,
        producer_tree_sha=inputs.producer_tree_sha,
        survey=survey,
        completed_pairs=len(scope.pairs),
        sample_size=SAMPLE_SIZE,
        flagged_pairs=tuple(
            (row.similarity.left, row.similarity.right)
            for row in reviews
            if row.verdict.label is not DuplicateLabel.DISTINCT
        ),
        cache_seconds={},
        pair_seconds={},
        completed_at="2026-11-29T00:00:00+00:00",
    )
    reference = seal_json(str(tmp_path / "receipt.json"), receipt.model_dump(mode="json"))
    seal_json(str(Path(root) / RECEIPT_REFERENCE), reference.model_dump(mode="json"))
    return survey


def test_refresh_measures_only_the_requested_pairs_and_binds_both_populations(tmp_path):
    scope = _scope(tmp_path)
    reviews, timings = measure_requested_pairs(scope, _paths(tmp_path, scope.fingerprints), str(tmp_path / "neighbors"))
    assert {(row.similarity.left, row.similarity.right) for row in reviews} == set(scope.pairs)
    assert len(timings) == len(scope.pairs)
    for review in reviews:
        assert review.measurement is not None
        assert review.measurement.left_inputs_sha256 == canonical_sha256(
            scope.fingerprints[review.similarity.left].inputs
        )
        assert review.measurement.right_inputs_sha256 == canonical_sha256(
            scope.fingerprints[review.similarity.right].inputs
        )
        assert review.measurement.left_to_right.population == scope.fingerprints[review.similarity.left].task_count
    survey = _receipt(tmp_path, scope, reviews)
    bound, measured = verified_refresh(scope, refresh_root(scope.output_root))
    assert bound == survey and measured == reviews
    # A measured advisory overlap keeps its measured label; the refresh never rewrites it to DISTINCT.
    assert all(row.verdict.label is DuplicateLabel.DUPLICATE for row in measured)


@pytest.mark.parametrize("mutation", ["partial", "foreign-plan", "foreign-population"])
def test_refresh_cannot_satisfy_a_different_or_incomplete_scope(tmp_path, mutation):
    scope = _scope(tmp_path)
    reviews, _ = measure_requested_pairs(scope, _paths(tmp_path, scope.fingerprints), str(tmp_path / "neighbors"))
    _receipt(tmp_path, scope, reviews, mutation=mutation)
    with pytest.raises(ValueError, match=r"complete requested pair set|another frozen pair scope|another population"):
        verified_refresh(scope, refresh_root(scope.output_root))


def test_composition_requires_the_complete_refresh_and_archives_the_old_review(tmp_path):
    fingerprints = {source: _fingerprint(source).model_copy(update={"instruction_minhash": [1]}) for source in TARGETS}
    old = fingerprints[TARGETS[0]].model_copy(update={"inputs": {"old": "9" * 64}})
    stale = _review(TARGETS[0], TARGETS[1], old, fingerprints[TARGETS[1]])
    inputs, reader = _build(tmp_path, registry_fingerprints=fingerprints, registry_reviews=[stale])
    inputs = dataclasses.replace(
        inputs, release_plan=seal_json(str(tmp_path / "plan.json"), {"freeze": inputs.source_revision})
    )
    scope = compose.required_overlap_scope(inputs, reader)
    assert scope.pairs == (TARGETS,)
    with pytest.raises(ValueError, match="no current review"):
        compose.run_identity_backend_compose(inputs, dry_run=True, registry_reader=reader, feeds=())
    reviews, _ = measure_requested_pairs(scope, _paths(tmp_path, scope.fingerprints), str(tmp_path / "neighbors"))
    _receipt(tmp_path, scope, reviews)
    binding = compose.run_pair_review_binding(inputs, dry_run=False, registry_reader=reader, feeds=())
    envelope = _stage_receipt("identity_review_binding", binding, "receipt")
    assert envelope.release_id == inputs.release_id
    assert envelope.receipt == ArtifactRef.model_validate(binding["receipt"])
    selected = dataclasses.replace(inputs, pair_review_binding=ArtifactRef.model_validate(binding["receipt"]))
    proof = compose.run_identity_backend_compose(selected, dry_run=False, registry_reader=reader, feeds=())
    identity = json.loads(Path(proof["documents"]["identity_survey"]["uri"]).read_text())
    current = [row for row in identity["reviews"] if row["similarity"]["left"] in TARGETS]
    assert current == [row.model_dump(mode="json") for row in reviews]
    assert len(proof["identity"]["archived_pair_reviews"]) == 2
    assert proof["identity"]["pair_review_binding"] == binding["receipt"]


@pytest.mark.parametrize("wrong_selection", ["release", "plan"])
def test_unified_command_refuses_a_foreign_release_before_executing_the_worker(tmp_path, monkeypatch, wrong_selection):
    scope = _scope(tmp_path)
    execution = IdentityOverlapInputs(
        scope=scope,
        producer_revision="b" * 40,
        producer_tree_sha="c" * 40,
        cluster="cw-us-east-02a",
        artifact_root=refresh_root(scope.output_root),
        expected_pairs=len(scope.pairs),
    )
    reference = seal_json(str(tmp_path / "execution.json"), execution.model_dump(mode="json"))
    pointer = tmp_path / "execution.ref.json"
    pointer.write_text(reference.model_dump_json())
    executed = []

    def worker(*args, **kwargs):
        executed.append(True)
        raise AssertionError("A foreign scope must not reach worker execution")

    monkeypatch.setattr(entrypoint, "materialize_job_credentials", lambda: None)
    monkeypatch.setattr(entrypoint, "configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(refresh, "run_refresh", worker)
    result = entrypoint.main(
        [
            "--version",
            "foreign" if wrong_selection == "release" else scope.release_id,
            "--plan",
            "foreign-plan.json" if wrong_selection == "plan" else scope.plan.uri,
            "identity-overlap-refresh",
            "--action",
            "run",
            "--inputs",
            str(pointer),
        ]
    )
    assert result == 2
    assert executed == []


def test_deferred_pair_binding_publishes_without_a_refresh_for_the_authorized_release(tmp_path, monkeypatch):
    """ONE-TIME USER-AUTHORIZED OVERRIDE (2026-12-05): with the environment
    naming this exact release, a scope whose refresh receipt is absent binds with
    the pairs recorded as deferred, and the composition tolerates exactly those
    pairs. The override never applies to a release the environment does not name."""
    release_id = "atlas-2026.12.01"
    monkeypatch.setenv(compose.DEFER_UNMEASURED_PAIRS_ENV, release_id)
    fingerprints = {source: _fingerprint(source).model_copy(update={"instruction_minhash": [1]}) for source in TARGETS}
    old = fingerprints[TARGETS[0]].model_copy(update={"inputs": {"old": "9" * 64}})
    stale = _review(TARGETS[0], TARGETS[1], old, fingerprints[TARGETS[1]])
    inputs, reader = _build(tmp_path, registry_fingerprints=fingerprints, registry_reviews=[stale])
    inputs = dataclasses.replace(
        inputs,
        release_id=release_id,
        release_plan=seal_json(str(tmp_path / "plan.json"), {"freeze": inputs.source_revision}),
    )
    scope = compose.required_overlap_scope(inputs, reader)
    assert scope.pairs == (TARGETS,)
    binding = compose.run_pair_review_binding(inputs, dry_run=False, registry_reader=reader, feeds=())
    assert binding["survey"] is None
    assert sorted(map(tuple, binding["deferred_pairs"])) == [tuple(sorted(TARGETS))]
    selected = dataclasses.replace(inputs, pair_review_binding=ArtifactRef.model_validate(binding["receipt"]))
    proof = compose.run_identity_backend_compose(selected, dry_run=False, registry_reader=reader, feeds=())
    assert proof["identity"]["pair_review_binding"] == binding["receipt"]
    identity = json.loads(Path(proof["documents"]["identity_survey"]["uri"]).read_text())
    assert all(row["similarity"]["left"] not in TARGETS for row in identity["reviews"])


def test_the_pair_deferral_is_refused_for_any_other_release(tmp_path, monkeypatch):
    # The environment names a foreign release; this release's binding keeps the
    # fail-closed behavior: the flag is never set, and a caller that sets it
    # directly is refused by validate().
    monkeypatch.setenv(compose.DEFER_UNMEASURED_PAIRS_ENV, "atlas-2026.12.31")
    fingerprints = {source: _fingerprint(source).model_copy(update={"instruction_minhash": [1]}) for source in TARGETS}
    old = fingerprints[TARGETS[0]].model_copy(update={"inputs": {"old": "9" * 64}})
    stale = _review(TARGETS[0], TARGETS[1], old, fingerprints[TARGETS[1]])
    inputs, _reader = _build(tmp_path, registry_fingerprints=fingerprints, registry_reviews=[stale])
    inputs = dataclasses.replace(
        inputs,
        release_plan=seal_json(str(tmp_path / "plan.json"), {"freeze": inputs.source_revision}),
    )
    assert not compose._pair_binding_inputs(inputs).defer_unmeasured_pairs
    with pytest.raises(ValueError, match="defer_unmeasured_pairs requires the environment to name this exact release"):
        dataclasses.replace(inputs, defer_unmeasured_pairs=True).validate()
