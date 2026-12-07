# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Overlap acknowledgements match the pair's revision-stable identity.

A pointer landing re-keys the run's task IDs, which moved the measurement-digest
keys and broke every stored approval (ruling 2026-11-28). The acknowledgement key
binds the source pair to each population's pinned upstream content and population
content instead: it survives a landing and moves only when a source's pin or
converter really changes.
"""

from rigging.filesystem.storage_path import StoragePath
from taskcompendium.source_fingerprints import PairSimilarity, SourceFingerprint

from experiments.post_training.task_curation.duplicate_review import review_pairs
from experiments.post_training.task_curation.task_neighbors import (
    PopulationIndex,
    TaskContent,
    acknowledgement_key,
)

SOURCE_LEFT = "TaskTrove:laion__mix_h8_original_tests-v2"
SOURCE_RIGHT = "TaskTrove:laion__mix_h11_single_skill_only-v2"
INPUTS = {"s3://fixture/upstream/tasks.parquet": "a" * 64}


def fingerprint(
    *,
    task_id_hashes: tuple[str, ...] = ("1" * 64,),
    instruction_hashes: tuple[str, ...] = ("b" * 64,),
    inputs: dict = INPUTS,
    instruction_minhash: tuple = (11, 22, 33),
    task_count: int = 1,
    within_source_duplicates: int = 0,
) -> SourceFingerprint:
    return SourceFingerprint(
        seed=0,
        task_count=task_count,
        within_source_duplicates=within_source_duplicates,
        sample_sha256="0" * 64,
        sample=[],
        instruction_minhash=list(instruction_minhash),
        instruction_hashes=list(instruction_hashes),
        reference_hashes=[],
        test_hashes=["c" * 64],
        task_id_hashes=list(task_id_hashes),
        url_hashes=[],
        lineage=[],
        inputs=dict(inputs),
    )


def test_the_key_survives_a_pointer_landing() -> None:
    """A landing re-keys the run's task IDs and rewrites its staged-input shards (whose
    bytes differ per run even for identical content); the pair's disposition survives
    both."""
    before = fingerprint(task_id_hashes=("1" * 64,))
    after_landing = fingerprint(task_id_hashes=("2" * 64,)).model_copy(
        update={"inputs": {"s3://fixture/other-root/ce1b612d0eb0d87f926bb015cde15210276bddde/tasks.parquet": "d" * 64}}
    )
    assert acknowledgement_key(SOURCE_LEFT, before, SOURCE_RIGHT, fingerprint()) == (
        acknowledgement_key(SOURCE_LEFT, after_landing, SOURCE_RIGHT, fingerprint())
    )


def test_the_key_is_independent_of_the_staged_input_digests() -> None:
    """The staged shards' bytes churn per run; the population content is the identity."""
    rerun = fingerprint().model_copy(
        update={"inputs": {"s3://fixture/other-root/9dd6fdfe804f80c16782d9bf37b49a4df5e47d13/tasks.parquet": "e" * 64}}
    )
    assert acknowledgement_key(SOURCE_LEFT, fingerprint(), SOURCE_RIGHT, fingerprint()) == (
        acknowledgement_key(SOURCE_LEFT, rerun, SOURCE_RIGHT, fingerprint())
    )


def test_the_key_moves_when_the_population_changes() -> None:
    repopulated = fingerprint(
        instruction_hashes=("f" * 64,),
        instruction_minhash=(44, 55, 66),
        task_count=2,
        within_source_duplicates=1,
    )
    assert acknowledgement_key(SOURCE_LEFT, fingerprint(), SOURCE_RIGHT, fingerprint()) != (
        acknowledgement_key(SOURCE_LEFT, repopulated, SOURCE_RIGHT, fingerprint())
    )


def test_the_key_moves_when_the_converter_changes_the_population() -> None:
    converted = fingerprint(instruction_hashes=("e" * 64,), instruction_minhash=(44, 55, 66))
    assert acknowledgement_key(SOURCE_LEFT, fingerprint(), SOURCE_RIGHT, fingerprint()) != (
        acknowledgement_key(SOURCE_LEFT, converted, SOURCE_RIGHT, fingerprint())
    )


def test_review_pairs_attaches_the_stable_key_acknowledgement(tmp_path) -> None:
    """The scan's stable key attaches the acknowledgement even when the measurement
    digest (the legacy key) moved with a landing."""

    def rows(prefix: str) -> list[TaskContent]:
        return [
            TaskContent(
                task_id=f"{prefix}-task-{index}",
                instruction_hash=f"{index:064x}",
                text=f"instruction {index}",
                reference_hash=None,
                tests_hash="c" * 64,
                state_hash="0" * 64,
            )
            for index in range(3)
        ]

    left = PopulationIndex(rows("left"), dict(INPUTS))
    right = PopulationIndex(rows("right"), dict(INPUTS))
    pair = PairSimilarity(
        left=SOURCE_LEFT,
        right=SOURCE_RIGHT,
        rank_score=0.9,
        instruction_similarity=0.9,
        instruction_overlap=0.9,
        reference_overlap=0.0,
        test_overlap=0.0,
        task_id_overlap=0.0,
        url_overlap=0.0,
        shared_lineage=False,
    )
    stable_key = acknowledgement_key(SOURCE_LEFT, fingerprint(), SOURCE_RIGHT, fingerprint())
    acknowledgements = {stable_key: "Ruling 2026-11-28: the keeper retains the family rows."}
    responses = StoragePath(str(tmp_path / "responses"))
    reviews = list(
        review_pairs(
            [pair],
            {SOURCE_LEFT: left, SOURCE_RIGHT: right},
            acknowledgements,
            responses,
            sample_size=3,
            acknowledgement_keys={(SOURCE_LEFT, SOURCE_RIGHT): stable_key},
        )
    )
    assert len(reviews) == 1
    assert reviews[0].acknowledgement == "Ruling 2026-11-28: the keeper retains the family rows."

    legacy_only = list(
        review_pairs(
            [pair],
            {SOURCE_LEFT: left, SOURCE_RIGHT: right},
            {reviews[0].prompt_sha256: "legacy disposition"},
            StoragePath(str(tmp_path / "responses-legacy")),
            sample_size=3,
        )
    )
    assert legacy_only[0].acknowledgement == "legacy disposition"


def test_identical_tasks_with_different_shard_bytes_share_the_key() -> None:
    """Two runs whose parquet shard bytes differ but whose tasks are identical produce
    the same key: the identity binds task content, never file bytes or URIs."""
    first_run = fingerprint(task_id_hashes=("1" * 64,)).model_copy(
        update={"inputs": {"s3://fixture/run-a/dedup/shard-0.parquet": "7" * 64}}
    )
    second_run = fingerprint(task_id_hashes=("1" * 64,)).model_copy(
        update={"inputs": {"s3://fixture/run-b/dedup/shard-0.parquet": "8" * 64}}
    )
    assert acknowledgement_key(SOURCE_LEFT, first_run, SOURCE_RIGHT, fingerprint()) == (
        acknowledgement_key(SOURCE_LEFT, second_run, SOURCE_RIGHT, fingerprint())
    )
