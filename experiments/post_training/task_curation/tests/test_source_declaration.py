# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Daytona safety and catalog status."""

from dataclasses import replace
from urllib.parse import urlsplit

import pytest
from finestore.rl.curation import (
    DAYTONA_SAFE_SNAPSHOT_LIMIT,
    AdmissionCounts,
    CurationMode,
    CurationSummary,
    DaytonaSafety,
)
from finestore.rl.status_taxonomy import DataRestriction

from experiments.evaluation.benchmarks.terminal_bench import (
    TERMINAL_BENCH_2_1_COMMIT,
    TERMINAL_BENCH_2_1_REPOSITORY,
)
from experiments.post_training.task_curation.datasets.swe_rebench_v2.sealed import SOURCE_ID as SEALED_SWE_REBENCH_SOURCE
from experiments.post_training.task_curation.pipeline import HarborArchiveSource, download_hosts
from experiments.post_training.task_curation.source import (
    DEPRECATED_TAG,
    EXCLUDED_TAG,
    RlDataSource,
    SourceInfo,
    SourceOrigin,
)
from experiments.post_training.task_curation.sources import all_sources, runnable_sources

MEASURED = {"daytona_snapshot_count": 5, "daytona_count_basis": "shellbox-identity over pinned payloads"}

RESOLVED_TASK_TROVE_POINTERS = {
    # Pointer -> (terminal status, release whose id its notes name)
    "TaskTrove:AweAI-Team__CalibForge": ("Deprecated", "TaskTrove:smartie-calibforge-rebuilt-v1"),
    "TaskTrove:smartie-calibforge-admitted": ("Deprecated", "TaskTrove:smartie-calibforge-rebuilt-v1"),
    "TaskTrove:smartie-swesmith-staged-v1": ("Deprecated", "TaskTrove:laion__swesmith-oracle-filtered-v2"),
    "TaskTrove:smartie-swesmith-staged-v2": ("Deprecated", "TaskTrove:laion__swesmith-oracle-filtered-v2"),
    "TaskTrove:XiaomiMiMo__MiMo-V2.6-RL-oss__code": ("Excluded", "FWeindel:validated-tasks/mimo_v1"),
    "TaskTrove:XiaomiMiMo__MiMo-V2.6-RL-oss__cyber": ("Excluded", None),
    "TaskTrove:XiaomiMiMo__MiMo-V2.6-RL-oss__webdev": ("Excluded", None),
}
"""The seven TaskTrove pointers this branch resolves, and the release that replaces each population."""

SUPERSEDED_SWE_REBENCH_SOURCES = {
    "TaskTrove:DCAgent__swe_rebench_v2_patched_oracle-v2",
    "Nemotron:nemotron_ultra_mopd/agent:swe_pivot_single_step_tool_use_with_argument_comparison_agent/nebius/SWE-rebench-V2",
    "Nemotron:nemotron_ultra_mopd/swe_pivot_len40k/nebius/SWE-rebench-V2",
    "Nemotron:nemotron_ultra_mopd/ultra_v3_agentic_rl_step73_swe_pivot_v1_len40k/nebius/SWE-rebench-V2",
    "Nemotron:nemotron_ultra_rlvr1/ultra_sft_step3200_swe_pivot_len40k/nebius/SWE-rebench-V2",
    "Nemotron:nemotron_ultra_rlvr2/ultra_sft_step3200_swe_pivot_len40k/nebius/SWE-rebench-V2",
}
"""The TaskTrove and Nemotron SWE-rebench-V2 declarations the sealed cohort supersedes."""

SWE_GYM_COMPONENTS = {
    "Nemotron:nemotron_ultra_mopd/agent:swe_pivot_single_step_tool_use_with_argument_comparison_agent/SWE-Gym/SWE-Gym",
    "Nemotron:nemotron_ultra_mopd/swe_pivot_len40k/SWE-Gym/SWE-Gym",
    "Nemotron:nemotron_ultra_mopd/ultra_v3_agentic_rl_step73_swe_pivot_v1_len40k/SWE-Gym/SWE-Gym",
    "Nemotron:nemotron_ultra_rlvr1/ultra_sft_step3200_swe_pivot_len40k/SWE-Gym/SWE-Gym",
    "Nemotron:nemotron_ultra_rlvr2/ultra_sft_step3200_swe_pivot_len40k/SWE-Gym/SWE-Gym",
}
"""The blends' SWE-Gym components, which the SWE-rebench-V2 deprecation leaves alone."""


def test_the_sealed_cohort_supersedes_every_task_trove_and_nemotron_swe_rebench_source():
    """Each SWE-rebench-V2 declaration is Deprecated and never selected, while the sealed cohort stays selectable."""
    sources = all_sources()
    runnable = runnable_sources()
    runnable_ids = {source.info.id for source in runnable.values()}
    replacement = sources[SEALED_SWE_REBENCH_SOURCE]
    assert replacement.declaration.status == "Available"
    assert replacement.name in runnable
    deprecated = {
        source_id
        for source_id in SUPERSEDED_SWE_REBENCH_SOURCES
        if sources[source_id].declaration.status == "Deprecated"
    }
    assert deprecated == SUPERSEDED_SWE_REBENCH_SOURCES
    assert not SUPERSEDED_SWE_REBENCH_SOURCES & runnable_ids


def test_the_swe_gym_components_stay_available():
    """The SWE-rebench-V2 deprecation covers one split; each blend's SWE-Gym component still converts."""
    sources = all_sources()
    runnable = runnable_sources()
    for source_id in SWE_GYM_COMPONENTS:
        declaration = sources[source_id].declaration
        assert declaration.status == "Available", source_id
        assert declaration.name in runnable, source_id


SUPERSEDED_MULTICHALLENGE_PINS = (
    "TaskTrove:laion__nemotron-gym-multichallenge-advanced-v4",
    "TaskTrove:laion__nemotron-gym-multichallenge-vanilla-v3",
)
"""The upstream MultiChallenge pins, which the repaired-20261227 variant supersedes."""


def test_the_superseded_multichallenge_pins_stay_declared_and_unselectable():
    """Each upstream pin stays on the Atlas and out of selection after moving beside its repaired family."""
    sources = all_sources()
    runnable_ids = {source.info.id for source in runnable_sources().values()}
    for source_id in SUPERSEDED_MULTICHALLENGE_PINS:
        assert sources[source_id].declaration.status == "Deprecated", source_id
        assert source_id not in runnable_ids, source_id


def test_a_resolved_task_trove_pointer_is_non_runnable_and_names_a_runnable_replacement():
    """Each resolved pointer is terminal, never selected, and names a declared, runnable replacement when one exists."""
    sources = all_sources()
    runnable = runnable_sources()
    runnable_ids = {source.info.id for source in runnable.values()}
    for source_id, (status, replacement) in RESOLVED_TASK_TROVE_POINTERS.items():
        declaration = sources[source_id].declaration
        assert declaration.pipeline is None, source_id
        assert declaration.status == status, source_id
        assert source_id not in runnable_ids, source_id
        if replacement is None:
            continue
        # The declaration carries the supersession only in its notes, so the note must name the replacement.
        assert replacement in declaration.notes, source_id
        replacement_source = sources[replacement]
        assert replacement_source.declaration.status == "Available", replacement
        assert replacement_source.name in runnable, replacement


DEPRECATED_P0_POINTERS = {
    "Nvidia:Nemotron-RL-Agentic-Finance-v1": (
        "Nvidia:Nemotron-RL-Finance-Tool-Calling-v1",
        "nvidia/Nemotron-RL-Agentic-Finance-v1",
        "1f0014d9db3a9102d5e0821edac1a2416dd0b975",
    ),
    "TaskTrove:smartie-swesmith-admitted-41200e0b-taskcompendium-20261112": (
        "TaskTrove:smartie-swesmith-admitted",
        "open-athena/campaign-release-smartie-swesmith-admitted-41200e0b-taskcompendium-20261112",
        "25cdd6a2737bb0f19ceee68eebbc78e1a75ccf1d",
    ),
}
"""The superseded P0 pointers, and the exact upstream coordinates and replacement each carries."""


def test_the_superseded_p0_sources_are_deprecated_pointers_pinned_to_their_upstream():
    """Each superseded P0 stays declared as a non-runnable Deprecated pointer naming its replacement."""
    sources = all_sources()
    runnable_ids = {source.info.id for source in runnable_sources().values()}
    for source_id, (replacement, repo, revision) in DEPRECATED_P0_POINTERS.items():
        source = sources[source_id]
        declaration = source.declaration
        assert declaration.status == "Deprecated", source_id
        assert declaration.pipeline is None, source_id
        assert source_id not in runnable_ids, source_id
        assert declaration.notes and replacement in declaration.notes, source_id
        assert declaration.dataset_id == repo, source_id
        assert declaration.dataset_revision == revision, source_id
        assert declaration.url == f"https://huggingface.co/datasets/{repo}/tree/{revision}", source_id
        assert replacement in sources, replacement


def test_non_agentic_sources_are_daytona_safe_without_an_authored_value():
    source = RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="math",
            upstream_name="math",
            build_path="test",
            origin=SourceOrigin.MARIN,
            tags=("rlvr", "single-turn"),
        )
    )
    assert source.declaration.daytona_safety is DaytonaSafety.SAFE


def test_an_agentic_verdict_comes_from_the_measured_count():
    """The verdict is derived from the count, so no field on the source can set it."""
    agent = SourceInfo(
        data_restriction=DataRestriction.OPEN,
        upstream_dataset="agent",
        upstream_name="agent",
        build_path="test",
        origin=SourceOrigin.MARIN,
        tags=("agentic",),
    )
    inferred = RlDataSource(info=replace(agent, **MEASURED))
    assert inferred.declaration.daytona_safety is DaytonaSafety.SAFE
    assert inferred.declaration.daytona_snapshot_count == 5
    assert inferred.declaration.daytona_snapshot_threshold == DAYTONA_SAFE_SNAPSHOT_LIMIT

    over = RlDataSource(info=replace(agent, **{**MEASURED, "daytona_snapshot_count": DAYTONA_SAFE_SNAPSHOT_LIMIT + 1}))
    assert over.declaration.daytona_safety is DaytonaSafety.UNSAFE

    refused = RlDataSource(info=replace(agent, **MEASURED, daytona_execution_failures=1))
    assert refused.declaration.daytona_safety is DaytonaSafety.UNSAFE


def test_an_unmeasured_agentic_source_is_unassessed_whatever_it_declares():
    agent = SourceInfo(
        data_restriction=DataRestriction.OPEN,
        upstream_dataset="agent",
        upstream_name="agent",
        build_path="test",
        origin=SourceOrigin.MARIN,
        tags=("agentic",),
    )
    assert RlDataSource(info=agent).declaration.daytona_safety is DaytonaSafety.UNASSESSED
    assert (
        RlDataSource(info=replace(agent, daytona_count_basis="x")).declaration.daytona_safety is DaytonaSafety.UNASSESSED
    )


def test_status_prefers_deprecated_then_excluded_then_inventory():
    deprecated = RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="old",
            upstream_name="old",
            build_path="test",
            origin=SourceOrigin.MARIN,
            tags=(DEPRECATED_TAG,),
        )
    )
    excluded = RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="gone",
            upstream_name="gone",
            build_path="test",
            origin=SourceOrigin.MARIN,
            tags=(DEPRECATED_TAG, EXCLUDED_TAG),
        )
    )
    pointer = RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="new",
            upstream_name="new",
            build_path="test",
            origin=SourceOrigin.MARIN,
            tags=("rlvr",),
        )
    )
    assert deprecated.declaration.status == "Deprecated"
    assert excluded.declaration.status == "Deprecated"
    assert pointer.declaration.status == "Inventory"  # no pipeline: visible, never admitted
    runnable = RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="run",
            upstream_name="run",
            build_path="test",
            origin=SourceOrigin.MARIN,
            tags=("rlvr",),
        ),
        pipeline=lambda source, options: None,
    )
    assert runnable.declaration.status == "Available"


def test_quick_curation_cannot_admit_tasks():
    """A QUICK summary admits nothing regardless of counts; a FULL summary carries them."""
    summary = {
        "status": "complete",
        "source_revision": None,
        "recipe_revision": None,
        "raw_population_count": None,
        "raw_sample_count": None,
        "processed_rows": None,
        "unprocessed_rows": None,
        "verification": None,
    }
    with pytest.raises(ValueError, match="cannot carry admitted tasks"):
        CurationSummary(mode=CurationMode.QUICK, admission_counts=AdmissionCounts(admitted=1), **summary)
    # The same admitted counts are valid on a FULL pass: the mode is the constraint.
    admitted = CurationSummary(mode=CurationMode.FULL, admission_counts=AdmissionCounts(admitted=1), **summary)
    assert admitted.admission_counts.admitted == 1
    # Rejections alone do not trigger the guard; only admissions do.
    rejected = CurationSummary(mode=CurationMode.QUICK, admission_counts=AdmissionCounts(rejected=3), **summary)
    assert rejected.admission_counts.rejected == 3


TERMINAL_BENCH_2_1_SOURCES = ("Harbor:terminal-bench-2.1", "Harbor:terminal-bench-2.1-3trial")
TERMINAL_BENCH_2_1_ARCHIVE = f"https://codeload.github.com/{TERMINAL_BENCH_2_1_REPOSITORY}/tar.gz/"


def test_terminal_bench_declarations_pin_the_commit_addressed_corpus_tree():
    """Both policies resolve one commit-addressed archive and grant its host."""
    sources = all_sources()
    pins = [sources[source_id].config.recipe.source for source_id in TERMINAL_BENCH_2_1_SOURCES]
    assert all(isinstance(pin, HarborArchiveSource) for pin in pins)
    archive = pins[0]
    assert all(pin == archive for pin in pins)
    assert archive.url == f"{TERMINAL_BENCH_2_1_ARCHIVE}{TERMINAL_BENCH_2_1_COMMIT}"
    assert archive.root == "tasks"
    for source_id in TERMINAL_BENCH_2_1_SOURCES:
        declaration = sources[source_id].declaration.pipeline
        assert declaration.source == archive.url
        assert declaration.revision == archive.sha256
        assert download_hosts(sources[source_id].config.recipe) == (urlsplit(TERMINAL_BENCH_2_1_ARCHIVE).hostname,)
