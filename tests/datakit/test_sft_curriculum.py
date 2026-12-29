# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior contracts for the seeded SFT curriculum panel."""

import hashlib
import json

import pytest
from finestore.sft import SFT_CURRICULUM_SAMPLE_SIZE, SftCurriculumSample
from finestore.sft_qc import SFT_QC_PANEL_SIZE
from finestore.sft_sample import SFT_SAMPLE_SEED
from marin.datakit.sft_curriculum import qc_panel_ids, sft_curriculum_panel
from pydantic import ValidationError
from taskcompendium.pipeline.sampling import seeded_order


def conversation_ids(count: int) -> list[str]:
    return [f"conversation-{index:05d}" for index in range(count)]


def seeded_panel(ids: list[str], size: int, seed: int) -> list[str]:
    """The head of one seeded ordering, computed independently of the sampler."""
    return sorted(ids, key=lambda identifier: seeded_order(identifier, seed))[:size]


def test_the_same_seed_rebuilds_the_same_panel():
    ids = conversation_ids(2500)
    first = sft_curriculum_panel(ids, population_size=2500)
    second = sft_curriculum_panel(ids, population_size=2500)
    assert first == second
    assert first.conversation_ids == tuple(seeded_panel(ids, SFT_CURRICULUM_SAMPLE_SIZE, 0))
    assert len(first.conversation_ids) == SFT_CURRICULUM_SAMPLE_SIZE


def test_a_different_seed_draws_a_different_panel():
    ids = conversation_ids(2500)
    default = sft_curriculum_panel(ids, population_size=2500)
    shifted = sft_curriculum_panel(ids, population_size=2500, seed=7)
    assert default.sample.seed == 0
    assert shifted.sample.seed == 7
    assert shifted.conversation_ids == tuple(seeded_panel(ids, SFT_CURRICULUM_SAMPLE_SIZE, 7))
    assert set(default.conversation_ids) != set(shifted.conversation_ids)


def test_the_sampled_basis_is_recorded_so_a_reader_can_rebuild_it():
    ids = conversation_ids(5000)
    panel = sft_curriculum_panel(ids, population_size=5000)
    assert panel.sample.model_dump(mode="json") == {
        "population_size": 5000,
        "sample_size": SFT_CURRICULUM_SAMPLE_SIZE,
        "seed": 0,
        "sample_sha256": (
            hashlib.sha256(json.dumps(sorted(panel.conversation_ids), separators=(",", ":")).encode()).hexdigest()
        ),
    }


def test_a_source_below_the_floor_is_classified_in_full():
    ids = conversation_ids(37)
    panel = sft_curriculum_panel(ids, population_size=37)
    assert (panel.sample.population_size, panel.sample.sample_size) == (37, 37)
    assert sorted(panel.conversation_ids) == ids


def test_a_panel_refuses_a_population_it_does_not_cover():
    with pytest.raises(ValueError, match="holds 3 conversations, not 4"):
        sft_curriculum_panel(conversation_ids(3), population_size=4)
    with pytest.raises(ValueError, match="non-empty retained population"):
        sft_curriculum_panel([], population_size=0)
    with pytest.raises(ValidationError, match="fixed floor over the retained population"):
        SftCurriculumSample(population_size=5000, sample_size=100, seed=0, sample_sha256="a" * 64)


def test_the_content_qc_panel_is_the_head_of_the_curriculum_panel():
    """QC and curriculum read one sample basis: one seeded ordering over one population."""
    ids = conversation_ids(2500)
    curriculum = sft_curriculum_panel(ids, population_size=2500)
    assert qc_panel_ids(curriculum) == tuple(seeded_panel(ids, SFT_QC_PANEL_SIZE, SFT_SAMPLE_SEED))
    assert SFT_SAMPLE_SEED == curriculum.sample.seed
