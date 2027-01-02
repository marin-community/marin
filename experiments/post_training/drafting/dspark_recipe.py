# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline DSpark recipes: the teacher, its training data, and the draft training budget."""

from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from levanter.models.snowball import SnowballConfig
from marin.training.drafting.dspark_data import DraftDataConfig, GrugShape
from marin.training.drafting.dspark_distillation import DEFAULT_DRAFT_SEED, DraftRecipe

from experiments.grug.moe_hero_ep.heuristic import HERO_MODEL
from experiments.post_training.drafting import mochi
from experiments.post_training.mochi_assets import (
    MOCHI_STEP_400407_EXPORT,
    MOCHI_TOKENIZER_REVISION,
    MOCHI_TOKENIZER_URI,
)


class TeacherFamily(StrEnum):
    SNOWBALL = "snowball"
    MOCHI = "mochi"


_SNOWBALL = SnowballConfig()
_TARGETS = MappingProxyType(
    {
        TeacherFamily.SNOWBALL: (
            GrugShape.from_hf_config(_SNOWBALL.to_hf_config(_SNOWBALL.vocab_size).to_dict()),
            (2, 12, 22),
        ),
        TeacherFamily.MOCHI: (
            GrugShape.from_hf_config(HERO_MODEL.to_hf_config(HERO_MODEL.vocab_size).to_dict()),
            (2, 24, 45),
        ),
    }
)


@dataclass(frozen=True)
class CompletedSFT:
    """A Hub commit or a completed Marin producer and its HF subdirectory."""

    family: TeacherFamily
    source: str
    relative_path: str = ""
    tokenizer_source: str | None = None
    artifact_version: str | None = None


MOCHI_STEP_400407 = CompletedSFT(
    family=TeacherFamily.MOCHI,
    source=MOCHI_STEP_400407_EXPORT,
    tokenizer_source=f"hf://{MOCHI_TOKENIZER_URI}@{MOCHI_TOKENIZER_REVISION}",
    artifact_version="2026.11.13",
)


@dataclass(frozen=True)
class OfflineDSpark:
    teacher: CompletedSFT
    data: str
    max_steps: int
    teacher_replicas: int
    trainer_ranks: int
    draft_layers: int
    draft_intermediate_size: int | None
    max_sequence_length: int = 32768
    max_anchors: int = 12288
    seed: int = DEFAULT_DRAFT_SEED
    mochi_sample: mochi.Sample = mochi.Sample.ALL
    markov_rank: int = 256
    # Teacher layers whose hidden states feed the draft; None uses the family's default taps.
    feature_taps: tuple[int, ...] | None = None

    def training_recipe(self) -> DraftRecipe:
        shape, default_taps = _TARGETS[self.teacher.family]
        return DraftRecipe(
            data=DraftDataConfig(
                shape=shape,
                mask_token_id=128004,
                max_sequence_length=self.max_sequence_length,
            ),
            draft_layers=self.draft_layers,
            draft_intermediate_size=self.draft_intermediate_size,
            markov_rank=self.markov_rank,
            feature_taps=default_taps if self.feature_taps is None else self.feature_taps,
            max_anchors=self.max_anchors,
            max_steps=self.max_steps,
            trainer_ranks=self.trainer_ranks,
            teacher_replicas=self.teacher_replicas,
            cross_entropy_weight=0.1,
            total_variation_weight=0.9,
            optimizer="muon",
            lr_schedule="linear",
            seed=self.seed,
        )
