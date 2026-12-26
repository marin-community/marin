# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Named offline DSpark recipes."""

from collections.abc import Callable
from functools import partial
from types import MappingProxyType

from marin.execution.lazy import ArtifactStep

from experiments.post_training.drafting import mochi
from experiments.post_training.drafting.dspark_recipe import MOCHI_STEP_400407, OfflineDSpark
from experiments.post_training.drafting.mochi_mix import scaled_mix, smoke_mix

# A preset builds a complete recipe for an output prefix and returns the mix it trains on.
Preset = Callable[[str], tuple[OfflineDSpark, ArtifactStep]]

# The Mochi teacher's deployment, shared by every Mochi preset.
_on_mochi = partial(OfflineDSpark, teacher=MOCHI_STEP_400407, teacher_replicas=8, trainer_ranks=1)


def _mochi_agentic(prefix: str) -> tuple[OfflineDSpark, ArtifactStep]:
    mix = smoke_mix()
    recipe = _on_mochi(
        data=mix.path(prefix),
        mochi_sample=mochi.Sample.SMOKE,
        max_steps=3,
        max_sequence_length=8192,
        max_anchors=1024,
        draft_layers=1,
        draft_intermediate_size=4096,
    )
    return recipe, mix


def _mochi_agentic_epoch(prefix: str) -> tuple[OfflineDSpark, ArtifactStep]:
    mix = smoke_mix()
    recipe = _on_mochi(
        data=mix.path(prefix),
        mochi_sample=mochi.Sample.ALL,
        max_steps=4_000,
        max_sequence_length=8192,
        max_anchors=1024,
        draft_layers=1,
        draft_intermediate_size=4096,
    )
    return recipe, mix


def _mochi_agentic_50m(prefix: str) -> tuple[OfflineDSpark, ArtifactStep]:
    mix = scaled_mix()
    recipe = _on_mochi(
        data=mix.path(prefix),
        mochi_sample=mochi.Sample.ALL,
        max_steps=15_000,
        max_sequence_length=8192,
        max_anchors=1024,
        draft_layers=1,
        draft_intermediate_size=4096,
    )
    return recipe, mix


def _mochi_agentic_50m_two_layer(prefix: str) -> tuple[OfflineDSpark, ArtifactStep]:
    mix = scaled_mix()
    recipe = _on_mochi(
        data=mix.path(prefix),
        mochi_sample=mochi.Sample.ALL,
        max_steps=15_000,
        max_sequence_length=8192,
        max_anchors=1024,
        draft_layers=2,
        draft_intermediate_size=6144,
    )
    return recipe, mix


PRESETS: MappingProxyType[str, Preset] = MappingProxyType(
    {
        "mochi-agentic": _mochi_agentic,
        "mochi-agentic-epoch": _mochi_agentic_epoch,
        "mochi-agentic-50m": _mochi_agentic_50m,
        "mochi-agentic-50m-two-layer": _mochi_agentic_50m_two_layer,
    }
)
