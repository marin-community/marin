# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sample the conversations an SFT source contributes to curriculum classification.

Classification reads a deterministic panel rather than every conversation of every
source, so a source with millions of rows costs the same classification budget as
one with a thousand. The panel is the head of one seeded ordering
(``seeded_order``), the same sampler the TaskSpec curriculum pipeline uses, and both
its size and seed travel on the receipt so a reader can rebuild exactly the
sampled set.

The larger curriculum panel contains the smaller content-QC panel: both rank every
conversation by the same seeded order, so the first 100 of the 2,000 are the 100 the
QC panel holds. One source therefore has one sample basis, stated once.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial

from finestore.sft import SFT_CURRICULUM_SAMPLE_SIZE, SftCurriculumSample
from finestore.sft_qc import SFT_QC_PANEL_SIZE, panel_sha256
from marin.datakit.sft_qc import SFT_QC_SEED
from taskcompendium.pipeline.sampling import seeded_order, seeded_sample

SFT_CURRICULUM_SEED = 0
"""The seed every SFT curriculum panel is drawn with."""


@dataclass(frozen=True)
class SftCurriculumPanel:
    """One source's seeded curriculum panel and the basis that identifies it."""

    sample: SftCurriculumSample
    conversation_ids: tuple[str, ...]


def sft_curriculum_panel(
    conversation_ids: Iterable[str],
    *,
    population_size: int,
    sample_size: int = SFT_CURRICULUM_SAMPLE_SIZE,
    seed: int = SFT_CURRICULUM_SEED,
) -> SftCurriculumPanel:
    """Select the seeded curriculum panel over one source's retained conversations."""
    count, selected = seeded_sample(conversation_ids, size=sample_size, key=partial(seeded_order, seed=seed))
    if count != population_size:
        raise ValueError(f"The curriculum population holds {count} conversations, not {population_size}")
    if not selected:
        raise ValueError("An SFT curriculum panel needs a non-empty retained population")
    return SftCurriculumPanel(
        sample=SftCurriculumSample(
            population_size=count,
            sample_size=len(selected),
            seed=seed,
            sample_sha256=panel_sha256(selected),
        ),
        conversation_ids=tuple(selected),
    )


def qc_panel_ids(panel: SftCurriculumPanel) -> tuple[str, ...]:
    """The content-QC panel: the first 100 conversations of the same seeded ordering.

    The panels share one ordering over one population, so this is the sample an
    independent 100-conversation draw with the same seed returns.
    """
    if panel.sample.seed != SFT_QC_SEED:
        raise ValueError("The content-QC panel needs the seed its ordering was drawn with")
    return panel.conversation_ids[:SFT_QC_PANEL_SIZE]
