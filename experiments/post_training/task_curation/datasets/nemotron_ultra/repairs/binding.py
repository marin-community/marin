# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared repair bindings for the 2026-11-30 mopd grader repair.

The eight formerly ungraded mopd components (four preference rows the GenRM
absolute judge grades, four SWE next-action rows the semantic tool-action judge
grades) re-enter through ``atlas-repair`` from their immutable blend pin. The
ingest graph's conversion stage builds its recipe from the config's converter
module alone — no ``prepare`` and no staged auxiliary inputs — so each repair
binding carries its own row selection: the preference modules select their
component by ``dataset`` field, and the SWE modules select their split by the
vendored SWE-Gym instance-id list (byte-identical to the pinned
``SWE-Gym/SWE-Gym`` membership file, the list ``SweRows`` reads at the
declaration), keeping every selection identical to the declaration's own.
"""

from pathlib import Path

from finestore.rl.curation import TaskFormat
from taskcompendium.convert.nemotron_ultra import blend_component
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.nemotron_ultra.components import SweSplit
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding

HERE = Path(__file__).parent
SWE_GYM_INSTANCE_IDS_PATH = HERE / "swe_gym_instance_ids.txt"


def swe_gym_instance_ids() -> frozenset[str]:
    """The vendored SWE-Gym membership list, identical to the pinned declaration input."""
    return frozenset(line for line in SWE_GYM_INSTANCE_IDS_PATH.read_text().splitlines() if line)


class ComponentSelect:
    """Select the rows of one blend component, as the declaration's ``ComponentRows`` does."""

    def __init__(self, component: str) -> None:
        self.component = component

    def __call__(self, row: dict, _context: ConversionContext) -> bool:
        return blend_component(row) == self.component


class SweSplitSelect:
    """Select one SWE component's split by the vendored SWE-Gym membership list.

    Mirrors the declaration's ``SweRows``: SWE-Gym split rows are members of
    the pinned SWE-Gym instance list; SWE-rebench split rows are every other
    instance. Reading the vendored list — not ``context.inputs`` — keeps the
    selection working in the repair flow, which stages no auxiliary inputs.
    """

    def __init__(self, component: str, split: SweSplit) -> None:
        self.component = component
        self.split = split

    def __call__(self, row: dict, _context: ConversionContext) -> bool:
        if blend_component(row) != self.component:
            return False
        members = swe_gym_instance_ids()
        return (row["metadata"]["instance_id"] in members) == (self.split == SweSplit.SWE_GYM)


def preference_repair(component, convert, controls) -> RowConverterBinding:
    """The GenRM-judged preference components' repair binding."""
    return RowConverterBinding(
        convert=convert,
        source_format=SourceFormat.JSONL,
        task_format=TaskFormat.MARINSKYRL,
        grader=GRADER_PACKAGES,
        controls=controls,
        select=ComponentSelect(component),
    )


def swe_repair(component, split, convert, controls) -> RowConverterBinding:
    """The semantic tool-action-judged SWE components' repair binding."""
    return RowConverterBinding(
        convert=convert,
        source_format=SourceFormat.JSONL,
        task_format=TaskFormat.MARINSKYRL,
        grader=GRADER_PACKAGES,
        controls=controls,
        select=SweSplitSelect(component, split),
    )
