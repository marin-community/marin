# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Native Snowball structural tasks with ordinary assistant prefills."""

import json
import re

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import unsupported
from taskcompendium.convert.structure_closure import structure_closure_task
from taskcompendium.models import VerifyitGrader, verifyit_spec
from taskcompendium.pipeline.controls import reference_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import (
    Controls,
    ImportRejection,
    IntendedUse,
    NormalizedTask,
    RawRow,
)
from verifyit.json_objects import unique_object
from verifyit.spec import StructureClosureSpec

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

REPOSITORY = "open-athena/Snowball-Smartie-RL-2026.10.15.32-Data"
REVISION = "cb728a7636caad3fc6fa6b6ba85a49194d9d69a3"

RUBRIC = """
These tasks complete an unfinished assistant message. Present its text as an assistant prefill and
grade the generated continuation. Historical prompt tokens are provenance, not a model requirement.

The native config.json extras.prefix is the supplied assistant prefix, and extras.expected is the required
completed reference. Check that the reference extends the prefix, preserves required content and closes one
outer structure. The reference is deliberately part of these reproduction tasks; do not flag its presence
as accidental answer leakage. The grader scores the first completed outer region and gives zero when any
output follows it. Rows whose prefix ends inside a word of the reference are rejected: a tokenizer splits such
a word into tokens the model never sees in that order, so the continuation is mostly unsolvable.

Keep the native development validation split for evaluation. It was repeatedly used during development;
it is not an independent final benchmark. Static closure checks and controls do not establish RL efficacy.
"""


def is_structural_row(row: dict, _context: ConversionContext) -> bool:
    native = json.loads(row["lowered_task_spec"], object_pairs_hook=unique_object)
    return native["task"]["source"]["dataset"] == "structure-closure"


PREFIX_SPLITS_WORD = "prefix_splits_word"
_WORD_CHARACTER = re.compile(r"\w")


def splits_word(prefix: str, expected: str) -> bool:
    """Whether the prefix stops between two word characters of the reference, as in ``"weather_f|orecast"``.

    A tokenizer-free stand-in for a cut inside a token: subword vocabularies merge runs of word
    characters, so the prefix ends on a token the full reference would not contain.
    """
    following = expected[len(prefix) : len(prefix) + 1]
    return bool(prefix) and bool(_WORD_CHARACTER.match(prefix[-1])) and bool(_WORD_CHARACTER.match(following))


def convert(row: RawRow, _context: ConversionContext) -> NormalizedTask | ImportRejection:
    converted = structure_closure_task(row)
    if isinstance(converted, ImportRejection):
        return converted
    grader = converted.task.grader
    assert isinstance(grader, VerifyitGrader)
    spec = verifyit_spec(grader)
    assert isinstance(spec, StructureClosureSpec)
    if splits_word(spec.prefix, spec.expected):
        cut = len(spec.prefix)
        # Not a source defect: those count toward rejecting the whole source, and the other rows are sound.
        return unsupported(
            PREFIX_SPLITS_WORD,
            f"{row.id}: prefix ends inside a word ({spec.expected[max(0, cut - 12) : cut + 12]!r})",
        )
    return converted


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="structure-closure",
                upstream_name="structure-closure",
                subset="validation" if intended_use == IntendedUse.EVAL else None,
                build_path="SnowballV01",
                origin=SourceOrigin.OPENATHENA,
                family="structural",
                tags=("rlvr", "single-turn", "structural-closure", "assistant-prefill"),
                notes="Text assistant prefills; validation is a reused development panel.",
            ),
            config=CurationRecipe(
                name=f"snowball-v01-structure-closure-{split}",
                version="3",
                source=HfSource(
                    REPOSITORY, REVISION, (f"{split}.parquet",), SourceFormat.PARQUET, select=is_structural_row
                ),
                convert=convert,
                intended_use=intended_use,
                rubric=RUBRIC,
                controls=Controls(golden=reference_reply),
            ),
            pipeline=process_rows,
        )
        for split, intended_use, count in (
            ("train", IntendedUse.TRAIN, 57_364),
            ("validation", IntendedUse.EVAL, 243),
        )
    ]
