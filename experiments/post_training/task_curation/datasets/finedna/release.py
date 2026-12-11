# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Source recipes for separately selectable groups of the FineDNA RL mix."""

from collections.abc import Mapping
from dataclasses import dataclass

from finestore.rl.curation import SourceOrigin
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.image import TaskResource
from taskcompendium.convert.script_grader import script_package
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.models import TaskSpec, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, Converter, IntendedUse, RawRow
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo

RELEASE = "e918c3649ffc614684d10e46e1eb5ba41170e7f9"
SHARD = "rl/mix/train-00000-of-00001.parquet"


@dataclass(frozen=True)
class TaskGroup:
    group: str

    def __call__(self, data: Mapping[str, object], _context: ConversionContext) -> bool:
        return data["task_group"] == self.group


def graded_conversation(
    row: RawRow, context: ConversionContext, scorer: tuple[TaskResource, ...], reference: Mapping[str, object]
) -> TaskSpec:
    events = tuple(TextMessage.model_validate(turn) for turn in row.data["prompt"])
    package = script_package(
        scorer,
        reference,
        environment=required_grader_environment(context),
        timeout=10.0,
        answer_path=DEFAULT_OUTPUT,
    )
    return conversation_task(row, events=events, package=package)


def group_source(
    group: str, family: str, convert: Converter, controls: Controls, *, version: str, turn_format: str = "single-turn"
) -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            origin=SourceOrigin.HUGGINGFACEBIO,
            upstream_dataset="FineDNA",
            upstream_name="FineDNA",
            subset=group,
            build_path="FineDNA RL mix",
            family=family,
            tags=("rlvr", turn_format, "genomics"),
            data_restriction=DataRestriction.OPEN,
        ),
        config=CurationRecipe(
            name="finedna-" + group.replace("_", "-"),
            source=HfSource("HuggingFaceBio/FineDNA", RELEASE, (SHARD,), SourceFormat.PARQUET, select=TaskGroup(group)),
            convert=convert,
            version=version,
            intended_use=IntendedUse.TRAIN,
            controls=controls,
            grader=GRADER_PACKAGES,
        ),
        pipeline=process_rows,
    )
