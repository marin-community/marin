# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Requalify the pinned StructEval retained TaskSpecs for their eval lexical receipt.

The exclusion claim is the missing EVAL lexical measurement at the current release pin: the
release's own receipt binds the upstream dataset identity, not the release the catalog declares.
The repair retains every task contract, rebinds the ingestion identity, and lets the pipeline's
lexical stage measure the frozen evaluation corpus at this pin.

The retained grader also carries the shipped-script defect the sampled controls caught: the
evaluator script imports the official path-grammar module from the repository tree, which no
fresh grading machine carries. The repair ships that module beside the script under ``/tests``
at its package path, leaving the official protocol bytes untouched. The binding also declares
the official reward an invalid submission earns: the evaluator's parse credit for formats
whose empty document parses truthily (CSV).
"""

import json
from pathlib import Path

from finestore.rl.curation import TaskFormat
from taskcompendium.models import NoGrader, TaskSpec, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, NormalizationChange, NormalizedTask, RawRow, Reply
from taskcompendium.runtime.resources import inline_resource, resource_bytes

from experiments.post_training.task_curation.datasets.structeval import GRADER_PATH_GRAMMAR_RESOURCE
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding

HERE = Path(__file__).parent

PARSE_CREDIT = 0.2
"""The official evaluator's parse credit, awarded whenever the reply parses truthily with no
matched metric paths. CSV reads any line as a record and YAML accepts any plain scalar, so
those formats cannot score below the credit on any submission; the other formats fail to
parse unstructured text and score zero."""
PARSE_CREDIT_FORMATS = frozenset({"csv", "yaml"})


def negative(task: TaskSpec) -> Reply:
    """A known-invalid submission: nonempty text that is not a structured document."""
    return Reply(TextMessage(role="assistant", content="This reply is not a structured document."))


def negative_reward(task: TaskSpec) -> float:
    """The official reward an invalid submission earns: parse credit alone, for the formats
    whose parser accepts unstructured text."""
    config = json.loads(
        resource_bytes(next(resource for resource in task.resources.verifier if resource.path == "config.json"))
    )
    return PARSE_CREDIT if str(config["output_type"]).lower() in PARSE_CREDIT_FORMATS else 0.0


def convert(row: RawRow, _context: ConversionContext) -> NormalizedTask:
    original = TaskSpec.model_validate_json(row.data["task_spec"])
    if isinstance(original.grader, NoGrader):
        raise ValueError("StructEval repair requires the official non-renderable evaluator grader")
    shipped = [resource for resource in original.resources.verifier if resource.path != GRADER_PATH_GRAMMAR_RESOURCE]
    repaired = original.model_copy(
        update={
            "id": row.id,
            "source": row.source,
            "resources": original.resources.model_copy(
                update={
                    "verifier": (
                        *shipped,
                        inline_resource(GRADER_PATH_GRAMMAR_RESOURCE, (HERE / "structeval_paths.py").read_bytes()),
                    )
                }
            ),
        }
    )
    changes = list(
        NormalizationChange(
            field=name,
            reason="Requalification at the pinned Atlas input through the maintained repair workflow",
            original=before,
            replacement=after,
        )
        for name, before, after in (
            ("id", original.id, repaired.id),
            ("source", original.source.model_dump_json(), repaired.source.model_dump_json()),
        )
        if before != after
    )
    if all(resource.path != GRADER_PATH_GRAMMAR_RESOURCE for resource in original.resources.verifier):
        changes.append(
            NormalizationChange(
                field="resources.verifier",
                reason=(
                    "Ship the official path-grammar module beside the evaluator script: the retained "
                    "grader imports it from the repository tree, which no fresh grading machine carries."
                ),
                original="The evaluator script imports the grammar from the repository package alone.",
                replacement="The grammar module ships at its package path below /tests beside grade.py.",
            )
        )
    return NormalizedTask(repaired, tuple(changes))


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=Controls(negative=negative, negative_reward=negative_reward),
)
