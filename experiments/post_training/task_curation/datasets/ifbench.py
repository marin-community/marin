# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The IFBench multi-constraint training split, graded with verifyit's IFEval checks.

Each row pairs a prompt with a bundle of IFEval instructions and their arguments. verifyit resolves
those instructions, so the reward is the fraction of constraints the reply satisfies, the same
partial-credit shape the source verifier reported. Instructions verifyit cannot resolve fail closed,
and the response-language check is rejected because verifyit's detector is an approximation that one
hint word passes.
"""

import ast
import json
from dataclasses import asdict

from finestore.rl.status_taxonomy import DataRestriction
from pydantic import ValidationError
from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.convert.script_grader import script_package
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.models import ConversationInput, StatedFormat, TaskSpec, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow
from verifyit.grade import InvalidTask
from verifyit.modes.grade_ifeval import resolve_checks
from verifyit.spec import DEFAULT_OUTPUT, Constraint

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.skyrl.ifeval import GRADER_TIMEOUT, IFEVAL_GRADE
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

REPO = "allenai/IF_multi_constraints_upto5"
REVISION = "2e3a77407b7fce69f95b248d64a884e3ae1c2423"
FILES = ("data/train-00000-of-00001.parquet",)
VERSION = "ifbench-train-ifeval-2026.12.22.1"
LANGUAGE_CONSTRAINT = "language:response_language"
RUBRIC = """
Compare every public requirement with the hidden IFEval instruction IDs and arguments.
Flag contradictory constraints, impossible word or letter bounds, absent requested inputs, or a
mismatch between the public wording and the checks verifyit resolves.
Formal constraint rewards alone do not certify useful content. The reward is the fraction of
constraints satisfied. This is the training split; IFBench test questions are excluded upstream.
"""


def constraint_bundle(value: str) -> dict:
    """Decode the release's Python-literal singleton wrapper without evaluating code."""
    bundles = ast.literal_eval(value)
    if not isinstance(bundles, list) or len(bundles) != 1:
        raise ValueError("Expected one IFBench constraint bundle")
    bundle = bundles[0]
    if isinstance(bundle, str):
        bundle = json.loads(bundle)
    if not isinstance(bundle, dict):
        raise ValueError("Expected a constraint dictionary")
    names, arguments = bundle.get("instruction_id"), bundle.get("kwargs")
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name for name in names)
        or not isinstance(arguments, list)
        or len(names) != len(arguments)
        or not all(argument is None or isinstance(argument, dict) for argument in arguments)
    ):
        raise ValueError("Constraint names and arguments must be nonempty aligned arrays")
    return bundle


def constraints(bundle: dict) -> tuple[Constraint, ...]:
    """The verifyit constraints for one bundle, refusing every instruction verifyit cannot resolve."""
    built = tuple(
        Constraint(name, {key: value for key, value in (argument or {}).items() if value is not None})
        for name, argument in zip(bundle["instruction_id"], bundle["kwargs"], strict=True)
    )
    resolve_checks(built)
    return built


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    try:
        checks = constraints(constraint_bundle(row.data["ground_truth"]))
        events = tuple(TextMessage.model_validate(message) for message in row.data["messages"])
        ConversationInput(events=events)
    except InvalidTask as error:
        return unsupported("unsupported_ifeval_constraint", str(error))
    except (ValueError, SyntaxError, KeyError, TypeError, ValidationError) as error:
        return source_defect("invalid_ifbench_contract", str(error))
    if any(check.name == LANGUAGE_CONSTRAINT for check in checks):
        return unsupported("unsupported_ifeval_constraint", "The response-language check needs a detector")
    package = script_package(
        IFEVAL_GRADE,
        {"constraints": [asdict(check) for check in checks]},
        environment=required_grader_environment(context),
        timeout=GRADER_TIMEOUT,
        answer_path=DEFAULT_OUTPUT,
    )
    evidence = {key: value for key, value in row.data.items() if key not in {"messages", "ground_truth", "path"}}
    # The prompt states the formats the checks read, such as JSON wrapping or a <<title>>.
    return conversation_task(row, events=events, package=package, evidence=evidence, answer_format=StatedFormat())


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.ALLENAI,
                upstream_dataset="IF_multi_constraints_upto5",
                upstream_name="IFBench training split",
                build_path="IFBench training intake",
                family="instruction-following",
                tags=("license:odc-by",),
                task_format=TaskFormat.TASKCOMPENDIUM,
                notes=(
                    "The released 95,373-row multi-constraint training split scored with verifyit's IFEval checks: "
                    "the reward is the fraction of the row's constraints the reply satisfies, matching the source "
                    "verifier's partial-credit shape. Rows whose instructions verifyit cannot resolve fail closed at "
                    "conversion, and the response-language check is rejected because verifyit's detector is an "
                    "approximation. No released answer is used as an oracle; the split is the training population, "
                    "not the IFBench test questions."
                ),
            ),
            config=CurationRecipe(
                name="ifbench-train",
                source=HfSource(REPO, REVISION, FILES, SourceFormat.PARQUET),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                rubric=RUBRIC,
                controls=Controls(),
                grader=GRADER_PACKAGES,
            ),
        )
    ]
