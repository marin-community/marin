# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nibbling exact-math: closed-form problems answered in one reply and graded by the shipped SymPy verifier.

The Harbor package gives the agent a terminal that accepts one submission and no other command. The
problem needs no machine, so the task is a plain conversation whose final message is the submission. The
package's own ``verify.py`` and ``grading.py`` grade that message against ``question.json``.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.grader import GraderPackage
from taskcompendium.importers.harbor.package import PACKAGE_REWARD
from taskcompendium.importers.harbor.sources import directory_resources
from taskcompendium.models import GraderMachine, ScriptGrader, StatedFormat, TaskSpec, TextMessage
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, IntendedUse, RawRow, Reply
from taskcompendium.runtime.resources import resource_bytes
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.datasets.environments import NIBBLING_EXACT_MATH_GRADER
from experiments.post_training.task_curation.datasets.nibbling.packages import (
    BUILD_PATH,
    REPO,
    REVISION,
    UPSTREAM_DATASET,
    package_rows,
    unpack,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

VERSION = "1"
FILES = ("exact-math/*/*.tar.gz",)
VERIFIER_FILES = ("verify.py", "grading.py", "question.json")
"""What grading a final message reads; the package's other tests check its submission terminal's trace."""
VERIFIER_TIMEOUT = 120.0
"""The package's own verifier timeout."""

HELD_OUT_FAMILIES = frozenset(
    {
        "butcher_truncation_constant",
        "dirichlet_simplex_frontier",
        "johnson_graph_hitting_time",
        "macwilliams_weight_coefficient",
        "optimal_sor_parameter",
        "overlap_stopping_process",
        "quadrature_error_constant",
    }
)
"""The seven smallest of the 16 problem families, held out whole.

They hold 85 tasks and the other nine hold 797, the held-out and train counts on the dataset card. The
card does not name its held-out tasks, so this split is inferred, not confirmed.
"""


def is_held_out(row: dict[str, Any], _context: ConversionContext) -> bool:
    return row["metadata"]["family_id"] in HELD_OUT_FAMILIES


def is_training(row: dict[str, Any], context: ConversionContext) -> bool:
    return not is_held_out(row, context)


def convert_problem(row: RawRow, context: ConversionContext) -> TaskSpec:
    """The package's instruction as the only message, graded by its verifier."""
    with TemporaryDirectory(prefix="nibbling-exact-math-") as root:
        package = unpack(row.data, Path(root))
        instruction = (package / "instruction.md").read_text(encoding="utf-8")
        tests = {resource.path: resource for resource in directory_resources(package / "tests")}
    grader = ScriptGrader(
        argv=("python3", "/tests/verify.py", "--answer", DEFAULT_OUTPUT),
        cwd="/",
        placement=GraderMachine(environment=required_grader_environment(context)),
        answer_path=DEFAULT_OUTPUT,
        # A comparison the verifier cannot resolve exits nonzero without a reward file, so it is a grading
        # failure rather than a zero.
        reward=PACKAGE_REWARD,
        timeout=VERIFIER_TIMEOUT,
    )
    task = conversation_task(
        row,
        events=(TextMessage(role="user", content=instruction),),
        package=GraderPackage(grader, tuple(tests[path] for path in VERIFIER_FILES)),
        answer_format=StatedFormat(),
    )
    metadata = row.data["metadata"]
    return task.model_copy(
        update={
            "tags": ("math", "nibbling", "exact-math"),
            "labels": {
                "native_id": row.data["name"],
                "family_id": metadata["family_id"],
                "difficulty": metadata["difficulty"],
            },
        }
    )


def reference_answer(task: TaskSpec) -> Reply:
    """The package's reference expression as the final reply."""
    question = next(resource for resource in task.resources.verifier if resource.path == "question.json")
    return answer_reply(task, json.loads(resource_bytes(question))["reference_answer"])


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.BASE_LABS,
                upstream_dataset=UPSTREAM_DATASET,
                upstream_name="Nibbling exact-math",
                subset="exact-math",
                variant=variant,
                build_path=BUILD_PATH,
                family="math-answer",
                task_format=TaskFormat.HARBOR,
                tags=("rlvr", "single-turn", "license:apache-2.0"),
                notes=(
                    "Exact closed-form problems from Base Labs' Nibbling training set. The package's submission-only "
                    "terminal is replaced by the final message; its SymPy verifier is unchanged. Whole problem "
                    "families are held out. The dataset card gives only the split sizes, so the held-out families "
                    "are inferred from them."
                ),
            ),
            config=CurationRecipe(
                name=name,
                version=VERSION,
                source=HfSource(REPO, REVISION, FILES, SourceFormat.GENERATED, select=select, read=package_rows),
                convert=convert_problem,
                intended_use=intended_use,
                controls=Controls(golden=reference_answer),
                grader=NIBBLING_EXACT_MATH_GRADER,
            ),
            pipeline=process_rows,
        )
        for name, variant, intended_use, select in (
            ("nibbling-exact-math", None, IntendedUse.TRAIN, is_training),
            ("nibbling-exact-math-heldout", "heldout", IntendedUse.EVAL, is_held_out),
        )
    ]
