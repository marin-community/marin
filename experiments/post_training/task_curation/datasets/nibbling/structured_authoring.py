# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nibbling structured-authoring: write a document in a format defined by the task, from a source article.

The package's rule checks run first. A document that parses and scores above zero then goes to a judge, which
labels each of its claims as supported by the article or not, by majority over three draws.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from shellbox.image import TaskResource
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.grader import GraderPackage
from taskcompendium.importers.harbor.sources import directory_resources
from taskcompendium.models import StatedFormat, TaskSpec, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import IntendedUse, RawRow
from taskcompendium.runtime.grading import JUDGE_RELAY_URL
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets.environments import NIBBLING_JUDGED_GRADER
from experiments.post_training.task_curation.datasets.nibbling.judged_script import (
    ANSWER_PATH,
    JUDGE_KEY_VARIABLE,
    judged_script,
)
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
FILES = ("structured-authoring/*/*.tar.gz",)
RULEBOOK = "rulebook.json"
PACKAGE_JUDGE = "moonshotai/Kimi-K3"
JUDGE_MODEL = "moonshotai/kimi-k3"
"""OpenRouter's name for ``PACKAGE_JUDGE``."""
CLAIM_CRITERION = "Does the source article support this claim of the document?"
JUDGE_REQUEST_TIMEOUT = 300.0
VERIFIER_TIMEOUT = 600.0
"""The package's own timeouts."""
RESOURCE_BUDGET_BYTES = 2_000_000
HELD_OUT_SHARE = 8
"""One in this many tasks is held out, close to the card's 150 of 1,166."""


def is_held_out(row: dict[str, Any], _context: ConversionContext) -> bool:
    """Split by source article. Each task has its own, and its page id is stable."""
    return row["metadata"]["article_pageid"] % HELD_OUT_SHARE == 0


def is_training(row: dict[str, Any], context: ConversionContext) -> bool:
    return not is_held_out(row, context)


def relayed_rulebook(rulebook: str) -> TaskResource:
    """The package's rulebook with its judge reached through the relay."""
    rules = json.loads(rulebook)
    claims = rules["claims"]
    if claims["model"] != PACKAGE_JUDGE:
        raise ValueError(f"The package judges claims with {claims['model']!r}, not {PACKAGE_JUDGE!r}")
    rules["claims"] = {**claims, "model": JUDGE_MODEL, "base_url": JUDGE_RELAY_URL, "key_env": JUDGE_KEY_VARIABLE}
    return inline_resource(RULEBOOK, json.dumps(rules, ensure_ascii=False).encode())


def convert_document(row: RawRow, context: ConversionContext) -> TaskSpec:
    with TemporaryDirectory(prefix="nibbling-authoring-") as root:
        package = unpack(row.data, Path(root))
        instruction = (package / "instruction.md").read_text(encoding="utf-8")
        rulebook = relayed_rulebook((package / "tests" / RULEBOOK).read_text(encoding="utf-8"))
        tests = [file for file in directory_resources(package / "tests") if file.path != RULEBOOK]
    grader = judged_script(
        ("python3", "-I", "/tests/verify.py", "--answer", ANSWER_PATH, "--out-dir", "/logs/verifier"),
        required_grader_environment(context),
        model=JUDGE_MODEL,
        criteria=(CLAIM_CRITERION,),
        request_timeout=JUDGE_REQUEST_TIMEOUT,
        timeout=VERIFIER_TIMEOUT,
    )
    task = conversation_task(
        row,
        events=(TextMessage(role="user", content=instruction),),
        package=GraderPackage(grader, (*tests, rulebook)),
        answer_format=StatedFormat(),
    )
    metadata = row.data["metadata"]
    return task.model_copy(
        update={
            "tags": ("instruction-following", "nibbling", "structured-authoring"),
            "labels": {
                "native_id": row.data["name"],
                "syntax_family": metadata["syntax_family"],
                "output_type": metadata["output_type"],
            },
        }
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.BASE_LABS,
                upstream_dataset=UPSTREAM_DATASET,
                upstream_name="Nibbling structured-authoring",
                subset="structured-authoring",
                variant=variant,
                build_path=BUILD_PATH,
                family="instruction-following",
                task_format=TaskFormat.HARBOR,
                tags=("llm-judge", "single-turn", "license:apache-2.0", "license:cc-by-sa-4.0"),
                notes=(
                    "Write a quiz, report, poster or presentation in a format the prompt defines, from a Wikipedia "
                    "article. Rule checks and a Kimi K3 claims judge must all pass. The dataset card does not name "
                    "its 150 held-out tasks, so this split differs from theirs."
                ),
            ),
            config=CurationRecipe(
                name=name,
                version=VERSION,
                source=HfSource(REPO, REVISION, FILES, SourceFormat.GENERATED, select=select, read=package_rows),
                convert=convert_document,
                intended_use=intended_use,
                grader=NIBBLING_JUDGED_GRADER,
                resource_budget_bytes=RESOURCE_BUDGET_BYTES,
            ),
            pipeline=process_rows,
        )
        for name, variant, intended_use, select in (
            ("nibbling-structured-authoring", None, IntendedUse.TRAIN, is_training),
            ("nibbling-structured-authoring-heldout", "heldout", IntendedUse.EVAL, is_held_out),
        )
    ]
