# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nibbling multichallenge-2603: reply to the last turn of a conversation, graded by two judge questions.

One question is the task's own criterion and one asks whether the reply is direct; each is worth half the
reward. The package keeps the earlier turns in ``trajectory.json``, which become the task's conversation.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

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
from experiments.post_training.task_curation.datasets.nibbling.judged_script import JUDGE_KEY_VARIABLE, judged_script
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
FILES = ("multichallenge-2603/*/*.tar.gz",)
GRADE_SCRIPT = "grade.py"
JUDGE_MODEL = "openai/gpt-6-luna"
"""OpenRouter's name for the package's ``gpt-6-luna``."""
RELAY_EDITS = {
    'JUDGE_MODEL = "gpt-6-luna"': f'JUDGE_MODEL = "{JUDGE_MODEL}"',
    '"https://api.openai.com/v1/responses"': f'"{JUDGE_RELAY_URL}/responses"',
    "os.environ['OPENAI_API_KEY']": f"os.environ['{JUDGE_KEY_VARIABLE}']",
}
"""The grader's three endpoint literals and their relay values."""
DIRECT_CRITERION = "Does the model response answer the user's last message directly, without padding?"
JUDGE_REQUEST_TIMEOUT = 300.0
VERIFIER_TIMEOUT = 2400.0
"""The package's own timeouts."""
ROLES = {"user": "user", "agent": "assistant"}


def relayed_script(script: str) -> TaskResource:
    for original, relayed in RELAY_EDITS.items():
        if script.count(original) != 1:
            raise ValueError(f"The package's grader does not hold {original} exactly once")
        script = script.replace(original, relayed)
    return inline_resource(GRADE_SCRIPT, script.encode())


def convert_conversation(row: RawRow, context: ConversionContext) -> TaskSpec:
    with TemporaryDirectory(prefix="nibbling-multichallenge-") as root:
        package = unpack(row.data, Path(root))
        instruction = (package / "instruction.md").read_text(encoding="utf-8")
        steps = json.loads((package / "trajectory.json").read_text(encoding="utf-8"))["steps"]
        item = json.loads((package / "tests" / "item.json").read_text(encoding="utf-8"))
        target_question = item["target_question"]
        script = relayed_script((package / "tests" / GRADE_SCRIPT).read_text(encoding="utf-8"))
        tests = [file for file in directory_resources(package / "tests") if file.path != GRADE_SCRIPT]
    history = [TextMessage(role=ROLES[step["source"]], content=step["message"]) for step in steps]
    grader = judged_script(
        ("python3", f"/tests/{GRADE_SCRIPT}"),
        required_grader_environment(context),
        model=JUDGE_MODEL,
        criteria=(target_question, DIRECT_CRITERION),
        request_timeout=JUDGE_REQUEST_TIMEOUT,
        timeout=VERIFIER_TIMEOUT,
    )
    task = conversation_task(
        row,
        events=(*history, TextMessage(role="user", content=instruction)),
        package=GraderPackage(grader, (*tests, script)),
        answer_format=StatedFormat(),
    )
    metadata = row.data["metadata"]
    return task.model_copy(
        update={
            "tags": ("instruction-following", "nibbling", "multi-turn"),
            "labels": {"native_id": metadata["question_id"], "axis": metadata["axis"]},
        }
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.BASE_LABS,
                upstream_dataset=UPSTREAM_DATASET,
                upstream_name="Nibbling multichallenge-2603",
                subset="multichallenge-2603",
                build_path=BUILD_PATH,
                family="instruction-following",
                task_format=TaskFormat.HARBOR,
                tags=("llm-judge", "multi-turn", "license:cc-by-4.0"),
                notes=(
                    "Scale AI's MultiChallenge conversations with a gpt-6-luna judge. All 254 are also in the "
                    "MultiChallenge benchmark, so a model trained on them must not report that benchmark. The "
                    "dataset card counts 113 training and 141 held-out tasks but does not name them."
                ),
            ),
            config=CurationRecipe(
                name="nibbling-multichallenge",
                version=VERSION,
                source=HfSource(REPO, REVISION, FILES, SourceFormat.GENERATED, read=package_rows),
                convert=convert_conversation,
                intended_use=IntendedUse.TRAIN,
                grader=NIBBLING_JUDGED_GRADER,
            ),
            pipeline=process_rows,
        )
    ]
