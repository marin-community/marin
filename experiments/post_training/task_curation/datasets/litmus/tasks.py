# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nvidia Nemotron-RL-litmus-bench-v0.2 train split and its NeMo verification contract."""

import json
import re
from pathlib import Path

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.nemotron_ultra import blend_task, text_request
from taskcompendium.convert.script_grader import grade_script, script_package, shipped_files
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, NormalizedTask, RawRow, Reply
from taskcompendium.runtime.resources import resource_bytes
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

HERE = Path(__file__).parent
UPSTREAM_REPO = "nvidia/Nemotron-RL-litmus-bench-v0.2"
UPSTREAM_REVISION = "c180425444ebcc6db8dafdb897e51a94927df62a"
SCORER = grade_script(HERE / "grade.py", *shipped_files(HERE / "scorers", "litmus_score.py", "LICENSE"))
ANSWER_WRAPPERS = {
    "fmt_00": "(({value}))",
    "fmt_01": "(Answer: {value})",
    "fmt_02": "Final answer: ({value})",
    "fmt_03": "Answer is [{value}]",
    "fmt_04": "[Answer: {value}]",
    "fmt_05": "[[{value}]]",
    "fmt_06": "Correct Answer: [{value}]",
    "fmt_07": "\\boxed{{{value}}}",
    "fmt_08": "\\boxed{{{value}}}",
    "fmt_09": "{{{{{value}}}}}",
    "fmt_10": "Answer Value: {{{value}}}",
    "fmt_11": "<<{value}>>",
    "fmt_12": "<<{value}>>",
    "fmt_13": "<{value}>",
    "fmt_14": "<Answer: {value}>",
    "fmt_15": "<final_answer>{value}</final_answer>",
    "fmt_16": "Final Answer: ||{value}||",
    "fmt_17": "The answer is: |{value}|",
    "fmt_18": "**Answer: {value}**",
    "fmt_19": "**Final answer is: {value}**",
    "fmt_20": "Answer: *{value}*",
    "fmt_21": "## Answer: {value} ##",
    "fmt_22": "ANSWER IS {value}",
    "fmt_23": "Response: {value}",
    "fmt_24": "Final Answer -> {value}",
    "fmt_25": "Final value is: {value}",
    "fmt_26": "Correct Answer >> {value}",
    "fmt_27": "Answer Value: {value}",
    "fmt_28": "Final Answer = {value}",
    "fmt_29": "Correct answer is {value}",
    "fmt_30": "Final Answer: {value}",
}
"""The scorer's published output wrappers, keyed by its own ``fmt_XX`` names in its order."""
DEFAULT_ANSWER_FORMAT = "fmt_00"
"""The scorer's extractor falls back to double parentheses when a row declares no contract."""


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    request = text_request(row.data, ("litmus_agent_agent",))
    if isinstance(request, ImportRejection):
        return request
    package = script_package(
        SCORER,
        request.contract,
        environment=required_grader_environment(context),
        timeout=60.0,
        answer_path=DEFAULT_OUTPUT,
    )
    return blend_task(row, request, package)


def _last_capture(text: str, pattern: re.Pattern[str]) -> str | None:
    """The extractor's capture rule: the last match, first non-empty group, stripped."""
    matches = pattern.findall(text)
    if not matches:
        return None
    match = matches[-1]
    if isinstance(match, tuple):
        match = next((group for group in match if group), "")
    return match.strip()


def _captures_expected(capture: str | None, expected: str) -> bool:
    if capture is None:
        return False
    if capture == expected:
        return True
    try:
        return float(capture) == float(expected)
    except ValueError:
        return False


def _golden_answer_text(contract: dict) -> str:
    """The wrapper the row's own extractor reads back as the expected answer.

    The golden submission must exercise the same extraction path as a model reply. Emitting every
    published wrapper lets a loose pattern such as ``<(.+?)>`` capture a later wrapper's tag instead
    of the value, so render exactly one wrapper: the row's declared ``answer_format``, or for rows
    carrying an ``output_regex``, the first wrapper that pattern extracts as the expected answer.
    """
    value = str(contract["expected_answer"])
    output_regex = contract.get("output_regex")
    if output_regex is not None:
        pattern = re.compile(output_regex, re.S)
        if pattern.groups != 1:
            raise ValueError(f"output_regex must have exactly one capture group: {output_regex!r}")
        for template in ANSWER_WRAPPERS.values():
            text = template.format(value=value)
            if _captures_expected(_last_capture(text, pattern), value):
                return text
        raise ValueError(f"No published wrapper satisfies output_regex={output_regex!r} for answer {value!r}")
    answer_format = contract.get("answer_format", DEFAULT_ANSWER_FORMAT)
    template = ANSWER_WRAPPERS.get(answer_format)
    if template is None:
        raise ValueError(f"Unsupported answer_format: {answer_format!r}")
    return template.format(value=value)


def golden(task: TaskSpec) -> Reply:
    """Render the private source answer in the one wrapper its extraction contract reads."""
    resource = next(item for item in task.resources.verifier if item.path == "config.json")
    return answer_reply(task, _golden_answer_text(json.loads(resource_bytes(resource))))


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.NVIDIA,
                upstream_dataset="Nemotron-RL-litmus-bench-v0.2",
                upstream_name="Nemotron-RL-litmus-bench-v0.2",
                subset="train",
                build_path="Litmus-Bench training intake",
                family="qa-short-answer",
                tags=("rlvr", "single-turn"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                notes="Converted from nvidia/Nemotron-RL-litmus-bench-v0.2 train.jsonl with pinned NeMo scorer.",
            ),
            config=CurationRecipe(
                name="nemotron-rl-litmus-bench-v0-2-train",
                source=HfSource(UPSTREAM_REPO, UPSTREAM_REVISION, ("train.jsonl",), SourceFormat.JSONL),
                convert=convert,
                version="1",
                intended_use=IntendedUse.TRAIN,
                controls=Controls(golden=golden),
                grader=GRADER_PACKAGES,
            ),
        )
    ]
