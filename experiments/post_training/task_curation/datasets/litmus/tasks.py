# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nvidia Nemotron-RL-litmus-bench-v0.2 train split and its NeMo verification contract."""

import json
from dataclasses import replace

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import unsupported
from taskcompendium.convert.nemotron_ultra import CONTRACT_FILENAME, contract_task, text_request
from taskcompendium.models import PlainText, TaskSpec
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, NormalizedTask, RawRow, Reply
from taskcompendium.runtime.resources import resource_bytes
from verifyit.modes import litmus_score
from verifyit.modes.litmus_score import DEFAULT_ANSWER_FORMAT, STRING
from verifyit.spec import LitmusSpec

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

UPSTREAM_REPO = "nvidia/Nemotron-RL-litmus-bench-v0.2"
UPSTREAM_REVISION = "c180425444ebcc6db8dafdb897e51a94927df62a"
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

ANSWER_FORMAT = PlainText(instruction="End your reply with the answer in the exact format the question asks for.")
"""Each row's prompt names the wrapper its extractor reads, so the submission instruction defers to it."""

COMPUTED_FAMILIES = frozenset({"tier1_rdkit", "tier2_rdkit"})
"""Question families whose answers RDKit computes from the molecule.

The ADMET families ask for wet-lab measurements within 0.1 to 0.3 log units. On them GLM-5.3 passes
3 of 17 rollouts, below the 35% that answering each property's typical value scores (#13235).
"""

TWO_DECIMAL_TOLERANCE = 0.005
"""The smallest absolute window a correct answer rounded to two decimals always falls within."""


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    """Convert computed-descriptor rows whose reward requires the property's value.

    Yes/no rows reward a guess half the time. Float rows without a ``match`` rule fall back to a 1e-6
    tolerance, and ``FractionCSP3`` rows use an absolute window of 0.001, while their prompts state no
    precision, so a correct answer rounded to two decimals can score 0. These rows are rejected.
    """
    if row.data["question_family"] not in COMPUTED_FAMILIES:
        return unsupported("unsupported_question_family", "Only RDKit-computed descriptor families are graded")
    if row.data["answer_type"] == "bool":
        return unsupported("unsupported_bool_answer", "Yes/no rows reward a guess half the time")
    if row.data["answer_type"] == "float" and not row.data.get("match"):
        return unsupported("unsupported_float_tolerance", "Float rows without a match rule are graded to 1e-6")
    match = row.data.get("match") or {}
    if match.get("rule") == "abs_window" and match.get("abs_tol", 0.0) < TWO_DECIMAL_TOLERANCE:
        return unsupported("unsupported_float_tolerance", "The absolute window is tighter than two decimals")
    result = contract_task(
        row, text_request(row.data, ("litmus_agent_agent",)), LitmusSpec(), required_grader_environment(context)
    )
    if isinstance(result, ImportRejection):
        return result
    return replace(result, task=result.task.model_copy(update={"answer_format": ANSWER_FORMAT}))


def _captures_expected(text: str, wrapper: str, value: str, output_regex: str) -> bool:
    """Whether the scorer's own extractor reads the expected answer back out of one rendered wrapper."""
    try:
        predicted = litmus_score.extract_predicted_value(text, STRING, output_regex=output_regex, answer_format=wrapper)
    except ValueError:
        return False
    if predicted is None:
        return False
    try:
        return float(predicted) == float(value)
    except ValueError:
        return predicted == value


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
        for wrapper in ANSWER_WRAPPERS:
            text = ANSWER_WRAPPERS[wrapper].format(value=value)
            if _captures_expected(text, wrapper, value, output_regex):
                return text
        raise ValueError(f"No published wrapper satisfies output_regex={output_regex!r} for answer {value!r}")
    answer_format = contract.get("answer_format", DEFAULT_ANSWER_FORMAT)
    template = ANSWER_WRAPPERS.get(answer_format)
    if template is None:
        raise ValueError(f"Unsupported answer_format: {answer_format!r}")
    return template.format(value=value)


def golden(task: TaskSpec) -> Reply:
    """Render the private source answer in the one wrapper its extraction contract reads."""
    resource = next(item for item in task.resources.verifier if item.path == CONTRACT_FILENAME)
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
                version="2",
                intended_use=IntendedUse.TRAIN,
                controls=Controls(golden=golden),
                grader=GRADER_PACKAGES,
            ),
        )
    ]
