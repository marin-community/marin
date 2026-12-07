# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nvidia Nemotron-RL-litmus-bench-v0.2 train split and its NeMo verification contract."""

import json

from finestore.rl.curation import DatasetRelease, IndependentQC, Verdict
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.nemotron_ultra import CONTRACT_FILENAME, contract_task, text_request
from taskcompendium.models import TaskSpec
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


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    return contract_task(
        row, text_request(row.data, ("litmus_agent_agent",)), LitmusSpec(), required_grader_environment(context)
    )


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
                current_release=DatasetRelease(
                    repo="marin-us-east-02a/marin/rl-data/atlas/qc_drop/nvidia-nemotron-rl-litmus-bench-v0.2-train",
                    revision="sha256:f6f7c3dd5a9e620c1cd1927c4ec7e40e12ef4017d26abc28a809f6858ca8c5dd",
                    url=(
                        "s3://marin-us-east-02a/marin/rl-data/atlas/qc_drop/"
                        "nvidia-nemotron-rl-litmus-bench-v0.2-train/"
                        "7ec9f19a-9a5d-43da-a870-6d84de308141/tasks.parquet"
                    ),
                ),
                independent_qc=IndependentQC(
                    verdict=Verdict.GOOD,
                    method=(
                        "Atlas v2 qc-drop across 2 passes (31/47,118 defective tasks removed) followed by "
                        "100-task Sample QC (zai-org/GLM-5.3-Flash, atlas-v2-qc-v1): 89 good, "
                        "7 some_issues, 2 bad, 2 unknown (issue_rate=0.090)."
                    ),
                    reviewed=100,
                    evidence_url=(
                        "s3://marin-us-east-02a/marin/rl-data/atlas/qc/"
                        "nvidia-nemotron-rl-litmus-bench-v0.2-train/sample/"
                        "e234d0e9-c402-4973-840a-599c26523c0c.parquet"
                    ),
                ),
                notes=(
                    "Converted from nvidia/Nemotron-RL-litmus-bench-v0.2 train.jsonl with pinned NeMo scorer. "
                    "Repaired via Atlas v2 qc-drop across 2 passes: 31 defective tasks dropped from the "
                    "47,118-task pool, leaving 47,087 tasks. Post-drop 100-task Sample QC improved from "
                    "0.200 (Some issues) -> 0.110 -> 0.090 (Good)."
                ),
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
