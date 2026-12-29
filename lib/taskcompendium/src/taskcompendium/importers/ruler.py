# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""RULER synthetic tasks from a pinned rendered set, decoded into chat tasks.

The upstream project (NVIDIA/RULER, Apache-2.0) publishes generators, not data, and the rendered
rows it produces are chat-templated with llama-3 headers. The upstream project does not publish
data, only generators; the pinned release renders its 13 tasks at nine target lengths. Those rows
carry a llama-3 chat wrapper, which the conversion strips through ``ruler_prompt`` so the prompt
bytes are RULER's own input: the haystack, the question and the task's answer prefix, with the
boilerplate system block removed.

``RULER_METRICS`` is the upstream ``scripts/eval/synthetic/constants.py`` mapping (Apache-2.0):
NIAH, variable tracking and both word-extraction tasks score ``string_match_all`` — the fraction of
the task's reference strings the reply contains — while both QA tasks score ``string_match_part``,
1 when any reference appears.
"""

import re
from collections.abc import Iterator

import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath

from taskcompendium.convert.tasks import conversation_task
from taskcompendium.evaluation.corpus import chat_item
from taskcompendium.evaluation.spec import EvaluationItem
from taskcompendium.importers.evalchemy.grader import source_package
from taskcompendium.importers.evalchemy.scorers.long_context import STRING_MATCH_ALL, STRING_MATCH_PART
from taskcompendium.models import TaskSpec, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext, required_grader_environment
from taskcompendium.pipeline.models import RawRow

RULER_TASK_LABEL = "ruler.task"
RULER_LENGTH_LABEL = "ruler.length"
RULER_METRICS = {
    "niah_single_1": STRING_MATCH_ALL,
    "niah_single_2": STRING_MATCH_ALL,
    "niah_single_3": STRING_MATCH_ALL,
    "niah_multikey_1": STRING_MATCH_ALL,
    "niah_multikey_2": STRING_MATCH_ALL,
    "niah_multikey_3": STRING_MATCH_ALL,
    "niah_multivalue": STRING_MATCH_ALL,
    "niah_multiquery": STRING_MATCH_ALL,
    "vt": STRING_MATCH_ALL,
    "cwe": STRING_MATCH_ALL,
    "fwe": STRING_MATCH_ALL,
    "qa_1": STRING_MATCH_PART,
    "qa_2": STRING_MATCH_PART,
}
# Llama-3 chat-template wrapper the rendered set applies, which RULER's own prompts do not have.
_TEMPLATE_USER = re.compile(
    r"\A<\|start_header_id\|>system<\|end_header_id\|>.*?<\|eot_id\|>"
    r"<\|start_header_id\|>user<\|end_header_id\|>\n\n",
    re.DOTALL,
)
_TEMPLATE_ASSISTANT = re.compile(r"<\|eot_id\|><\|start_header_id\|>assistant<\|end_header_id\|>\n*\Z")
_TEMPLATE_TURN = re.compile(r"<\|start_header_id\|>\w+<\|end_header_id\|>|<\|eot_id\|>")
_BLANK_RUN = re.compile(r"\n{3,}")
LENGTH_SUFFIX_TOKENS = {
    "4k": 4096,
    "8k": 8192,
    "16k": 16384,
    "32k": 32768,
    "64k": 65536,
    "128k": 131072,
    "256k": 262144,
    "512k": 524288,
    "1M": 1048576,
}


def ruler_prompt(rendered: str) -> str:
    """Recover RULER's own prompt text from the rendered set's llama-3 wrapper.

    Some rendered rows carry more than one turn: ``cwe`` and ``fwe`` hold a worked round before the
    real task. RULER itself hands the model one block of plain text, so later turn markers become
    paragraph breaks and the whole block stays in the prompt; nothing is dropped but the boilerplate
    system message.
    """
    match = _TEMPLATE_USER.match(rendered)
    if match is None:
        raise ValueError("RULER row does not carry the expected llama-3 user-turn wrapper")
    prompt = _TEMPLATE_ASSISTANT.sub("", rendered[match.end() :])
    prompt = _BLANK_RUN.sub("\n\n", _TEMPLATE_TURN.sub("\n\n", prompt)).strip()
    if not prompt:
        raise ValueError("RULER prompt is empty after the chat wrapper is removed")
    return prompt


def config_of(path: StoragePath) -> tuple[str, int]:
    """Split a rendered config directory, such as ``niah_single_1_32k``, into task and length."""
    name = path.parent.name
    task, _, suffix = name.rpartition("_")
    if task not in RULER_METRICS or suffix not in LENGTH_SUFFIX_TOKENS:
        raise ValueError(f"Unexpected RULER config directory: {name}")
    return task, LENGTH_SUFFIX_TOKENS[suffix]


def read_ruler(path: StoragePath, _context: ConversionContext) -> Iterator[dict]:
    """One row per rendered task instance, tagged with its task and target length."""
    task, length = config_of(path)
    with path.open("rb") as stream:
        parquet = pq.ParquetFile(stream)
        # A 256k-token haystack is far past a curation worker's per-row budget in a batch of many.
        for batch in parquet.iter_batches(batch_size=1, columns=("index", "input", "answers", "length")):
            for row in batch.to_pylist():
                answers = tuple(answer for answer in row["answers"] or () if isinstance(answer, str) and answer)
                if not answers:
                    raise ValueError(f"RULER row {row['index']} in {task} has no reference answer")
                yield {
                    "source_index": int(row["index"]),
                    "task": task,
                    "length": length,
                    "input": row["input"],
                    "answers": answers,
                    "measured_tokens": int(row["length"]),
                }


def convert_ruler(row: RawRow, context: ConversionContext) -> TaskSpec:
    data = row.data
    task = conversation_task(
        row,
        events=(TextMessage(role="user", content=ruler_prompt(data["input"])),),
        package=source_package(
            "ruler",
            {"metric": RULER_METRICS[data["task"]], "expected": list(data["answers"])},
            environment=required_grader_environment(context),
        ),
        evidence={key: value for key, value in data.items() if key != "input"},
    )
    return task.model_copy(
        update={
            "tags": ("eval", "benchmark:RULER", "long-context", "synthetic"),
            "labels": {
                RULER_TASK_LABEL: data["task"],
                RULER_LENGTH_LABEL: str(data["length"]),
                "ruler.source_index": str(data["source_index"]),
            },
        }
    )


def ruler_item(task: TaskSpec) -> EvaluationItem:
    """Per-task and overall scores: RULER's headline is the mean over its tasks."""
    labels = task.labels
    return chat_item(task, response_selection="final_only").model_copy(
        update={"groups": {"task": labels[RULER_TASK_LABEL], "length": labels[RULER_LENGTH_LABEL]}}
    )
