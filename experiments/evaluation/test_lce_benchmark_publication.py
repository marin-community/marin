# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publication renders the RULER and AA-LCR prompts and binds their private grading inputs."""

import csv
import io
import json
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fray.local_backend import LocalClient
from shellbox.machine import CommandSemantics
from taskcompendium.evaluation.corpus import evaluation_cases
from taskcompendium.models import EnvironmentRequirements
from taskcompendium.pipeline.evaluation import publish_evaluation_corpus
from taskcompendium.runtime.resources import resource_bytes
from zephyr.context import ZephyrContext
from zephyr.stage_io import ZephyrWorkerError

from experiments.evaluation.catalog import evaluation_benchmarks
from experiments.post_training.task_curation.pipeline import source_recipe

LLAMA_USER = (
    "<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n\n"
    "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
)
LLAMA_ASSISTANT = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
RULER_PROMPT = "The sky is blue. What is the special magic number? It is"
AA_LCR_QUESTION = "Which article sets the fine cap?"
AA_LCR_DOCUMENT = "Article 99 caps fines at ten percent of turnover."


def publish(source, tmp_path: Path, *, source_root: Path, inputs: dict[str, str]):
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS, docker_image="fixture@sha256:" + "0" * 64
    )
    dataset = source.config
    recipe = source_recipe(dataset.recipe, inputs, environment)
    output = tmp_path / "output"
    client = LocalClient()
    try:
        with ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "chunks")) as context:
            publish_evaluation_corpus(
                recipe, dataset.protocol, dataset.item_builder, context, str(source_root), str(output)
            )
    finally:
        client.shutdown()
    return sorted(evaluation_cases(str(output)), key=lambda case: case.item.source_ordinal)


def test_ruler_publication_renders_ruler_prompt_bytes_and_binds_references(tmp_path):
    [source] = evaluation_benchmarks()["ruler"].resolve(protocol="202k")
    files = source.config.recipe.files
    source_root = tmp_path / "source"
    primary = source_root / files[0]
    primary.parent.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "index": 0,
                    "input": LLAMA_USER + RULER_PROMPT + LLAMA_ASSISTANT,
                    "answers": ["8090293"],
                    "length": 32768,
                }
            ]
        ),
        primary,
    )

    [case] = publish(source, tmp_path, source_root=source_root, inputs={})

    task = case.task
    [event] = task.context.events
    assert event.role == "user"
    # The published prompt is RULER's own text, without the render's llama-3 wrapper.
    assert event.content == RULER_PROMPT
    assert case.item.groups == {"task": "niah_single_1", "length": "32768"}
    assert task.labels["ruler.length"] == "32768"
    [config] = [
        json.loads(resource_bytes(resource))
        for resource in task.resources.verifier
        if resource.path == "config.json"
    ]
    assert config == {"expected": ["8090293"], "metric": "string_match_all"}


def aa_lcr_staging(tmp_path: Path, source) -> tuple[Path, dict[str, str]]:
    source_root = tmp_path / "source"
    primary = source_root / source.config.recipe.files[0]
    primary.parent.mkdir(parents=True)
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=[
            "Unnamed: 0",
            "document_category",
            "document_set_id",
            "question_id",
            "question",
            "answer",
            "data_source_filenames",
            "data_source_urls",
            "input_tokens",
        ],
    )
    writer.writeheader()
    writer.writerow(
        {
            "Unnamed: 0": "0",
            "document_category": "Legal",
            "document_set_id": "legal_eu_ai",
            "question_id": "1",
            "question": AA_LCR_QUESTION,
            "answer": "Article 99",
            "data_source_filenames": "The-AI-Act.txt",
            "data_source_urls": "https://example.invalid/a",
            "input_tokens": "94494",
        }
    )
    primary.write_bytes(buffer.getvalue().encode("utf-8"))
    documents_root = tmp_path / "documents"
    documents_root.mkdir()
    archive_name = source.config.recipe.inputs["documents"].files[0]
    with zipfile.ZipFile(documents_root / archive_name, "w") as archive:
        archive.writestr("lcr/Legal/legal_eu_ai/The-AI-Act.txt", AA_LCR_DOCUMENT)
    return source_root, {"documents": str(documents_root)}


def test_aa_lcr_publication_embeds_every_document_and_binds_the_judge_question(tmp_path):
    [source] = evaluation_benchmarks()["aa-lcr"].resolve()
    source_root, inputs = aa_lcr_staging(tmp_path, source)

    [case] = publish(source, tmp_path, source_root=source_root, inputs=inputs)

    [event] = case.task.context.events
    assert event.content == (
        f'<document name="The-AI-Act.txt">\n{AA_LCR_DOCUMENT}\n</document>\n\n'
        f"<question>\n{AA_LCR_QUESTION}\n</question>\n\n"
        "Answer the question using only the documents above. Show your reasoning, then end with a final "
        "line that begins 'Final answer:' followed by the answer."
    )
    assert case.item.groups == {"category": "Legal"}
    grader = case.task.grader
    assert grader.mode == "judge"
    assert grader.parameters["question"] == AA_LCR_QUESTION
    assert grader.parameters["references"] == ["Article 99"]
    assert grader.parameters["label_field"] == "verdict"


def test_aa_lcr_publication_rejects_a_row_without_its_documents(tmp_path):
    [source] = evaluation_benchmarks()["aa-lcr"].resolve()
    source_root, inputs = aa_lcr_staging(tmp_path, source)
    primary = source_root / source.config.recipe.files[0]
    text = primary.read_text(encoding="utf-8")
    primary.write_text(text.replace("The-AI-Act.txt", "missing.txt"), encoding="utf-8")

    # The reader runs in a Zephyr worker, so the shard retries and re-raises as a worker error.
    with pytest.raises(ZephyrWorkerError, match="absent from legal_eu_ai"):
        publish(source, tmp_path, source_root=source_root, inputs=inputs)
