# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Artificial Analysis Long Context Reasoning (AA-LCR): questions over published report documents.

Each CSV row asks one question about a document set. The documents are staged separately from
the pinned ``extracted_text`` archive, and a row names its set's files by basename. Archive member
names are stored with a cp437-mangled UTF-8 encoding, so they are transcoded before matching.

The publisher does not release the harness prompt, only the questions, answers and documents, so
``render_aa_lcr_prompt`` states the presentation used here explicitly: every document in the set
in the row's order, then the question. Answers are free text and graded by the publisher's
equality-checker judge prompt (README, version 1.1).
"""

import csv
import io
import unicodedata
import zipfile
from collections.abc import Iterator

from rigging.filesystem.storage_path import StoragePath

from taskcompendium.convert.answers import answer_task, source_evidence
from taskcompendium.evaluation.corpus import chat_item
from taskcompendium.evaluation.spec import EvaluationItem
from taskcompendium.importers.evalchemy.judge_prompts import aa_lcr_spec
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow

DOCUMENTS_INPUT = "documents"
ARCHIVE_FILENAME = "AA-LCR_extracted-text.zip"
AA_LCR_INSTRUCTION = (
    "Answer the question using only the documents above. Show your reasoning, then end with a final "
    "line that begins 'Final answer:' followed by the answer."
)
# The pinned questions' largest document set is 114,563 tokens; the protocol window is 131,072.
MAX_EXPECTED_INPUT_TOKENS = 131_072


def _name_key(name: str) -> str:
    """Compare published names the way readers do: NFC, so ``ş`` matches ``s`` plus a cedilla."""
    return unicodedata.normalize("NFC", name)


def _transcoded_member(info: zipfile.ZipInfo) -> str:
    """Recover a UTF-8 member name that the archive stored as cp437 bytes."""
    try:
        return info.filename.encode("cp437").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        # The name was not mangled UTF-8: a name that cp437 cannot encode, or whose bytes are not
        # UTF-8, is already the spelling zipfile decoded from the archive's cp437 bytes.
        return info.filename


def documents_by_set(archive_path: StoragePath) -> dict[str, dict[str, str]]:
    """Document texts by set id and basename, as the archive stores them under ``lcr/<type>/<set>/``."""
    with archive_path.open("rb") as stream:
        payload = stream.read()
    by_set: dict[str, dict[str, str]] = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for info in archive.infolist():
            name = _transcoded_member(info)
            parts = name.split("/")
            if len(parts) != 4 or not name.lower().endswith(".txt") or parts[0] != "lcr":
                continue
            by_set.setdefault(_name_key(parts[2]), {})[_name_key(parts[3])] = archive.read(info).decode(
                "utf-8", errors="replace"
            )
    if not by_set:
        raise ValueError(f"AA-LCR archive holds no lcr/<type>/<set>/<file>.txt documents: {archive_path}")
    return by_set


def read_aa_lcr(path: StoragePath, context: ConversionContext) -> Iterator[dict]:
    """Pair each question with its document set from the staged archive."""
    documents = documents_by_set(context.inputs[DOCUMENTS_INPUT] / ARCHIVE_FILENAME)
    with path.open("r", newline="", encoding="utf-8") as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            set_id = row["document_set_id"].strip()
            filenames = [name.strip() for name in row["data_source_filenames"].split(";") if name.strip()]
            available = documents.get(_name_key(set_id))
            if available is None:
                raise ValueError(f"AA-LCR row {index} names an unknown document set: {set_id}")
            missing = [name for name in filenames if _name_key(name) not in available]
            if missing:
                raise ValueError(f"AA-LCR row {index} names documents absent from {set_id}: {missing}")
            input_tokens = int(row["input_tokens"])
            if input_tokens > MAX_EXPECTED_INPUT_TOKENS:
                raise ValueError(f"AA-LCR row {index} exceeds the reserved context window: {input_tokens}")
            yield {
                "source_index": index,
                "question_id": int(row["question_id"]),
                "document_set_id": set_id,
                "category": row["document_category"].strip(),
                "question": row["question"].strip(),
                "answer": row["answer"].strip(),
                "input_tokens": input_tokens,
                "document_names": filenames,
                # Texts stay out of row metadata: they become the prompt, not task resources.
                "documents": [(name, available[_name_key(name)]) for name in filenames],
            }


def render_aa_lcr_prompt(documents: list[tuple[str, str]], question: str) -> str:
    """Every document in the set, in the row's order, then the question."""
    blocks = [f'<document name="{name}">\n{text.strip()}\n</document>' for name, text in documents]
    return "\n\n".join([*blocks, f"<question>\n{question}\n</question>", AA_LCR_INSTRUCTION])


def convert_aa_lcr(row: RawRow, _context: ConversionContext) -> TaskSpec:
    data = row.data
    documents = list(data["documents"])
    if not documents:
        raise ValueError("AA-LCR row has no documents")
    task = answer_task(
        row,
        prompt=render_aa_lcr_prompt(documents, data["question"]),
        spec=aa_lcr_spec(data["question"], data["answer"]),
        evidence={
            "question_id": data["question_id"],
            "document_set_id": data["document_set_id"],
            "category": data["category"],
            "document_names": data["document_names"],
            "input_tokens": data["input_tokens"],
            "answer": data["answer"],
        },
    )
    return task.model_copy(update={"tags": ("eval", "benchmark:AA-LCR", "long-context", "llm-judge")})


def aa_lcr_item(task: TaskSpec) -> EvaluationItem:
    """Group by document type, which is the publisher's own reporting split."""
    return chat_item(task, response_selection="final_only").model_copy(
        update={"groups": {"category": source_evidence(task)["category"]}}
    )
