# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""trl-lib/DeepMath-103K math-answer rows, graded in process by verifyit's math comparator.

The trl-lib release is TRL's conversational prompt-only repackage of zwhe99/DeepMath-103K
(103,022 rows split 97,870 train / 5,152 test). Its own card carries no license field, so the
stage-0 license receipt follows the upstream dataset: zwhe99/DeepMath-103K at its pinned revision
declares ``license: mit`` and the repackager declares no extra terms
(repackager-license-follows-upstream ruling, 2026-11-16).

Each row's ``prompt`` is the source user message and its ``solution`` is the final answer (mean
length 6.8 characters; the whole release carries 103,022 short answers such as ``Yes``, ``$1$``
or ``$\\frac{1}{5}$``). The math comparator grades the reply against that reference; rows with a
missing prompt or reference are recorded as source defects.
"""

from collections.abc import Mapping
from typing import Any

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import (
    LICENSE_RESOLVER_VERSION,
    LicenseEvidence,
    LicenseReceipt,
    LicenseSourcePin,
)
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import math_answer_task, source_defect
from taskcompendium.models import ConversationInput, TaskSpec, TextMessage
from taskcompendium.pipeline.controls import reference_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

DATASET = "DeepMath-103K"
REPO = "trl-lib/DeepMath-103K"
REVISION = "066c50a88d4e14cefc056e31111db2dba17f6c68"
UPSTREAM_REPO = "zwhe99/DeepMath-103K"
UPSTREAM_REVISION = "5cf055d1fe3d7a2eb19719ac020211469736ae44"
SOURCE_ID = source_identifier(SourceOrigin.TRL, DATASET, None, None)
VERSION = "2027.01.01.1"
README_SHA256 = "3fa495ea5eb8c9635fffb839983d0c553ddecb9873e855b63412ee58700da1f4"
README_URL = f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md"
UPSTREAM_README_SHA256 = "b8c8a7104662d72dd96afc99b3e9ea2f862f8ada3f2aa6365f64f08737e982ca"
UPSTREAM_README_URL = f"https://huggingface.co/datasets/{UPSTREAM_REPO}/blob/{UPSTREAM_REVISION}/README.md"
TRAIN_FILE = "data/train-00000-of-00001.parquet"
TEST_FILE = "data/test-00000-of-00001.parquet"
FILES = (TEST_FILE, TRAIN_FILE)
RESOLVED_AT = "2027-01-01T15:30:00+00:00"
ALLOWED_ROLES = frozenset({"system", "user", "assistant"})

CONTROLS = Controls(golden=reference_reply)

NOTES = (
    "TRAIN math-answer rows from the trl-lib conversational prompt-only repackage of "
    "zwhe99/DeepMath-103K: 97,870 train and 5,152 test rows, the full 103,022 upstream problems. "
    "The repackager card declares no license; the upstream dataset card at 5cf055d1 declares "
    "license: mit, which the lineage receipt records. Each row's prompt messages are the solver "
    "context and its short solution is the reference answer, graded in process by verifyit's math "
    "comparator. The TRL train/test split is a repackaging artifact of the upstream single train "
    "population, so both files are read as one population."
)

RUBRIC = """
Preserve the prompt messages and the short reference answer. The solution column is the final
answer rather than a worked derivation, so some references are Yes/No or expressions.

Check that the reference answer actually answers the stated question. Difficulty alone is not a
quality defect.
"""


def license_receipt() -> LicenseReceipt:
    """The upstream MIT card carried through the trl-lib repackager's license-free mirror card."""
    upstream = LicenseSourcePin(
        dataset_id=UPSTREAM_REPO,
        revision=UPSTREAM_REVISION,
        url=huggingface_dataset_url(UPSTREAM_REPO, UPSTREAM_REVISION),
        declaration=LicenseEvidence(
            url=UPSTREAM_README_URL,
            kind="readme_license",
            sha256=UPSTREAM_README_SHA256,
            license_ids=["mit"],
            quoted_lines=["license: mit"],
        ),
    )
    wrapper = LicenseSourcePin(
        dataset_id=REPO,
        revision=REVISION,
        url=huggingface_dataset_url(REPO, REVISION),
        declaration=LicenseEvidence(
            url=README_URL,
            kind="readme_license",
            sha256=README_SHA256,
            license_ids=["missing"],
            quoted_lines=["tags:", "- trl"],
        ),
    )
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[upstream.declaration, wrapper.declaration],
        bundled_third_party=False,
        model_generated_outputs=False,
        resolved_source=upstream,
        wrapper_chain=[wrapper],
    )


def _events(messages: Any) -> tuple[TextMessage, ...] | None:
    if not isinstance(messages, list) or not messages:
        return None
    events: list[TextMessage] = []
    for message in messages:
        if not isinstance(message, Mapping):
            return None
        role, content = message.get("role"), message.get("content")
        if role not in ALLOWED_ROLES or not isinstance(content, str):
            return None
        events.append(TextMessage(role=role, content=content))
    if not any(event.role == "user" and event.content.strip() for event in events):
        return None
    return tuple(events)


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Grade the row's solution against the reply to every source prompt message."""
    events = _events(row.data.get("prompt"))
    if events is None:
        return source_defect("missing_prompt", "prompt must hold nonempty user messages with string content")
    answer = row.data.get("solution")
    if not isinstance(answer, str) or not answer.strip():
        return source_defect("invalid_reference", "solution must be a nonempty reference answer")
    prompt = "\n\n".join(event.content for event in events)
    task = math_answer_task(row, prompt=prompt, answer=answer)
    if isinstance(task, ImportRejection):
        return task
    return task.model_copy(
        update={
            "context": ConversationInput(events=events),
            "tags": ("rlvr", "single-turn", "math"),
            "labels": {"source_id": SOURCE_ID},
        }
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.TRL,
                upstream_dataset=DATASET,
                upstream_name=REPO,
                upstream_url=huggingface_dataset_url(REPO, REVISION),
                build_path=VERSION,
                family="math-answer",
                tags=("rlvr", "single-turn", "math", "license:mit"),
                license_receipt=license_receipt(),
                notes=NOTES,
            ),
            config=CurationRecipe(
                name="deepmath-103k-mathspec",
                source=HfSource(REPO, REVISION, FILES, SourceFormat.PARQUET),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                rubric=RUBRIC,
                controls=CONTROLS,
            ),
        )
    ]
