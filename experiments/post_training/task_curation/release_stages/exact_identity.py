# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Census exact question and answer identity across two sealed MCQA populations."""

import hashlib
import json
import logging
import re
import tempfile
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import ScriptGrader, TaskSpec, TextMessage, VerifyitGrader
from taskcompendium.runtime.resources import resource_bytes
from taskcompendium.source_fingerprints import SourceFingerprint

from experiments.post_training.task_curation.datasets.tasktrove.qa import (
    LISTED_OPTIONS,
    MCQA_FORMAT_PREFIX,
    MCQA_FORMAT_WRAPPERS,
)
from experiments.post_training.task_curation.ingest_stages.placement import regional_worker
from experiments.post_training.task_curation.release_stages import guard
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref, seal_json

logger = logging.getLogger(__name__)
DELIVERY_SUFFIX = re.compile(r"\n\nReturn one option letter from (?:A through [A-Z]|[A-Z](?:, [A-Z])+)\.\Z")
GENERIC_NATIVE_HEADER = (
    MCQA_FORMAT_PREFIX + "'Answer: \\boxed{X}' where X is the correct option "
    "(e.g. 'Answer: \\boxed{A}', 'Answer: \\boxed{1}', 'Answer: \\boxed{E}')."
)


class ExactIdentityInputs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["atlas-exact-mcqa-identity-inputs-v1"] = "atlas-exact-mcqa-identity-inputs-v1"
    plan: ArtifactRef
    release_id: str
    source_revision: str
    fingerprints: dict[str, SourceFingerprint] = Field(min_length=2, max_length=2)
    producer_revision: str
    cluster: str
    artifact_root: str


@dataclass(frozen=True)
class ChoiceIdentity:
    question: str
    answer: str


def native_question(prompt: str) -> str:
    """Remove the native formatting header without adjudicating question quality."""
    header, separator, question = prompt.partition("\n\n")
    if header == GENERIC_NATIVE_HEADER and separator and question.strip():
        return question
    listed = LISTED_OPTIONS.search(header)
    if listed is None or not separator or not question.strip():
        raise ValueError("Unrecognized native MCQA delivery header")
    options = listed.group(1)
    headers = {
        f"{MCQA_FORMAT_PREFIX}'Answer: {wrapper.format(options)}' " f"(e.g. 'Answer: {wrapper.format(example)}')."
        for wrapper in MCQA_FORMAT_WRAPPERS
        for example in options.split("/")
    }
    if header not in headers:
        raise ValueError("Unrecognized native MCQA delivery header")
    return question


def choice_identity(task: TaskSpec) -> ChoiceIdentity:
    """Strip declared delivery wrappers, preserving question, options and answer letter."""
    if len(task.context.events) != 1:
        raise ValueError("Exact MCQA identity requires one public message")
    message = task.context.events[0]
    if not isinstance(message, TextMessage) or message.role != "user":
        raise ValueError("Exact MCQA identity requires a user text question")
    prompt = message.content
    if isinstance(task.grader, VerifyitGrader) and task.grader.mode == "mcq":
        answer = task.grader.parameters["expected"]
        if not DELIVERY_SUFFIX.search(prompt):
            raise ValueError("Unrecognized converted MCQA delivery suffix")
    elif isinstance(task.grader, ScriptGrader):
        contracts = [r for r in task.resources.verifier if r.path == "contract.json"]
        if len(contracts) != 1:
            raise ValueError("Native MCQA identity requires one sealed contract")
        native = json.loads(resource_bytes(contracts[0]))["native_row"]
        if native["responses_create_params"]["input"] != [{"role": "user", "content": prompt}]:
            raise ValueError("Native question differs from its grader contract")
        answer = native["expected_answer"]
        if not prompt.startswith(MCQA_FORMAT_PREFIX):
            raise ValueError("Unrecognized native MCQA delivery prefix")
        prompt = native_question(prompt)
    else:
        raise ValueError("Unsupported MCQA grader contract")
    question = DELIVERY_SUFFIX.sub("", prompt)
    if not isinstance(answer, str) or not re.fullmatch(r"[A-Z]", answer.strip().upper()):
        raise ValueError("MCQA identity requires an explicit option letter")
    return ChoiceIdentity(" ".join(unicodedata.normalize("NFKC", question).split()), answer.strip().upper())


@dataclass(frozen=True)
class ExtractionUnavailable:
    task_id: str
    detail: str
    header_sha256: str | None
    safe_format: str | None
    status: Literal["UNAVAILABLE"] = "UNAVAILABLE"
    reason: Literal["identity-extraction-unavailable"] = "identity-extraction-unavailable"


def extraction_unavailable(task: TaskSpec, error: Exception) -> ExtractionUnavailable:
    """Retain typed residuals and only whitelisted formatting syntax, never question text."""
    header = None
    safe = None
    if task.context.events and isinstance(task.context.events[0], TextMessage):
        header = task.context.events[0].content.partition("\n\n")[0]
        labels = LISTED_OPTIONS.search(header)
        if labels is not None:
            headers = {
                f"{MCQA_FORMAT_PREFIX}'Answer: {wrapper.format(labels.group(1))}' "
                f"(e.g. 'Answer: {wrapper.format(chr(example))}')."
                for wrapper in MCQA_FORMAT_WRAPPERS
                for example in range(ord("A"), ord("Z") + 1)
            }
            safe = header if header in headers else None
    return ExtractionUnavailable(task.id, str(error)[:300], canonical_sha256(header) if header else None, safe)


@dataclass(frozen=True)
class IdentityCensus:
    rows: int
    keys: Counter[str]
    questions: Counter[str]
    key_sha256: str
    unavailable: tuple[ExtractionUnavailable, ...] = ()


def census(fingerprint: SourceFingerprint, bucket: str) -> IdentityCensus:
    """Hash-verify every sealed Parquet file before scanning every task's identity."""
    keys: Counter[str] = Counter()
    questions: Counter[str] = Counter()
    rows = 0
    unavailable = []
    for uri, digest in sorted(fingerprint.inputs.items()):
        if not uri.startswith(f"s3://{bucket}/"):
            raise ValueError("Exact identity population is outside the worker region")
        with tempfile.TemporaryFile() as local:
            sha = hashlib.sha256()
            with StoragePath(uri).open("rb") as remote:
                while chunk := remote.read(8 * 1024 * 1024):
                    sha.update(chunk)
                    local.write(chunk)
            if sha.hexdigest() != digest:
                raise ValueError(f"Exact identity population digest differs: {uri}")
            local.seek(0)
            parquet = pq.ParquetFile(local)
            column = "lowered_task_spec" if "lowered_task_spec" in parquet.schema_arrow.names else "task_spec"
            for batch in parquet.iter_batches(batch_size=128, columns=[column]):
                for encoded in batch.column(column).to_pylist():
                    document = json.loads(encoded)
                    task = TaskSpec.model_validate(document.get("task", document))
                    rows += 1
                    try:
                        identity = choice_identity(task)
                    except (ValueError, KeyError) as error:
                        unavailable.append(extraction_unavailable(task, error))
                        continue
                    keys[canonical_sha256((identity.question, identity.answer))] += 1
                    questions[canonical_sha256(identity.question)] += 1
                if rows % 8192 == 0:
                    logger.info("EXACT_IDENTITY_PROGRESS rows=%d expected=%d", rows, fingerprint.task_count)
    if rows != fingerprint.task_count:
        raise ValueError(f"Exact identity count differs: {rows} != {fingerprint.task_count}")
    return IdentityCensus(rows, keys, questions, canonical_sha256(sorted(keys.items())), tuple(unavailable))


def compare(left: IdentityCensus, right: IdentityCensus) -> dict:
    """Report unique identities and occurrence counts so within-source repeats stay visible."""
    shared = left.keys.keys() & right.keys.keys()
    complete = not left.unavailable and not right.unavailable
    return {
        "complete": complete,
        "left_unavailable": len(left.unavailable),
        "right_unavailable": len(right.unavailable),
        "known_shared_unique_lower_bound": len(shared),
        "left_rows": left.rows,
        "right_rows": right.rows,
        "left_unique": len(left.keys) if complete else None,
        "known_left_unique": len(left.keys),
        "right_unique": len(right.keys) if complete else None,
        "known_right_unique": len(right.keys),
        "exact_shared_unique": len(shared) if complete else None,
        "exact_shared_occurrences": sum(min(left.keys[k], right.keys[k]) for k in shared) if complete else None,
        "left_rows_matching_right": sum(left.keys[k] for k in shared) if complete else None,
        "known_left_matching_rows_lower_bound": sum(left.keys[k] for k in shared),
        "right_rows_matching_left": sum(right.keys[k] for k in shared) if complete else None,
        "known_right_matching_rows_lower_bound": sum(right.keys[k] for k in shared),
        "shared_questions_unique": len(left.questions.keys() & right.questions.keys()) if complete else None,
        "left_identity_sha256": left.key_sha256,
        "right_identity_sha256": right.key_sha256,
    }


def verified_inputs(reference: ArtifactRef, repo_root: Path) -> ExactIdentityInputs:
    """Validate the landed worker and exact frozen release scope before any census."""
    inputs = ExactIdentityInputs.model_validate(read_ref(reference))
    if guard.attested_revision() != inputs.producer_revision:
        raise ValueError("Exact identity worker differs from its sealed producer")
    guard.assert_submission_allowed(repo_root)
    regional_worker(inputs.cluster, inputs.artifact_root, inputs.artifact_root)
    plan = read_ref(inputs.plan)
    if (plan["release_id"], plan["source_revision"]) != (inputs.release_id, inputs.source_revision):
        raise ValueError("Exact identity inputs belong to another frozen cut")
    if inputs.artifact_root != str(StoragePath(plan["release_root"]) / "exact-identity"):
        raise ValueError("Exact identity output is outside its frozen release")
    return inputs


def seal_measurement(
    reference: ArtifactRef, inputs: ExactIdentityInputs, sources: list[str], measured: list[IdentityCensus]
) -> ArtifactRef:
    """Seal the population diagnostics and refuse incomplete exact totals."""
    attempt = StoragePath(inputs.artifact_root) / "attempts" / uuid4().hex
    residuals = {}
    for source, measured_source in zip(sources, measured, strict=True):
        if measured_source.unavailable:
            ref = seal_json(
                str(attempt / f"{canonical_sha256(source)}-unavailable.json"),
                {
                    "source_id": source,
                    "status": "UNAVAILABLE",
                    "findings": [asdict(x) for x in measured_source.unavailable],
                },
            )
            residuals[source] = {"count": len(measured_source.unavailable), "receipt": ref.model_dump(mode="json")}
    document = {
        "kind": "atlas-exact-mcqa-identity-receipt-v1",
        "inputs": reference.model_dump(mode="json"),
        "sources": sources,
        "normalization": {
            "unicode": "NFKC",
            "whitespace": "collapse",
            "case": "preserve",
            "delivery": "remove declared wrappers only",
            "identity": ["question including options", "uppercase answer letter"],
        },
        "measurement": compare(*measured),
        "unavailable_by_source": residuals,
        "completed_at": datetime.now(UTC).isoformat(),
    }
    result = seal_json(str(attempt / "receipt.json"), document)
    print(
        "EXACT_IDENTITY_MEASURED "
        + json.dumps({"receipt": result.model_dump(mode="json"), "measurement": document["measurement"]}),
        flush=True,
    )
    if residuals:
        raise ValueError(f"Exact identity UNAVAILABLE; complete population diagnostics sealed at {result.uri}")
    return result


def run_exact(reference: ArtifactRef, *, repo_root: Path) -> ArtifactRef:
    """Measure both complete populations and publish their typed diagnostic result."""
    inputs = verified_inputs(reference, repo_root)
    sources = sorted(inputs.fingerprints)
    measured = [census(inputs.fingerprints[source], StoragePath(inputs.artifact_root).bucket) for source in sources]
    return seal_measurement(reference, inputs, sources, measured)
