# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TaskTrove-style structured review with injected batch or chat requests."""

import gzip
import hashlib
import io
import json
import re
import tarfile
import zlib
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from functools import partial
from typing import Any, Protocol

from zephyr import counters

from taskcompendium.harbor.shared_source import SOURCE_ARCHIVE, SourceBootstrapPayload
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import NoGrader, ScriptGrader, TaskResource, TaskSpec, VerifyitGrader
from taskcompendium.pipeline.chat_requests import MAX_DIRECT_CONCURRENT_REQUESTS, ChatClient, chat_output
from taskcompendium.pipeline.models import ReviewRecord, ReviewRubric, ReviewStatus, ReviewVerdict, is_conclusive
from taskcompendium.pipeline.query_cache import (
    CachedRequests,
    cached_batch_output,
    cached_request_output,
    read_cached_requests,
)
from taskcompendium.pipeline.review_requests import (
    DEFAULT_BATCH_POLL_SECONDS,
    DEFAULT_MAX_BATCH_BYTES,
    BatchClient,
    RequestOutput,
    batch_output,
    typed_batch_records,
)
from taskcompendium.pipeline.reviewer_spec import (
    BASE_RUBRIC,
    REVIEW_PAYLOAD_REVISION,
    SUPPORTED_REVIEW_PAYLOAD_REVISIONS,
    ReviewerSpec,
)
from taskcompendium.runtime.resources import inline_resource, resource_bytes

TOOL_NAME = "review_task"
CHAT_ENDPOINT = "/v1/chat/completions"
DEFAULT_REVIEW_MAX_TOKENS = 4096
DEFAULT_REVIEW_MAX_ATTEMPTS = 3
# Exponential backoff between retry attempts; rate-limited endpoints need the gap.
DEFAULT_RETRY_BACKOFF_SECONDS = 8.0
MAX_RETRY_BACKOFF_SECONDS = 120.0


def sleep_retry_backoff(retry_backoff_seconds: float, attempt: int) -> None:
    """Sleep before retry ``attempt`` (1-based); the backoff doubles and is capped."""
    if retry_backoff_seconds > 0:
        # Exponential backoff before retrying; rate-limited endpoints reject immediate re-bursts.
        time.sleep(min(retry_backoff_seconds * 2 ** (attempt - 1), MAX_RETRY_BACKOFF_SECONDS))


DEFAULT_REVIEW_RETRY_MAX_TOKENS = 8192
DEFAULT_PROMPT_CHARACTERS = 512000
RESOURCE_PREVIEW_CHARACTERS = 8192
RESOURCE_PREFIX_CHARACTERS = 100
PRIVATE_REASONING_PREVIEW_CHARACTERS = 512
TOTAL_RESOURCE_PREVIEW_CHARACTERS = 32768
MAX_RESOURCE_PREVIEWS = 256
MAX_PROTECTED_REVIEW_BYTES = 256 * 1024 * 1024
MULTISWE_VERIFIER_FILES = frozenset(
    {"fix-run.sh", "test-run.sh", "run.sh", "prepare.sh", "check_git_changes.sh", "test.patch"}
)


def private_evidence_summary(value: Any, evidence: str, preview_characters: int = 0) -> dict[str, Any]:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
    summary = {
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "byte_count": len(text.encode()),
        "character_count": len(text),
        "evidence": evidence,
    }
    if preview_characters:
        summary.update(text=text[:preview_characters], truncated=len(text) > preview_characters)
    return summary


def duplicate_public_context(text: str, messages: list[dict[str, Any]]) -> bool:
    """Recognize a complete source transcript with only role delimiters left over."""
    remaining = text
    for message in messages:
        position = remaining.find(message["content"])
        if position < 0:
            return False
        remaining = remaining[:position] + remaining[position + len(message["content"]) :]
    return re.fullmatch(r"(?:\s|\[(?:SYSTEM|USER|ASSISTANT|DEVELOPER)\]:)*", remaining) is not None


def private_test_preview(tests: dict[str, Any]) -> dict[str, Any]:
    """Bound fixture evidence while preserving non-fixture harness parameters."""
    result = dict(tests)
    remaining = TOTAL_RESOURCE_PREVIEW_CHARACTERS
    counts = {}
    for field in ("inputs", "outputs"):
        values = tests.get(field)
        if not isinstance(values, list):
            continue
        previews = []
        for value in values[:MAX_RESOURCE_PREVIEWS]:
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
            length = min(len(text), RESOURCE_PREVIEW_CHARACTERS, remaining)
            if length < len(text):
                preview = private_evidence_summary(value, "Private test fixture; full value retained in audit", length)
                preview.update(truncated=True, value_type=type(value).__name__)
                previews.append(preview)
            else:
                previews.append(value)
            remaining -= length
        result[field] = previews
        counts[field] = {
            "total_count": len(values),
            "preview_count": len(previews),
            "omitted_count": len(values) - len(previews),
        }
    result["fixture_preview_manifest"] = counts
    return result


SOURCE_CONTRACT_PREVIEW_POLICY = (
    "Public conversation, tool schemas, judge instructions, rubric and gold remain complete. "
    "Duplicate private transcripts point to their full public copy. Historical private model reasoning "
    "and large private test fixtures have explicit bounded previews with original counts and hashes. "
    "Omitted private preview text alone is not a defect; do not certify unseen test contents. "
    "Full source and verifier evidence remains in the audit."
)
ENCODED_TEST_PREVIEW_POLICY = (
    " Encoded ground_truth test fixtures are explicitly previewed, rather than scalar reference answers; "
    "harness parameters remain complete. Counts identify omitted cases; do not certify unseen contents."
)


@dataclass(frozen=True)
class PublicMessages:
    """The task's public conversation messages, indexed by role and content."""

    messages: list[dict[str, Any]]
    index: dict[tuple[str, str], int]


type ContractRedaction = Callable[[dict[str, Any], PublicMessages], None]
"""Replace one kind of private or duplicated source contract field with a bounded summary, in place."""


def _summarize_judge_sources(contract: dict[str, Any], _public: PublicMessages) -> None:
    for field in ("source_judge_data", "source_judge_toml"):
        if field in contract:
            contract[field] = private_evidence_summary(
                contract[field], "Original retained in audit; parsed rules retained separately"
            )


def _summarize_public_question(contract: dict[str, Any], public: PublicMessages) -> None:
    question = contract.get("question")
    if isinstance(question, str) and any(question == message["content"] for message in public.messages):
        contract["question"] = private_evidence_summary(question, "Complete question occurs in public conversation")


def _summarize_public_context(contract: dict[str, Any], public: PublicMessages) -> None:
    context = contract.get("context")
    if isinstance(context, str) and duplicate_public_context(context, public.messages):
        contract["context"] = private_evidence_summary(context, "Complete transcript occurs in public context.events")


def _summarize_metadata_system(contract: dict[str, Any], public: PublicMessages) -> None:
    metadata = contract.get("metadata")
    if not isinstance(metadata, dict):
        return
    system = metadata.get("system")
    if isinstance(system, str) and ("system", system) in public.index:
        metadata["system"] = private_evidence_summary(
            system, "Complete system instruction occurs in public context.events"
        )


def _metadata_message(message: dict[str, Any], public: PublicMessages) -> dict[str, Any]:
    role, content = message.get("role"), message.get("content")
    if isinstance(role, str) and isinstance(content, str) and (role, content) in public.index:
        evidence = f"Complete text occurs in public message {public.index[(role, content)]}"
        return {**message, "content": private_evidence_summary(content, evidence)}
    if role == "thinking":
        return {
            **message,
            "content": private_evidence_summary(
                content,
                "Private historical model reasoning; full trace retained in audit",
                PRIVATE_REASONING_PREVIEW_CHARACTERS,
            ),
        }
    return message


def _summarize_metadata_messages(contract: dict[str, Any], public: PublicMessages) -> None:
    metadata = contract.get("metadata")
    if not isinstance(metadata, dict):
        return
    source_messages = metadata.get("messages")
    if isinstance(source_messages, list):
        metadata["messages"] = [_metadata_message(message, public) for message in source_messages]


def _preview_provider_reasoning(contract: dict[str, Any], _public: PublicMessages) -> None:
    if "provider_reasoning" in contract:
        contract["provider_reasoning"] = private_evidence_summary(
            contract["provider_reasoning"],
            "Private provider reasoning; full trace retained in audit",
            RESOURCE_PREVIEW_CHARACTERS,
        )


def _preview_unit_tests(contract: dict[str, Any], _public: PublicMessages) -> None:
    verifier_metadata = contract.get("verifier_metadata")
    if isinstance(verifier_metadata, dict) and isinstance(verifier_metadata.get("unit_tests"), dict):
        verifier_metadata["unit_tests"] = private_test_preview(verifier_metadata["unit_tests"])


CONTRACT_REDACTIONS: tuple[ContractRedaction, ...] = (
    _summarize_judge_sources,
    _summarize_public_question,
    _summarize_public_context,
    _summarize_metadata_system,
    _summarize_metadata_messages,
    _preview_provider_reasoning,
    _preview_unit_tests,
)
"""The source contract redactions, applied in order; each touches its own fields."""


def _summarize_shared_provider_state(contract: dict[str, Any], payload: dict[str, Any]) -> None:
    """Point tool-provider state that duplicates a contract field at the contract's copy."""
    for provider in payload["environment_requirements"]["tool_providers"].values():
        state = provider["initial_state"]
        if not isinstance(state, dict):
            continue
        for field, value in state.items():
            if field in contract and contract[field] == value:
                state[field] = private_evidence_summary(
                    value,
                    f"Shared evidence is represented in grader_data.contract.{field}; full value retained in audit",
                )


def _preview_encoded_ground_truth(contract: dict[str, Any]) -> bool:
    """Preview a large ``reward_model.ground_truth`` that encodes test fixtures; return whether it did."""
    reward = contract.get("reward_model")
    if not (
        isinstance(reward, dict)
        and isinstance(reward.get("ground_truth"), str)
        and len(reward["ground_truth"]) > TOTAL_RESOURCE_PREVIEW_CHARACTERS
    ):
        return False
    encoded = reward["ground_truth"]
    try:
        tests = json.loads(encoded)
    except json.JSONDecodeError:
        return False
    if not (
        isinstance(tests, dict) and isinstance(tests.get("inputs"), list) and isinstance(tests.get("outputs"), list)
    ):
        return False
    reward["ground_truth"] = {
        **private_evidence_summary(encoded, "Encoded private tests; original retained in audit"),
        "parsed_test_preview": private_test_preview(tests),
    }
    return True


def project_source_contract(parameters: dict[str, Any], payload: dict[str, Any]) -> None:
    """Preview private traces and fixtures while keeping public instructions and judge rules whole."""
    contract = parameters["contract"]
    messages = [event for event in payload["context"]["events"] if event["type"] == "message"]
    public = PublicMessages(
        messages, {(message["role"], message["content"]): index for index, message in enumerate(messages)}
    )
    # Provider state is compared with the contract before any contract field is summarized.
    _summarize_shared_provider_state(contract, payload)
    for redact in CONTRACT_REDACTIONS:
        redact(contract, public)
    encoded_tests = _preview_encoded_ground_truth(contract)
    payload["source_contract_preview_policy"] = SOURCE_CONTRACT_PREVIEW_POLICY + (
        ENCODED_TEST_PREVIEW_POLICY if encoded_tests else ""
    )


def protected_source_verifier_resources(task: TaskSpec) -> tuple[TaskResource, ...]:
    """Decode the original source scorer only for private reviewer evidence."""
    if task.integrity_contract is None or task.integrity_contract.id != "shared-source":
        return ()
    (archive,) = (resource for resource in task.resources.verifier if resource.path == SOURCE_ARCHIVE)
    decoder = zlib.decompressobj()
    data = decoder.decompress(resource_bytes(archive), MAX_PROTECTED_REVIEW_BYTES + 1)
    if len(data) > MAX_PROTECTED_REVIEW_BYTES or not decoder.eof or decoder.unused_data:
        raise ValueError("Protected source reviewer archive is incomplete or exceeds its decoded byte limit")
    source = SourceBootstrapPayload.model_validate_json(data)
    if source.contract != task.integrity_contract:
        raise ValueError("Protected source reviewer archive differs from the published integrity contract")
    names = sorted(source.tests, key=lambda name: (name == "config.json", name))
    return tuple(inline_resource(f"tests/{name}", bytes.fromhex(source.tests[name])) for name in names)


def multiswe_verifier_resources(task: TaskSpec) -> tuple[TaskResource, ...]:
    """Read captured Multi-SWE verifier files for private review evidence."""
    if task.integrity_contract is None or task.integrity_contract.id != "multi-swe-delivery":
        return ()
    (resource,) = (resource for resource in task.resources.verifier if resource.path == "home-grading.tar.gz")
    encoded = resource_bytes(resource)
    if hashlib.sha256(encoded).hexdigest() != task.integrity_contract.archive_sha256:
        raise ValueError("Multi-SWE reviewer archive differs from the published integrity contract")
    with gzip.GzipFile(fileobj=io.BytesIO(encoded)) as compressed:
        data = compressed.read(MAX_PROTECTED_REVIEW_BYTES + 1)
    if len(data) > MAX_PROTECTED_REVIEW_BYTES:
        raise ValueError("Multi-SWE reviewer archive exceeds its decoded byte limit")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        for member in archive:
            if member.name not in MULTISWE_VERIFIER_FILES:
                continue
            if not member.isfile() or member.name in files:
                raise ValueError("Multi-SWE reviewer archive has an ambiguous verifier file")
            stream = archive.extractfile(member)
            assert stream is not None
            files[member.name] = stream.read()
    return tuple(inline_resource(f"home/{name}", files[name]) for name in sorted(files))


def review_payload(task: TaskSpec, *, payload_revision: str = REVIEW_PAYLOAD_REVISION) -> dict[str, Any]:
    """Expose bounded readable fixture evidence without duplicating encoded bytes."""
    if payload_revision not in SUPPORTED_REVIEW_PAYLOAD_REVISIONS:
        raise ValueError(f"Unsupported review payload revision: {payload_revision}")
    payload = task.model_dump(mode="json", exclude={"execution_requirements", "verifier_execution_requirements"})
    remaining = TOTAL_RESOURCE_PREVIEW_CHARACTERS
    previews = []
    source_verifier = protected_source_verifier_resources(task) if payload_revision in {"5", "6"} else ()
    if payload_revision == "6":
        source_verifier += multiswe_verifier_resources(task)
    resources = [
        (role, resource)
        for role, group in (
            ("all", task.resources.all),
            ("worker", task.resources.worker),
            ("oracle", task.resources.oracle),
            ("source_verifier", source_verifier),
            ("verifier", task.resources.verifier),
        )
        for resource in group
    ]
    environments = [("actor_build", task.environment_requirements, payload["environment_requirements"])]
    if isinstance(task.grader, ScriptGrader | VerifyitGrader) and task.grader.environment is not None:
        environments.append(("grader_build", task.grader.environment, payload["grader"]["environment"]))
    for role, environment, projected in environments:
        projected.pop("packages_lock")
        if environment.docker_build is not None:
            resources.extend((role, resource) for resource in environment.docker_build.files)
            projected["docker_build"] = {"resource_role": role, "status": "unresolved"}
    manifest = []
    text_previews: list[dict[str, Any]] = []
    for role, resource in resources:
        data = resource_bytes(resource)
        signature = {
            "role": role,
            **resource.model_dump(mode="json", exclude={"source"}),
            "sha256": hashlib.sha256(data).hexdigest(),
            "byte_count": len(data),
        }
        manifest.append(signature)
        if len(previews) == MAX_RESOURCE_PREVIEWS:
            continue
        preview = dict(signature)
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            preview.update({"encoding": "binary", "text": None, "truncated": True})
        else:
            preview.update(encoding="utf-8", text=text[:RESOURCE_PREVIEW_CHARACTERS], character_count=len(text))
            remaining -= min(len(text), RESOURCE_PREFIX_CHARACTERS)
            text_previews.append(preview)
        previews.append(preview)
    # Reserve every selected file's prefix before large fixtures can consume the budget.
    for preview in text_previews:
        text = preview["text"]
        prefix_length = min(len(text), RESOURCE_PREFIX_CHARACTERS)
        length = min(len(text), prefix_length + remaining)
        preview.update(text=text[:length], truncated=length < preview["character_count"])
        remaining -= length - prefix_length
    payload["resources"] = previews
    payload["resource_manifest"] = {
        "total_count": len(resources),
        "preview_count": len(previews),
        "omitted_count": len(resources) - len(previews),
        "sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
    }
    if isinstance(task.grader, NoGrader):
        parameters = payload["grader"].pop("contract")
        if "contract" in parameters:
            project_source_contract(parameters, payload)
        payload["grader_data"] = parameters
    for resource in task.resources.verifier:
        if resource.path == "config.json":
            parameters = json.loads(resource_bytes(resource))
            if "contract" in parameters:
                project_source_contract(parameters, payload)
            payload["grader_data"] = parameters
    payload["resource_preview_policy"] = (
        "Execution resource requirements and package-lock artifact locations are omitted; qualification is separate. "
        "Resources are private reviewer evidence, with roles identifying what the actor sees. "
        "actor_build and grader_build are unresolved image-build inputs, separate from workspace mounts. "
        f"Text previews reserve the first {RESOURCE_PREFIX_CHARACTERS} characters of each selected UTF-8 file, "
        f"then expand in file order up to {RESOURCE_PREVIEW_CHARACTERS:,} characters per file "
        f"and {TOTAL_RESOURCE_PREVIEW_CHARACTERS:,} characters in total. Truncation is explicit; "
        "original bytes remain in the audit. "
        f"At most {MAX_RESOURCE_PREVIEWS} files are previewed, prioritizing public inputs and control scripts "
        "over private test cases. "
        "The resource manifest records omitted files. The verifier resource list is summarized for this review. "
        "Missing preview text is not a task defect. Do not certify unseen cases; use reference_status=unknown "
        "if agreement depends on omitted content."
    )
    if source_verifier:
        payload["resource_preview_policy"] += (
            " source_verifier is the original grader text decoded from the protected "
            "taskcompendium-source-input archive for this review only; the archive and TaskSpec remain unchanged."
        )
    return payload


@dataclass(frozen=True)
class ReviewAttempt:
    """Requests and responses observed for one retry budget group."""

    number: int
    task_ids: tuple[str, ...]
    query_task_ids: dict[str, list[str]]
    requests: RequestOutput


@dataclass(frozen=True)
class ReviewBatchResult:
    """Task verdicts and the request observations that produced them."""

    reviews: list[ReviewRecord]
    attempts: list[ReviewAttempt]


class Reviewer(Protocol):
    @property
    def identity(self) -> dict[str, Any]: ...

    def review(
        self,
        tasks: Sequence[TaskSpec],
        rubric: ReviewRubric,
        *,
        originals: Mapping[str, TaskSpec] | None = None,
        cached: CachedRequests | None = None,
    ) -> ReviewBatchResult:
        """Review ``tasks``; ``cached`` is this batch's share of a ``read_cache`` result."""
        ...

    def read_cache(self, batches: Sequence[Sequence[TaskSpec]], rubric: ReviewRubric) -> list[CachedRequests | None]:
        """Read the cached first-attempt responses of several review batches together."""
        ...


def review_batch_id(task_ids: Iterable[str]) -> str:
    """The identity of one review batch, which names its input file and its evidence."""
    return canonical_sha256({"task_ids": list(task_ids)})


def review_tasks(
    tasks: Sequence[TaskSpec],
    rubric: ReviewRubric,
    reviewer: Reviewer,
    *,
    cached: CachedRequests | None,
) -> ReviewBatchResult:
    """Review tasks and return their verdicts and observed attempts for a caller's sink.

    ``cached`` is this batch's share of ``reviewer.read_cache``; pass ``None``
    to let the reviewer read its cache. Unexpected failures propagate.
    """
    if not tasks:
        return ReviewBatchResult([], [])
    result = reviewer.review(tasks, rubric, cached=cached)
    expected = {task.id for task in tasks}
    if len(result.reviews) != len(tasks) or {review.task_id for review in result.reviews} != expected:
        raise ValueError("Audit observations do not match the eligible task membership")
    for status, count in Counter(review.status for review in result.reviews).items():
        counters.current_stage().update_counter(f"review/final/{status}", count)
    return result


def completion_body(
    task: TaskSpec, rubric: ReviewRubric, spec: ReviewerSpec, original: TaskSpec | None = None
) -> dict[str, Any]:
    """Build a domain-specific review request with explicitly private verifier data."""
    instructions = (
        BASE_RUBRIC
        + f"\nArea rubric: {rubric.id}@{rubric.version}\nArea criteria:\n"
        + "\n".join(f"- {criterion}" for criterion in rubric.criteria)
    )
    content = json.dumps(review_payload(task, payload_revision=spec.payload_revision), ensure_ascii=False)
    if original is not None:
        instructions += (
            "\nCompare the candidate with the original. Reject changes to intent, facts, language, schema, "
            "or constraints. Assess the candidate and return its task_id."
        )
        content = json.dumps(
            {
                "original": review_payload(original, payload_revision=spec.payload_revision),
                "candidate": review_payload(task, payload_revision=spec.payload_revision),
            },
            ensure_ascii=False,
        )
    if rubric.environment_inventory is not None:
        instructions += (
            "\nThe environment inventory is private reviewer evidence. Its origin and roots describe "
            "what was inspected. A source manifest describes declared files, not a booted image. "
            "Paths establish availability only within the stated scope; they do not establish file contents, "
            "dependency compatibility or a passing solution. A truncated inventory cannot establish absence. "
            "Do not claim that execution occurred from a file listing."
        )
        content = json.dumps(
            {
                "task": json.loads(content),
                "environment_inventory": asdict(rubric.environment_inventory),
            },
            ensure_ascii=False,
        )
    schema = ReviewVerdict.model_json_schema()
    schema["properties"]["task_id"]["const"] = task.id
    return {
        "model": spec.model,
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": content},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": TOOL_NAME,
                    "description": "Record quality findings for this task",
                    "strict": True,
                    "parameters": schema,
                },
            }
        ],
        "tool_choice": {"type": "function", "function": {"name": TOOL_NAME}},
        "parallel_tool_calls": False,
        **spec.sampling_body,
        "max_tokens": spec.max_tokens,
    }


def review_records(output: str, task_ids: Sequence[str]) -> list[ReviewRecord]:
    """Validate typed verdicts and task identities after batch protocol checks."""
    return [
        ReviewRecord(task_id=response.task_id, status=response.status, verdict=response.value, detail=response.detail)
        for response in typed_batch_records(
            output,
            task_ids,
            tool_name=TOOL_NAME,
            validate=lambda value, _task_id: ReviewVerdict.model_validate_json(value),
            identity_error="Review task ID does not match request",
        )
    ]


@dataclass(frozen=True)
class BatchReviewer:
    """Review one task per provider batch request."""

    client: BatchClient
    spec: ReviewerSpec
    poll_seconds: float = DEFAULT_BATCH_POLL_SECONDS
    query_cache_root: str | None = None
    max_batch_bytes: int = DEFAULT_MAX_BATCH_BYTES

    @property
    def identity(self) -> dict[str, Any]:
        return _reviewer_identity(self, mode="batch")

    def review(
        self,
        tasks: Sequence[TaskSpec],
        rubric: ReviewRubric,
        *,
        originals: Mapping[str, TaskSpec] | None = None,
        cached: CachedRequests | None = None,
    ) -> ReviewBatchResult:
        return _review_with_retries(self, tasks, rubric, originals=originals, cached=cached)

    def read_cache(self, batches: Sequence[Sequence[TaskSpec]], rubric: ReviewRubric) -> list[CachedRequests | None]:
        return _read_review_cache(self, batches, rubric)

    def request_output(
        self, requests: Sequence[dict[str, Any]], *, cached: CachedRequests | None = None
    ) -> RequestOutput:
        if self.query_cache_root is not None:
            return cached_batch_output(
                self.client,
                requests,
                cache_root=self.query_cache_root,
                model_revision=self.spec.cache_revision,
                poll_seconds=self.poll_seconds,
                valid_completion=valid_review_completion,
                max_batch_bytes=self.max_batch_bytes,
                cached=cached,
            )
        return batch_output(
            self.client,
            requests,
            poll_seconds=self.poll_seconds,
            max_batch_bytes=self.max_batch_bytes,
        )


@dataclass(frozen=True)
class ChatReviewer:
    """Review grouped tasks through bounded direct chat calls."""

    client: ChatClient
    spec: ReviewerSpec
    query_cache_root: str | None = None
    max_concurrent: int = MAX_DIRECT_CONCURRENT_REQUESTS
    max_batch_bytes: int = DEFAULT_MAX_BATCH_BYTES

    @property
    def identity(self) -> dict[str, Any]:
        return _reviewer_identity(self, mode="chat")

    def review(
        self,
        tasks: Sequence[TaskSpec],
        rubric: ReviewRubric,
        *,
        originals: Mapping[str, TaskSpec] | None = None,
        cached: CachedRequests | None = None,
    ) -> ReviewBatchResult:
        return _review_with_retries(self, tasks, rubric, originals=originals, cached=cached)

    def read_cache(self, batches: Sequence[Sequence[TaskSpec]], rubric: ReviewRubric) -> list[CachedRequests | None]:
        return _read_review_cache(self, batches, rubric)

    def request_output(
        self, requests: Sequence[dict[str, Any]], *, cached: CachedRequests | None = None
    ) -> RequestOutput:
        submit = partial(
            chat_output,
            self.client,
            max_concurrent=self.max_concurrent,
            max_batch_bytes=self.max_batch_bytes,
        )
        if self.query_cache_root is not None:
            return cached_request_output(
                requests,
                cache_root=self.query_cache_root,
                model_revision=self.spec.cache_revision,
                valid_completion=valid_review_completion,
                submit=submit,
                cached=cached,
            )
        return submit(requests)


def _reviewer_identity(reviewer: BatchReviewer | ChatReviewer, *, mode: str) -> dict[str, Any]:
    return {"mode": mode, **reviewer.spec.identity}


def _read_review_cache(
    reviewer: BatchReviewer | ChatReviewer, batches: Sequence[Sequence[TaskSpec]], rubric: ReviewRubric
) -> list[CachedRequests | None]:
    if reviewer.query_cache_root is None:
        return [None] * len(batches)
    requests = [[review_request(reviewer, task, rubric) for task in batch] for batch in batches]
    return list(
        read_cached_requests(requests, cache_root=reviewer.query_cache_root, model_revision=reviewer.spec.cache_revision)
    )


def _review_with_retries(
    reviewer: BatchReviewer | ChatReviewer,
    tasks: Sequence[TaskSpec],
    rubric: ReviewRubric,
    *,
    originals: Mapping[str, TaskSpec] | None,
    cached: CachedRequests | None,
) -> ReviewBatchResult:
    if reviewer.spec.max_attempts < 1:
        raise ValueError("At least one review attempt is required")
    records: dict[str, ReviewRecord] = {}
    attempts = []
    remaining = list(tasks)
    budgets = {task.id: (reviewer.spec.max_tokens, reviewer.spec.prompt_budget) for task in tasks}
    for attempt in range(reviewer.spec.max_attempts):
        if not remaining:
            break
        if attempt > 0:
            sleep_retry_backoff(reviewer.retry_backoff_seconds, attempt)
        groups: dict[tuple[int, int], list[TaskSpec]] = {}
        for task in remaining:
            groups.setdefault(budgets[task.id], []).append(task)
        for (max_tokens, max_prompt_characters), group in groups.items():
            attempt_reviewer = replace(
                reviewer,
                spec=replace(reviewer.spec, max_tokens=max_tokens, prompt_budget=max_prompt_characters),
            )
            results = review_attempt(
                attempt_reviewer,
                group,
                rubric,
                number=attempt,
                originals=originals,
                # A shared read covers the first attempt's requests; retries change their budgets.
                cached=cached if attempt == 0 else None,
            )
            attempts.extend(results.attempts)
            records.update((record.task_id, record) for record in results.reviews)
            for record in results.reviews:
                if record.status == ReviewStatus.INVALID:
                    budgets[record.task_id] = (
                        max(max_tokens, reviewer.spec.retry_max_tokens),
                        max(max_prompt_characters, reviewer.spec.retry_prompt_budget),
                    )
        remaining = [task for task in tasks if not is_conclusive(records[task.id])]
    return ReviewBatchResult([records[task.id] for task in tasks], attempts)


def review_request(
    reviewer: BatchReviewer | ChatReviewer,
    task: TaskSpec,
    rubric: ReviewRubric,
    original: TaskSpec | None = None,
) -> dict[str, Any]:
    """Build the exact provider request without submitting or caching it."""
    if reviewer.query_cache_root is not None:
        payload = review_payload(task, payload_revision=reviewer.spec.payload_revision)
        payload.pop("id")
        payload.pop("source")
        semantic_id = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        if original is not None:
            original = original.model_copy(update={"id": "original", "source": None})
        task = task.model_copy(update={"id": semantic_id, "source": None})
        body = completion_body(task, rubric, reviewer.spec, original)
        query_id = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        task = task.model_copy(update={"id": query_id})
    body = completion_body(task, rubric, reviewer.spec, original)
    return {"custom_id": task.id, "method": "POST", "url": CHAT_ENDPOINT, "body": body}


def review_attempt(
    reviewer: BatchReviewer | ChatReviewer,
    tasks: Sequence[TaskSpec],
    rubric: ReviewRubric,
    *,
    number: int,
    originals: Mapping[str, TaskSpec] | None,
    cached: CachedRequests | None = None,
) -> ReviewBatchResult:
    """Return one attempt, leaving retries and persistence to callers."""
    requests, pending = [], []
    task_ids = {}
    for supplied_task in tasks:
        original = originals[supplied_task.id] if originals is not None else None
        request = review_request(reviewer, supplied_task, rubric, original)
        body = request["body"]
        if len(json.dumps(body, ensure_ascii=False)) > reviewer.spec.prompt_budget:
            pending.append(
                ReviewRecord(
                    task_id=supplied_task.id,
                    status=ReviewStatus.UNAVAILABLE,
                    verdict=None,
                    detail="Review context exceeds configured character budget",
                )
            )
            continue
        if reviewer.query_cache_root is not None:
            task_ids.setdefault(request["custom_id"], []).append(supplied_task.id)
        requests.append(request)
    if not requests:
        return ReviewBatchResult(pending, [])
    if reviewer.query_cache_root is not None:
        raw_output = reviewer.request_output(requests, cached=cached)
        records = review_records(raw_output.output, list(task_ids))
        reviews = [
            record.model_copy(
                update={
                    "task_id": task_id,
                    "verdict": record.verdict.model_copy(update={"task_id": task_id}) if record.verdict else None,
                }
            )
            for record in records
            for task_id in task_ids[record.task_id]
        ] + pending
        return ReviewBatchResult(
            reviews, [ReviewAttempt(number, tuple(task.id for task in tasks), task_ids, raw_output)]
        )
    raw_output = reviewer.request_output(requests)
    reviews = review_records(raw_output.output, [row["custom_id"] for row in requests]) + pending
    return ReviewBatchResult(reviews, [ReviewAttempt(number, tuple(task.id for task in tasks), {}, raw_output)])


def valid_review_completion(output: str, task_id: str) -> bool:
    return is_conclusive(review_records(output, [task_id])[0])
