# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One deterministic task: its conversation, environment, grader, and answer format.

A grader is one of three kinds. ``VerifyitGrader`` names a verifyit mode, graded in process
against the extracted answer or, with a placement, by the verifyit command in a machine.
``ScriptGrader`` runs a command in a machine and reads its reward. A placement says which
machine grades: the agent's own machine after the harness ends, or a fresh grading machine.
``NoGrader`` records why a task cannot be graded. The answer format says how the final answer is requested from the model
and extracted from its conversation.
"""

import base64
import binascii
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated, Any, ClassVar, Literal, NoReturn

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, field_validator, model_validator
from rigging.filesystem.path_validation import validate_relative_file_path, validate_relative_file_paths
from rltypes.execution import ExecutionLimits
from rltypes.rollouts import ChatMessage, ToolCall
from shellbox.machine import CommandSemantics as CommandSemantics
from shellbox.machine import MachineResources, PackageSpec
from verifyit.candidate import candidate_spec
from verifyit.grade import InvalidTask
from verifyit.json_objects import unique_object
from verifyit.judge_contract import validate_judge_spec
from verifyit.modes.extract import extract_boxed, unwrap_enclosing_fence
from verifyit.spec import (
    DEFAULT_OUTPUT,
    DEFAULT_WORKSPACE,
    EmptyOutputPolicy,
    GotestSpec,
    JudgeSpec,
    JunitSpec,
    PytestSpec,
    ScriptSpec,
    Spec,
    StdioSpec,
    spec_from_table,
)

SUBSET_LABEL = "subset_id"

SCHEMA_VERSION = "0.32"
PREVIOUS_SCHEMA_VERSION = "0.31"
DOCKER_IMAGE_PATTERN = r"^[^\s@]+@sha256:[0-9a-f]{64}$"
TOOL_ARGUMENTS_OBJECT_ERROR = "Tool arguments must be a JSON object"
TEXT_MESSAGE_ROLES = frozenset({"system", "developer", "user", "assistant"})


class AnswerType(StrEnum):
    """The kind of result the task asks the model to produce."""

    TEXT = "text"
    NUMBER = "number"
    JSON = "json"
    FILE = "file"
    STATE = "state"
    WORKSPACE_STATE = "workspace_state"
    NATIVE_ACTION = "native_action"


class ReasoningMarkupPolicy(StrEnum):
    """How a malformed reasoning span in a model reply affects the task's grade.

    GRADE scores the attempt as usual. REJECT grades it as a reward-0 submission failure.
    """

    GRADE = "grade"
    REJECT = "reject"


class Source(BaseModel):
    """Pinned provenance for the source row and the importer that converted it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: str
    revision: str
    row: str
    importer_revision: str

    @model_validator(mode="after")
    def validate_source(self) -> "Source":
        if not all((self.dataset, self.revision, self.row, self.importer_revision)):
            raise ValueError("Complete source provenance is required")
        return self


def _reject_json_constant(value: str) -> NoReturn:
    raise ValueError(f"Non-JSON numeric constant: {value}")


class FunctionCall(BaseModel):
    """A protocol-independent function name and decoded argument object."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    name: str = Field(min_length=1)
    arguments: dict[str, JsonValue]


class FunctionDefinition(BaseModel):
    """Function advertised to the model, without an execution binding."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    parameters: dict[str, JsonValue]
    description: str | None = None
    strict: bool | None = None


class ShellToolBinding(BaseModel):
    """Execute a declared interaction tool's string argument as a Bash command."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["shell"] = "shell"
    command_parameter: str = Field(min_length=1)


def tool_call_arguments(call: ToolCall) -> JsonValue:
    """Decode finite JSON arguments from a ``ToolCall``, rejecting duplicate keys and non-JSON strings."""
    if not isinstance(call.arguments, str):
        raise ValueError("Tool call arguments must be a JSON string")
    return decode_json_value(call.arguments)


def tool_call_object_arguments(call: ToolCall) -> dict[str, JsonValue]:
    """Return the decoded argument object or reject non-object submission evidence."""
    arguments = tool_call_arguments(call)
    if not isinstance(arguments, dict):
        raise SubmissionFailure(TOOL_ARGUMENTS_OBJECT_ERROR)
    return arguments


def is_tool_call_message(message: ChatMessage) -> bool:
    return message.role == "assistant" and bool(message.tool_calls)


def is_text_message(message: ChatMessage) -> bool:
    return message.role in TEXT_MESSAGE_ROLES and not message.tool_calls


def format_conversation(messages: tuple[ChatMessage, ...]) -> str:
    """Format a structured conversation as readable instruction text."""
    sections = []
    for message in messages:
        if message.role == "tool":
            sections.append(f"Tool result {message.tool_call_id}:\n{message.content}")
        elif message.tool_calls:
            calls = "\n".join(f"{call.id}: {call.name}({tool_call_arguments(call)})" for call in message.tool_calls)
            content = f"{message.content}\n" if message.content is not None else ""
            sections.append(f"Assistant:\n{content}{calls}")
        else:
            assert isinstance(message.content, str)
            sections.append(f"{message.role.title()}:\n{message.content.strip()}")
    return "\n\n".join(sections)


def validate_tool_call(call: ToolCall) -> None:
    """Validate one task-conversation tool call: no extra fields, function type, strict JSON arguments."""
    if call.extra or call.function_extra:
        raise ValueError("Task conversation tool calls must not carry extra provider fields")
    if not call.id or not call.name:
        raise ValueError("Tool call identifiers and names must be nonempty")
    if call.type != "function":
        raise ValueError(f"Unsupported tool call type: {call.type!r}")
    tool_call_arguments(call)


def _validate_message_shape(message: ChatMessage) -> None:
    if message.extra:
        raise ValueError("Task conversation messages must not carry extra provider fields")
    if message.role == "tool":
        if not message.tool_call_id or not isinstance(message.content, str) or message.tool_calls is not None:
            raise ValueError("Tool messages require tool_call_id and string content")
        return
    if message.role not in TEXT_MESSAGE_ROLES:
        raise ValueError("Conversation messages require a supported role")
    if message.tool_call_id is not None:
        raise ValueError("Only tool messages may declare tool_call_id")
    if message.tool_calls is not None:
        if message.role != "assistant" or not message.tool_calls:
            raise ValueError("Only assistant messages may declare a nonempty tool_calls batch")
        if message.content is not None and not isinstance(message.content, str):
            raise ValueError("Assistant tool-call content must be text or None")
        for call in message.tool_calls:
            validate_tool_call(call)
        return
    if not isinstance(message.content, str):
        raise ValueError("Conversation messages require string content")


def upgrade_legacy_context(context: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Convert a schema <=0.31 ``{"events": [...]}`` context into ``ChatMessage`` dicts."""
    events = context.get("events")
    if not isinstance(events, list):
        raise ValueError("Legacy context must declare an events list")
    messages: list[dict[str, Any]] = []
    for event in events:
        if not isinstance(event, Mapping):
            raise ValueError("Legacy context event must be an object")
        kind = event.get("type")
        if kind == "message":
            messages.append({"role": event["role"], "content": event["content"]})
        elif kind == "assistant_tool_calls":
            messages.append(
                {
                    "role": "assistant",
                    "content": event.get("content"),
                    "tool_calls": [
                        {
                            "id": call["call_id"],
                            "name": call["name"],
                            "type": "function",
                            "arguments": json.dumps(
                                call["arguments"], separators=(",", ":"), ensure_ascii=False, allow_nan=False
                            ),
                        }
                        for call in event["calls"]
                    ],
                }
            )
        elif kind == "tool_result":
            messages.append({"role": "tool", "tool_call_id": event["call_id"], "content": event["content"]})
        else:
            raise ValueError(f"Unsupported legacy context event: {kind!r}")
    return messages


def validate_history(messages: tuple[ChatMessage, ...]) -> None:
    """Require unique tool call IDs and matching results before the conversation continues."""
    pending: set[str] = set()
    seen: set[str] = set()
    for message in messages:
        _validate_message_shape(message)
        if message.role == "assistant" and message.tool_calls:
            if pending:
                raise ValueError("Historical calls require preceding results and a nonempty batch")
            for call in message.tool_calls:
                if call.id in seen:
                    raise ValueError("Historical call identifiers and names must be unique and nonempty")
                pending.add(call.id)
                seen.add(call.id)
        elif message.role == "tool":
            assert message.tool_call_id is not None
            if message.tool_call_id not in pending:
                raise ValueError("Historical tool result has no pending call")
            pending.remove(message.tool_call_id)
        elif pending:
            raise ValueError("Historical calls require results before the next message")
    if pending:
        raise ValueError("Historical calls require results before the final decision")


def validate_task_prefix(messages: tuple[ChatMessage, ...]) -> tuple[ChatMessage, ...]:
    """Validate a model-visible task prefix: nonempty history with nonempty text messages."""
    if not messages:
        raise ValueError("Conversation input requires messages")
    validate_history(messages)
    if any(message.reasoning_content is not None for message in messages):
        raise ValueError("Task context must not carry provider reasoning state")
    if any(is_text_message(message) and not str(message.content).strip() for message in messages):
        raise ValueError("Source conversation messages require nonempty content")
    return messages


def validate_submission_trace(messages: tuple[ChatMessage, ...]) -> tuple[ChatMessage, ...]:
    """Validate a conversation ending in an assistant submission, allowing empty model replies."""
    if len(messages) < 2:
        raise ValueError("Grading evidence requires a prefix and final assistant message")
    validate_history(messages[:-1])
    final = messages[-1]
    _validate_message_shape(final)
    if final.role != "assistant":
        raise ValueError("Grading evidence requires a final assistant message")
    if final.tool_calls:
        identifiers = [call.id for call in final.tool_calls]
        historical = {call.id for message in messages[:-1] if message.tool_calls for call in message.tool_calls}
        if len(set(identifiers)) != len(identifiers) or historical.intersection(identifiers):
            raise ValueError("Conversation call identifiers must be unique")
    return messages


class InlineFile(BaseModel):
    """File bytes encoded as canonical base64, including UTF-8 text files."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["inline_file"] = "inline_file"
    content_base64: str

    @field_validator("content_base64")
    @classmethod
    def validate_base64(cls, value: str) -> str:
        try:
            payload = base64.b64decode(value, validate=True)
        except (ValueError, binascii.Error) as error:
            raise ValueError("Invalid base64 resource content") from error
        if base64.b64encode(payload).decode("ascii") != value:
            raise ValueError("Base64 resource content must be canonical")
        return value


class TaskResource(BaseModel):
    """One inline regular file in a workspace or build context."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    source: InlineFile
    mode: str | None = Field(default=None, pattern=r"^[0-7]{3,4}$")
    mtime_ns: int | None = Field(default=None, strict=True)

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        validate_relative_file_path(value)
        return value


DOCKERFILE = "Dockerfile"
"""The path of a Docker build context's Dockerfile."""


class DockerBuildContext(BaseModel):
    """Unresolved Docker build inputs, preserved as data without executing the recipe.

    Paths are relative to the context root, including ``Dockerfile``. Retaining the
    recipe does not pin mutable base images or downloads made during a build.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    files: tuple[TaskResource, ...]

    @model_validator(mode="after")
    def validate_files(self) -> "DockerBuildContext":
        validate_relative_file_paths(resource.path for resource in self.files)
        if not any(resource.path == DOCKERFILE for resource in self.files):
            raise ValueError("A Docker build context requires Dockerfile")
        return self


class ResourceGroups(BaseModel):
    """Shared inputs and role-specific mounts, with independent private roots."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    all: tuple[TaskResource, ...] = ()
    worker: tuple[TaskResource, ...] = ()
    oracle: tuple[TaskResource, ...] = ()
    verifier: tuple[TaskResource, ...] = ()

    @model_validator(mode="after")
    def validate_destinations(self) -> "ResourceGroups":
        for resources in (self.worker, self.oracle, self.verifier):
            validate_relative_file_paths(resource.path for resource in self.all + resources)
        return self


class ProviderRequirement(BaseModel):
    """One versioned action interface and literal JSON initial state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_interface: str = Field(min_length=1)
    initial_state: JsonValue = Field(repr=False)

    @field_validator("initial_state")
    @classmethod
    def validate_initial_state(cls, value: JsonValue) -> JsonValue:
        json.dumps(value, allow_nan=False)
        return value


def validate_workspace_path(path: str) -> PurePosixPath:
    """Require an absolute POSIX workspace path interpreted by the runtime."""
    workspace = PurePosixPath(path)
    if not workspace.is_absolute():
        raise ValueError(f"Workspace path must be absolute: {path!r}")
    return workspace


SERVICE_NAME_PATTERN = r"^[a-z][a-z0-9_-]{0,62}$"


class EndpointRequirement(BaseModel):
    """A named TCP port a service listens on, addressed as ``<service>:<port>`` from its group."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    port: int = Field(gt=0, lt=65536)


class ReadinessRequirement(BaseModel):
    """A command repeated until it exits zero, after ``start_period`` and within ``timeout`` overall.

    ``command_timeout`` bounds one attempt; ``attempts`` bounds the failed attempts.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    argv: tuple[str, ...] = Field(min_length=1)
    command_timeout: float | None = Field(default=None, gt=0)
    timeout: float = Field(gt=0)
    interval: float = Field(gt=0)
    start_period: float = Field(default=0, ge=0)
    attempts: int | None = Field(default=None, gt=0)


class ServiceRequirement(BaseModel):
    """A sidecar container sharing the task's network and lifetime with the primary environment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=SERVICE_NAME_PATTERN)
    docker_image: str | None = Field(default=None, pattern=DOCKER_IMAGE_PATTERN)
    docker_build: DockerBuildContext | None = None
    working_directory: str | None = None
    environment_variables: dict[str, str] = Field(default_factory=dict)
    entrypoint: tuple[str, ...] | None = Field(default=None, min_length=1)
    command: tuple[str, ...] | None = Field(default=None, min_length=1)
    endpoints: tuple[EndpointRequirement, ...] = ()
    readiness: ReadinessRequirement | None = None

    @model_validator(mode="after")
    def validate_service(self) -> "ServiceRequirement":
        if (self.docker_image is None) == (self.docker_build is None):
            raise ValueError("A service requires exactly one of a pinned image or a build context")
        if self.working_directory is not None:
            validate_workspace_path(self.working_directory)
        if len({endpoint.name for endpoint in self.endpoints}) != len(self.endpoints):
            raise ValueError("Service endpoint names must be unique")
        return self


class EnvironmentRequirements(BaseModel):
    """Operations, initial workspace or unresolved recipe, and tool-provider contracts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    capabilities: tuple[str, ...] = ()
    command_semantics: CommandSemantics | None = None
    docker_image: str | None = Field(default=None, pattern=DOCKER_IMAGE_PATTERN)
    docker_build: DockerBuildContext | None = None
    working_directory: str | None = None
    setup_commands: tuple[str, ...] = ()
    environment_variables: dict[str, str] = Field(default_factory=dict)
    tool_providers: dict[str, ProviderRequirement] = Field(default_factory=dict)
    packages_lock: str | None = Field(default=None, min_length=1)
    package_spec: PackageSpec | None = None
    services: tuple[ServiceRequirement, ...] = ()
    readiness: ReadinessRequirement | None = None

    @model_validator(mode="after")
    def validate_environment(self) -> "EnvironmentRequirements":
        if (
            sum(
                value is not None
                for value in (self.docker_image, self.docker_build, self.packages_lock, self.package_spec)
            )
            > 1
        ):
            raise ValueError("Docker image, build context, packages lock and package spec are mutually exclusive")
        if any(value is not None for value in (self.docker_image, self.docker_build, self.packages_lock)):
            if self.command_semantics != CommandSemantics.LINUX_PROCESS:
                raise ValueError("Native environment dependencies require Linux process semantics")
        if self.package_spec is not None and self.command_semantics is None:
            raise ValueError("Package requirements need explicit command semantics")
        if any(not capability for capability in self.capabilities):
            raise ValueError("Capabilities must be nonempty names")
        if len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError("Capabilities must be unique")
        if any(not name for name in self.tool_providers):
            raise ValueError("Provider requirement names must be nonempty")
        if any(not command.strip() for command in self.setup_commands):
            raise ValueError("Setup commands must be nonempty")
        if self.working_directory is not None:
            validate_workspace_path(self.working_directory)
        if self.services:
            if self.docker_image is None and self.docker_build is None:
                raise ValueError("Services require a primary image or build context")
            if len({service.name for service in self.services}) != len(self.services):
                raise ValueError("Service names must be unique")
            ports = [endpoint.port for service in self.services for endpoint in service.endpoints]
            if len(set(ports)) != len(ports):
                raise ValueError("Services sharing a network must use distinct endpoint ports")
        return self


GRADER_ROOTS = ("/tests", "/logs/verifier")
"""Paths the grading machine reserves for grader files and verdicts."""


def normalized_absolute_path(value: str) -> str:
    """Require an absolute POSIX path without ``.``, ``..``, or repeated separators."""
    path = validate_workspace_path(value)
    if ".." in path.parts or path.as_posix() != value:
        raise ValueError(f"Path must be normalized: {value!r}")
    return value


def under_grader_root(path: str) -> bool:
    return any(PurePosixPath(path).is_relative_to(root) for root in GRADER_ROOTS)


def validate_output_paths(paths: tuple[str, ...]) -> None:
    """Require normalized output selections disjoint from private grading roots."""
    private_roots = (*GRADER_ROOTS, "/solution")
    for path in paths:
        root = PurePosixPath(normalized_absolute_path(path))
        if any(root.is_relative_to(private) or PurePosixPath(private).is_relative_to(root) for private in private_roots):
            raise ValueError(f"Output paths overlap private mounts: {path}")


def _absolute_file_path(value: str) -> str:
    if not PurePosixPath(value).is_absolute():
        raise ValueError(f"Grader paths must be absolute: {value!r}")
    validate_relative_file_path(value.removeprefix("/"))
    return value


class VerifierCommand(BaseModel):
    """A trusted command run as root on the agent's machine to collect inputs for a grading machine.

    ``timeout`` bounds the command in seconds, never beyond the grader's execution limit; ``None``
    bounds it by that limit alone.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    argv: tuple[str, ...] = Field(min_length=1)
    cwd: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    timeout: float | None = Field(default=None, gt=0)


class ArtifactKind(StrEnum):
    FILE = "file"
    DIRECTORY = "directory"
    AUTO = "auto"


class MissingArtifactPolicy(StrEnum):
    ERROR = "error"
    SKIP = "skip"


class VerifierArtifact(BaseModel):
    """An agent file or directory copied into the grading machine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str
    target: str
    kind: ArtifactKind
    exclude: tuple[str, ...] = ()
    missing: MissingArtifactPolicy = MissingArtifactPolicy.ERROR

    _validate_paths = field_validator("source", "target")(_absolute_file_path)


class StdoutReward(BaseModel):
    """The command exits zero and its last nonempty stdout line is one finite number.

    Earlier lines, such as library output, are ignored. The runtime retains only the first 16 KiB of
    stdout, so a grader keeps its output below that for its reward line to be read.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["stdout"] = "stdout"


class ExitCodeReward(BaseModel):
    """Score a test command as one on exit zero and zero on failure or command timeout.

    Machine and preparation failures remain infrastructure errors.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["exit_code"] = "exit_code"


class RewardFileFormat(StrEnum):
    """``JSON`` takes its detail from a ``detail`` object; ``JSON_METRICS`` from every other member, all numbers."""

    NUMBER = "number"
    JSON = "json"
    JSON_METRICS = "json_metrics"
    VERDICT_JSON = "verdict_json"


class RewardFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    format: RewardFileFormat
    key: str = "reward"

    _validate_path = field_validator("path")(_absolute_file_path)


class FileReward(BaseModel):
    """The first existing file supplies the score; a missing, empty, or invalid file is a grading failure.

    A JSON file's ``detail`` object, when present, becomes the grade detail. ``verdict_json``
    reads a Verifyit verdict, preserving unscored task and infrastructure failures.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["file"] = "file"
    files: tuple[RewardFile, ...] = Field(min_length=1)
    pass_above: float | None = Field(default=None, allow_inf_nan=False)


def _require_grader_environment(environment: EnvironmentRequirements) -> None:
    if all(
        selection is None
        for selection in (
            environment.docker_image,
            environment.packages_lock,
            environment.docker_build,
            environment.package_spec,
        )
    ):
        raise ValueError(
            "A grading environment requires a pinned image, package lock, package spec, or unresolved build context"
        )
    if environment.tool_providers:
        raise ValueError("A grading environment cannot declare tool providers")


class AgentMachine(BaseModel):
    """Grade in the task machine after the harness ends and its commands stop.

    The grader sees the machine as the agent left it, including files and state outside
    ``output_paths``, and runs under the task machine's network policy.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["agent_machine"] = "agent_machine"


class GraderMachine(BaseModel):
    """Grade in a fresh machine; agent state reaches it only through ``collect`` and ``artifacts``.

    ``collect`` commands run as root on the agent's machine before ``artifacts`` are copied from it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["grader_machine"] = "grader_machine"
    environment: EnvironmentRequirements
    collect: tuple[VerifierCommand, ...] = ()
    artifacts: tuple[VerifierArtifact, ...] = ()

    @model_validator(mode="after")
    def validate_placement(self) -> "GraderMachine":
        _require_grader_environment(self.environment)
        return self


GraderPlacement = Annotated[AgentMachine | GraderMachine, Field(discriminator="kind")]


def _require_finite_json(value: JsonValue) -> None:
    try:
        json.dumps(value, allow_nan=False)
    except ValueError as error:
        raise ValueError("Grader configuration numbers must be finite") from error


def verifyit_answer_file(spec: Spec) -> str | None:
    """The file a verifyit mode reads its answer from, or ``None`` for a workspace mode."""
    if isinstance(spec, StdioSpec | PytestSpec | JunitSpec | GotestSpec):
        return None
    if isinstance(spec, ScriptSpec):
        return DEFAULT_OUTPUT
    return spec.output


class VerifyitGrader(BaseModel):
    """A verifyit mode and its configuration table, without the ``mode`` key.

    Without a placement, verifyit grades the captured answer in process. With a placement,
    the verifyit command grades in that machine with verifier resources under ``/tests``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["verifyit"] = "verifyit"
    mode: str
    parameters: dict[str, JsonValue] = Field(repr=False)
    placement: GraderPlacement | None = None

    @model_validator(mode="after")
    def validate_grader(self) -> "VerifyitGrader":
        spec = verifyit_spec(self)
        if self.placement is not None:
            answer = verifyit_answer_file(spec)
            if answer is not None and under_grader_root(answer):
                raise ValueError("The answer file must lie outside /tests and /logs/verifier")
        return self


def verifyit_spec(grader: VerifyitGrader) -> Spec:
    """Build the verifyit specification; in-process modes also pass their mode's validation."""
    try:
        _require_finite_json(grader.parameters)
        if grader.mode == "judge":
            if "mode" in grader.parameters:
                raise ValueError("Verifier parameters must not override the mode")
            spec = spec_from_table({"mode": grader.mode, **grader.parameters})
            assert isinstance(spec, JudgeSpec)
            validate_judge_spec(spec)
            return spec
        if grader.placement is None:
            return candidate_spec(grader.mode, grader.parameters)
        if "mode" in grader.parameters:
            raise ValueError("Verifier parameters must not override the mode")
        return spec_from_table({"mode": grader.mode, **grader.parameters})
    except (ValueError, InvalidTask) as error:
        raise ValueError(f"Invalid {grader.mode!r} verifier parameters: {error}") from error


class ScriptGrader(BaseModel):
    """A command run in the machine ``placement`` selects; ``reward`` says how it scores.

    Before ``argv`` runs in ``cwd``, or in the machine's own working directory when ``cwd`` is ``None``
    (an image's ``WORKDIR``, for example), a grading machine collects its inputs from the agent's machine,
    verifier resources are installed under ``/tests``, the extracted answer is written to
    ``answer_path`` (``None`` when the agent's files are the result), and the conversation is
    written to ``conversation_path`` as JSON chat messages.

    ``judge`` declares a required service contract, staged as ``/tests/judge.toml``. The runtime
    supplies endpoint credentials only to the grading command's machine. ``empty_output`` permits scripts
    to grade blank plain-text submissions when the source requires per-item metrics for them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["script"] = "script"
    argv: tuple[str, ...] = Field(min_length=1)
    cwd: str | None = "/app"
    env: dict[str, str] = Field(default_factory=dict)
    placement: GraderPlacement
    answer_path: str | None = "/app/answer.txt"
    conversation_path: str = "/tests/conversation.json"
    reward: Annotated[StdoutReward | ExitCodeReward | FileReward, Field(discriminator="kind")] = StdoutReward()
    timeout: float = Field(default=600.0, gt=0)
    empty_output: EmptyOutputPolicy = EmptyOutputPolicy.ZERO
    judge: JudgeSpec | None = None

    @model_validator(mode="after")
    def validate_grader(self) -> "ScriptGrader":
        if self.judge is not None:
            try:
                validate_judge_spec(self.judge)
            except InvalidTask as error:
                raise ValueError(str(error)) from error
        if self.cwd is not None:
            normalized_absolute_path(self.cwd)
        normalized_absolute_path(self.conversation_path)
        if self.answer_path is not None:
            normalized_absolute_path(self.answer_path)
            if under_grader_root(self.answer_path):
                raise ValueError("The answer path must lie outside /tests and /logs/verifier")
            if self.answer_path == self.conversation_path:
                raise ValueError("The answer and conversation paths must differ")
        return self


class NoGrader(BaseModel):
    """A task without a runnable grader; ``contract`` keeps the source's grading terms."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["none"] = "none"
    reason: str = Field(min_length=1)
    contract: dict[str, JsonValue] = Field(default_factory=dict, repr=False)

    @model_validator(mode="after")
    def validate_grader(self) -> "NoGrader":
        _require_finite_json(self.contract)
        return self


Grader = Annotated[VerifyitGrader | ScriptGrader | NoGrader, Field(discriminator="kind")]


def grades_in_process(grader: Grader) -> bool:
    """Whether the grader scores the extracted answer without a grading machine."""
    return isinstance(grader, VerifyitGrader) and grader.placement is None and not grades_with_judge(grader)


def grader_environment(grader: Grader) -> EnvironmentRequirements | None:
    """The environment of the fresh machine that grades, or ``None`` when no fresh machine grades."""
    if isinstance(grader, VerifyitGrader | ScriptGrader) and isinstance(grader.placement, GraderMachine):
        return grader.placement.environment
    return None


def grades_with_judge(grader: Grader) -> bool:
    """Whether grading requires a judge service."""
    return judge_spec(grader) is not None


def judge_spec(grader: Grader) -> JudgeSpec | None:
    """The declared judge service contract, independent of the grader's execution location."""
    if isinstance(grader, ScriptGrader):
        return grader.judge
    if isinstance(grader, VerifyitGrader):
        verifier = verifyit_spec(grader)
        if isinstance(verifier, JudgeSpec):
            return verifier
    return None


def grader_workspace(grader: Grader) -> str | None:
    """The directory the grader treats as the agent's workspace; ``None`` is the machine's working directory."""
    if isinstance(grader, ScriptGrader):
        return grader.cwd
    if isinstance(grader, VerifyitGrader):
        spec = verifyit_spec(grader)
        if isinstance(spec, StdioSpec | PytestSpec | JunitSpec | GotestSpec | ScriptSpec):
            return spec.workspace
    return DEFAULT_WORKSPACE


@dataclass(frozen=True)
class TextSubmission:
    value: str


@dataclass(frozen=True)
class ActionSubmission:
    message: ChatMessage


@dataclass(frozen=True)
class JsonSubmission:
    value: JsonValue


@dataclass(frozen=True)
class StateSubmission:
    value: JsonValue


type Submission = TextSubmission | ActionSubmission | JsonSubmission | StateSubmission


class SubmissionFailure(ValueError):
    """The agent ended the interaction without a valid submission."""


@dataclass(frozen=True)
class GradingAttempt:
    """Captured trial evidence; state absence is distinct from captured JSON null."""

    conversation: tuple[ChatMessage, ...]
    files: Mapping[str, bytes] = field(default_factory=dict)
    state: StateSubmission | None = None
    stop_reason: str | None = None

    def __post_init__(self) -> None:
        validate_submission_trace(self.conversation)


JSON_VALUE = TypeAdapter(JsonValue, config=ConfigDict(strict=True, allow_inf_nan=False))


def decode_json_value(text: str) -> JsonValue:
    """Decode finite JSON evidence with unique object keys at every nesting level."""
    value = json.loads(text, object_pairs_hook=unique_object, parse_constant=_reject_json_constant)
    return JSON_VALUE.validate_python(value)


CONVERSATION_ANSWERS = frozenset({AnswerType.TEXT, AnswerType.NUMBER, AnswerType.JSON, AnswerType.NATIVE_ACTION})
"""Answer types the final assistant message carries, as opposed to files or state."""


def _text_answer(response: ChatMessage) -> str:
    if (
        response.role != "assistant"
        or response.tool_calls
        or not isinstance(response.content, str)
        or not response.content.strip()
    ):
        raise SubmissionFailure("Text submission requires nonempty assistant content without tool calls")
    return response.content


class BaseAnswerFormat(BaseModel, ABC):
    """How the final answer is requested from the model and extracted from its conversation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    submission_types: ClassVar[tuple[type[Submission], ...]]

    def supports(self, answer_type: AnswerType) -> bool:
        """Whether this format can carry the semantic result."""
        return answer_type in (AnswerType.TEXT, AnswerType.NUMBER)

    @abstractmethod
    def extract(self, attempt: GradingAttempt, answer_type: AnswerType) -> Submission:
        """Read the agent's submission for its answer type without access to expected values."""


class PlainText(BaseAnswerFormat):
    """The whole final assistant message."""

    kind: Literal["plain_text"] = "plain_text"
    instruction: str | None = Field(default=None, min_length=1)
    submission_types = (TextSubmission,)

    def extract(self, attempt: GradingAttempt, answer_type: AnswerType) -> TextSubmission:
        return TextSubmission(_text_answer(attempt.conversation[-1]))


class Boxed(BaseAnswerFormat):
    r"""The content of the last ``\boxed{...}`` in the final assistant message, else the whole message."""

    kind: Literal["boxed"] = "boxed"
    submission_types = (TextSubmission,)

    def extract(self, attempt: GradingAttempt, answer_type: AnswerType) -> TextSubmission:
        text = _text_answer(attempt.conversation[-1])
        boxed = extract_boxed(text)
        return TextSubmission(text if boxed is None else boxed)


ANSWER_CALL_NAME = "submit_answer"
ANSWER_FIELD = "answer"


class JsonAnswer(BaseAnswerFormat):
    """The string ``answer`` field of a JSON object, or a number for number tasks."""

    kind: Literal["json_answer"] = "json_answer"
    submission_types = (TextSubmission,)

    def extract(self, attempt: GradingAttempt, answer_type: AnswerType) -> TextSubmission:
        try:
            content = unwrap_enclosing_fence(_text_answer(attempt.conversation[-1]))
            value = decode_json_value(content)
        except ValueError as error:
            raise SubmissionFailure("JSON submission is malformed") from error
        answer = value.get(ANSWER_FIELD) if isinstance(value, dict) else None
        if answer_type == AnswerType.NUMBER and isinstance(answer, int | float) and not isinstance(answer, bool):
            # Preserve the JSON lexeme so binary float rounding cannot change exact numeric grading.
            literal_value = json.loads(content, parse_int=str, parse_float=str)
            assert isinstance(literal_value, dict)
            literal = literal_value[ANSWER_FIELD]
            assert isinstance(literal, str)
            return TextSubmission(literal)
        if not isinstance(answer, str) or not answer.strip():
            raise SubmissionFailure("JSON submission requires a nonempty string answer")
        return TextSubmission(answer)


class JsonValueAnswer(BaseAnswerFormat):
    """The complete final assistant message parsed as one JSON value."""

    kind: Literal["json_value"] = "json_value"
    submission_types = (JsonSubmission,)

    def supports(self, answer_type: AnswerType) -> bool:
        return answer_type == AnswerType.JSON

    def extract(self, attempt: GradingAttempt, answer_type: AnswerType) -> JsonSubmission:
        try:
            return JsonSubmission(decode_json_value(unwrap_enclosing_fence(_text_answer(attempt.conversation[-1]))))
        except ValueError as error:
            raise SubmissionFailure("JSON value submission is malformed") from error


class AnswerCall(BaseAnswerFormat):
    """The string ``answer`` argument of one ``submit_answer`` function call."""

    kind: Literal["answer_call"] = "answer_call"
    submission_types = (TextSubmission,)

    def extract(self, attempt: GradingAttempt, answer_type: AnswerType) -> TextSubmission:
        response = attempt.conversation[-1]
        if (
            response.role != "assistant"
            or not response.tool_calls
            or len(response.tool_calls) != 1
            or response.tool_calls[0].name != ANSWER_CALL_NAME
        ):
            raise SubmissionFailure(f"Answer call requires one {ANSWER_CALL_NAME} function call")
        arguments = tool_call_object_arguments(response.tool_calls[0])
        if (
            set(arguments) != {ANSWER_FIELD}
            or not isinstance(arguments[ANSWER_FIELD], str)
            or not arguments[ANSWER_FIELD].strip()
        ):
            raise SubmissionFailure("Answer call requires a nonempty string answer")
        return TextSubmission(arguments[ANSWER_FIELD])


NormalAnswerFormat = Annotated[
    PlainText | Boxed | JsonAnswer | JsonValueAnswer | AnswerCall, Field(discriminator="kind")
]


class FinalAction(BaseAnswerFormat):
    """The final assistant message itself: function calls to the task's final tools, or text."""

    kind: Literal["final_action"] = "final_action"
    submission_types = (ActionSubmission,)

    require_call: bool = False
    max_calls: int | None = Field(default=None, gt=0)
    normal_submission: NormalAnswerFormat | None = None

    @model_validator(mode="after")
    def validate_normal_submission(self) -> "FinalAction":
        if self.normal_submission is not None and (self.require_call or self.max_calls is not None):
            raise ValueError("Normal presentation owns answer constraints")
        return self

    def supports(self, answer_type: AnswerType) -> bool:
        if self.normal_submission is not None:
            return self.normal_submission.supports(answer_type)
        return answer_type == AnswerType.NATIVE_ACTION

    def validate_final_message(self, response: ChatMessage) -> ChatMessage:
        """Require the assistant's final message to honor the call contract."""
        if response.role != "assistant":
            raise SubmissionFailure("Final action requires an assistant message")
        if self.require_call and not response.tool_calls:
            raise SubmissionFailure("Final action requires a function call")
        if response.tool_calls and self.max_calls is not None and len(response.tool_calls) > self.max_calls:
            raise SubmissionFailure(f"Final action permits at most {self.max_calls} function calls")
        if response.tool_calls:
            for call in response.tool_calls:
                tool_call_object_arguments(call)
        return response

    def extract(self, attempt: GradingAttempt, answer_type: AnswerType) -> ActionSubmission:
        return ActionSubmission(self.validate_final_message(attempt.conversation[-1]))


AnswerFormat = Annotated[
    PlainText | Boxed | JsonAnswer | JsonValueAnswer | AnswerCall | FinalAction, Field(discriminator="kind")
]


class TaskSpec(BaseModel):
    """The complete semantic definition of one task, its grader, and its final result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    context: tuple[ChatMessage, ...]
    environment_requirements: EnvironmentRequirements
    final_tools: tuple[FunctionDefinition, ...] = ()
    interaction_tools: tuple[FunctionDefinition, ...] = ()
    tool_bindings: dict[str, ShellToolBinding] = Field(default_factory=dict)
    output_paths: tuple[str, ...] = ()
    answer_type: AnswerType
    answer_format: AnswerFormat
    grader: Grader
    reasoning_markup: ReasoningMarkupPolicy = ReasoningMarkupPolicy.GRADE
    source: Source
    schema_version: str = SCHEMA_VERSION
    resources: ResourceGroups = Field(default_factory=ResourceGroups)
    default_limits: ExecutionLimits | None = None
    default_resources: MachineResources | None = None
    tags: tuple[str, ...] = ()
    labels: dict[str, str] = Field(default_factory=dict)

    @field_validator("context")
    @classmethod
    def check_context(cls, value: tuple[ChatMessage, ...]) -> tuple[ChatMessage, ...]:
        return validate_task_prefix(value)

    @model_validator(mode="before")
    @classmethod
    def check_schema_version(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        version = data.get("schema_version", SCHEMA_VERSION)
        if version == PREVIOUS_SCHEMA_VERSION:
            context = data.get("context")
            upgraded_context = upgrade_legacy_context(context) if isinstance(context, Mapping) else context
            return {**data, "schema_version": SCHEMA_VERSION, "context": upgraded_context}
        if version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported TaskSpec schema: {version}")
        return data

    @model_validator(mode="after")
    def validate_specification(self) -> "TaskSpec":
        if not self.id:
            raise ValueError("A task id is required")
        if len({function.name for function in self.final_tools}) != len(self.final_tools):
            raise ValueError("Advertised function names must be unique")
        if self.answer_type == AnswerType.NATIVE_ACTION and not self.final_tools:
            raise ValueError("Native-action tasks require advertised functions")
        if self.answer_type in CONVERSATION_ANSWERS and not self.answer_format.supports(self.answer_type):
            raise ValueError(f"Answer format {self.answer_format.kind} cannot carry a {self.answer_type} answer")
        validate_output_paths(self.output_paths)
        if isinstance(self.grader, VerifyitGrader) and self.grader.placement is None:
            if self.answer_type == AnswerType.WORKSPACE_STATE:
                raise ValueError(f"A {self.answer_type} answer requires a grader placement")
            if self.answer_type == AnswerType.FILE and len(self.output_paths) != 1:
                raise ValueError("A file answer graded on the host requires exactly one output path")
        if isinstance(self.grader, VerifyitGrader) and self.grader.placement is not None:
            if self.answer_type in CONVERSATION_ANSWERS and verifyit_answer_file(verifyit_spec(self.grader)) is None:
                raise ValueError(f"Workspace verifier {self.grader.mode} cannot grade a {self.answer_type} answer")
        if isinstance(self.grader, ScriptGrader):
            if self.grader.answer_path is not None and self.answer_type not in CONVERSATION_ANSWERS:
                raise ValueError(f"A {self.answer_type} answer has no extracted answer to write")
            installed = {f"/tests/{resource.path}" for resource in self.resources.verifier}
            if self.grader.conversation_path in installed:
                raise ValueError("The conversation path collides with a verifier resource")
        return self


def task_subset(task: TaskSpec) -> str:
    """Return the reporting subset, using source provenance for unlabelled tasks."""
    return task.labels.get(SUBSET_LABEL) or task.source.dataset
