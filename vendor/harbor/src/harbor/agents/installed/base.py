import functools
import json
import logging
import re
import shlex
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal
from uuid import uuid4

from rigging.redaction import REDACTED_VALUE, redact_prefixed_secrets
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.utils.artifact_writer import write_required
from harbor.utils.env import (
    parse_bool_env_value,
    validate_task_environment,
)
from harbor.utils.templating import render_prompt_template

REQUIRED_MODEL_PRICE_FIELDS = frozenset(
    {"input_cost_per_token", "output_cost_per_token"}
)

COMMAND_ERROR_TAIL = 2000
COMMAND_REDACTION_CONTEXT = 8192
_LEADING_TOKEN_FRAGMENT_RE = re.compile(r"\A[A-Za-z0-9_.-]+")
_PRIVATE_KEY_BEGIN_RE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")
_PEM_END_RE = re.compile(r"-----END [A-Z ]*-----")


@dataclass(frozen=True)
class CommandFailureEvidence:
    return_code: int
    command: str
    stdout: str
    stderr: str


def _redact_diagnostic_text(
    text: str | None, *, protected_values: frozenset[str]
) -> str:
    """Redact protected values and prefixed secrets in command diagnostics."""
    value = text or ""
    for secret in protected_values:
        if secret:
            value = value.replace(secret, REDACTED_VALUE)
    return redact_prefixed_secrets(value)


def _command_output_tail(
    text: str | None,
    *,
    protected_values: frozenset[str],
    max_chars: int = COMMAND_ERROR_TAIL,
) -> str:
    """Redact with context before keeping the final diagnostic characters."""
    value = text or ""
    context = max(COMMAND_REDACTION_CONTEXT, max(map(len, protected_values), default=0))
    start = max(0, len(value) - max_chars - context)
    window = value[start:]
    if start:
        # Tokens and PEM blocks have no fixed maximum length. Suppress a
        # fragment whose opening prefix lies before the bounded regex window,
        # but only for a still-open private-key block, the only kind the
        # redactor removes. Other BEGIN headers (certificates, PGP signed
        # messages) are ordinary log text and must not blank the tail.
        begin = value.rfind("-----BEGIN ", 0, start)
        if (
            begin != -1
            and _PRIVATE_KEY_BEGIN_RE.match(value, begin) is not None
            and begin > value.rfind("-----END ", 0, start)
        ):
            end = _PEM_END_RE.search(window)
            window = REDACTED_VALUE + (window[end.end():] if end else "")
        else:
            window = _LEADING_TOKEN_FRAGMENT_RE.sub(REDACTED_VALUE, window, count=1)
    return _redact_diagnostic_text(window, protected_values=protected_values)[-max_chars:]


def _render_failure_evidence(
    return_code: int,
    command: str,
    stdout: str | None,
    stderr: str | None,
    redact: Callable[[str], str],
) -> str:
    """Return JSON containing redacted command-failure evidence."""
    evidence = CommandFailureEvidence(
        return_code=return_code,
        command=command,
        stdout=redact(stdout or ""),
        stderr=redact(stderr or ""),
    )
    return json.dumps(asdict(evidence))


SERVER_TIMEOUT_GRACE = 15.0
SERVER_TIMEOUT_KILL_DELAY = 5.0


def sandbox_deadline_command(command: str, timeout: float | None) -> str:
    """Bound a complete shell command before the caller's remaining deadline."""
    if timeout is None:
        return command
    if timeout <= 0:
        raise ValueError("Sandbox command deadline must be positive")
    term_after = timeout - min(SERVER_TIMEOUT_GRACE, timeout / 2)
    kill_after = min(SERVER_TIMEOUT_KILL_DELAY, timeout / 4)
    # Keep the supervisor alive on TERM so timeout's later KILL reaches
    # descendants that ignore TERM. A caught trap resets in external children.
    supervised = f"trap ':' TERM; {command}"
    return (
        f"timeout -k {kill_after:g} -s TERM {term_after:g} "
        f"bash -o pipefail -c {shlex.quote(supervised)}"
    )


class NonZeroAgentExitCodeError(RuntimeError):
    """Raised when the agent process exits with a non-zero exit code."""

    def __init__(
        self,
        message: str,
        *,
        result: ExecResult | None = None,
    ) -> None:
        super().__init__(message)
        self.result = result


class ModelAuthenticationError(NonZeroAgentExitCodeError):
    """The installed agent could not authenticate to its model endpoint.

    This remains a subtype of :class:`NonZeroAgentExitCodeError` so installed
    agent failures still follow the normal agent-phase cleanup and verifier
    path, while preserving an actionable error type in trial results.
    """

    pass


class AgentKilledBySignalError(NonZeroAgentExitCodeError):
    """Raised when an agent command exits with the shell's signal status."""

    def __init__(
        self,
        message: str,
        *,
        signal_number: int | None = None,
        result: ExecResult | None = None,
    ) -> None:
        super().__init__(message, result=result)
        self.signal_number = signal_number


_F = Any  # Use Any to keep the decorator signature-transparent to type checkers


def with_prompt_template(fn: _F) -> _F:
    """Decorator for ``run()`` that applies prompt-template rendering.

    Usage::

        @with_prompt_template
        async def run(self, instruction, environment, context):
            # instruction is already rendered through the prompt template
            ...
    """

    @functools.wraps(fn)
    async def wrapper(
        self: BaseInstalledAgent, instruction: str, *args: Any, **kwargs: Any
    ) -> None:
        instruction = self.render_instruction(instruction)
        return await fn(self, instruction, *args, **kwargs)

    return wrapper


@dataclass
class CliFlag:
    """Declarative CLI flag that maps a kwarg to a command-line flag."""

    kwarg: str
    cli: str
    type: Literal["str", "int", "bool", "enum"] = "str"
    choices: list[str] | None = None
    default: Any = None
    env_fallback: str | None = None
    format: str | None = None


@dataclass
class EnvVar:
    """Declarative env var that maps a kwarg to an environment variable."""

    kwarg: str
    env: str
    type: Literal["str", "int", "bool", "enum"] = "str"
    choices: list[str] | None = None
    default: Any = None
    env_fallback: str | None = None
    bool_true: str = "true"
    bool_false: str = "false"


def _coerce_value(
    value: Any,
    type: Literal["str", "int", "bool", "enum"],
    choices: list[str] | None,
    kwarg_name: str,
) -> Any:
    """Coerce a value to the specified type, raising ValueError on failure."""
    match type:
        case "str":
            if isinstance(value, bool):
                raise ValueError(
                    f"Invalid value for '{kwarg_name}': expected str, got bool"
                )
            if isinstance(value, (int, float)):
                return str(value)
            if not isinstance(value, str):
                raise ValueError(
                    f"Invalid value for '{kwarg_name}': expected str, got {value.__class__.__name__}"
                )
            return value

        case "int":
            if isinstance(value, bool):
                raise ValueError(
                    f"Invalid value for '{kwarg_name}': expected int, got bool"
                )
            if isinstance(value, int):
                return value
            if isinstance(value, float):
                if value != int(value):
                    raise ValueError(
                        f"Invalid value for '{kwarg_name}': float {value} is not an integer"
                    )
                return int(value)
            if isinstance(value, str):
                try:
                    return int(value)
                except ValueError:
                    raise ValueError(
                        f"Invalid value for '{kwarg_name}': cannot parse '{value}' as int"
                    )
            raise ValueError(
                f"Invalid value for '{kwarg_name}': expected int, got {value.__class__.__name__}"
            )

        case "bool":
            return parse_bool_env_value(value, name=kwarg_name)

        case "enum":
            if not isinstance(value, str):
                raise ValueError(
                    f"Invalid value for '{kwarg_name}': expected str for enum, got {value.__class__.__name__}"
                )
            normalized = value.strip().lower()
            if choices and normalized not in choices:
                raise ValueError(
                    f"Invalid value for '{kwarg_name}': '{value}'. "
                    f"Valid values: {', '.join(sorted(choices))}"
                )
            return normalized

        case _:
            raise ValueError(f"Unknown type '{type}' for kwarg '{kwarg_name}'")


class BaseInstalledAgent(BaseAgent, ABC):
    """
    An interface for agents that are installed and run in the environment.
    """

    CLI_FLAGS: ClassVar[list[CliFlag]] = []
    ENV_VARS: ClassVar[list[EnvVar]] = []
    # Capture-enabled agents publish this before setup so serving can route the first request.
    rollout_correlation_id: str | None = None

    def __init__(
        self,
        logs_dir: Path,
        prompt_template_path: Path | str | None = None,
        version: str | None = None,
        extra_env: dict[str, str] | None = None,
        protected_values: frozenset[str] = frozenset(),
        *args,
        **kwargs,
    ):
        # Auto-extract kwargs matching CLI_FLAGS and ENV_VARS descriptors
        self._flag_kwargs: dict[str, Any] = {}
        for descriptor in [*self.CLI_FLAGS, *self.ENV_VARS]:
            if descriptor.kwarg in kwargs:
                self._flag_kwargs[descriptor.kwarg] = kwargs.pop(descriptor.kwarg)

        self._extra_env: dict[str, str] = dict(extra_env) if extra_env else {}
        validate_task_environment(self._extra_env, protected_values=protected_values)

        super().__init__(
            logs_dir,
            *args,
            extra_env=self._extra_env,
            protected_values=protected_values,
            **kwargs,
        )

        # Resolve and validate all descriptor values eagerly
        self._resolved_flags = self._resolve_flag_values()
        self._resolved_env_vars = self._resolve_env_values()

        self._prompt_template_path = (
            Path(prompt_template_path) if prompt_template_path else None
        )
        self._version = version

    def _resolve_raw_value(
        self,
        descriptor: CliFlag | EnvVar,
    ) -> Any:
        """Resolve descriptors from explicit agent inputs."""
        if descriptor.kwarg in self._flag_kwargs:
            return self._flag_kwargs[descriptor.kwarg]
        if descriptor.env_fallback:
            granted = self._get_env(descriptor.env_fallback)
            if granted is not None:
                return granted
        return descriptor.default

    def _resolve_flag_values(self) -> dict[str, Any]:
        """Resolve all CLI_FLAGS to their final coerced values (non-None only)."""
        resolved: dict[str, Any] = {}
        for flag in self.CLI_FLAGS:
            raw = self._resolve_raw_value(flag)
            if raw is None:
                continue
            resolved[flag.kwarg] = _coerce_value(
                raw, flag.type, flag.choices, flag.kwarg
            )
        return resolved

    def build_cli_flags(self) -> str:
        """Build the CLI flags string from CLI_FLAGS descriptors.

        Returns a string like '--max-turns 5 --effort high' ready to insert into a command.
        """
        parts: list[str] = []
        for flag in self.CLI_FLAGS:
            value = self._resolved_flags.get(flag.kwarg)
            if value is None:
                continue
            if flag.format is not None:
                parts.append(flag.format.format(value=value))
            elif flag.type == "bool":
                if value:
                    parts.append(flag.cli)
            else:
                parts.append(f"{flag.cli} {value}")
        return " ".join(parts)

    def _resolve_env_values(self) -> dict[str, str]:
        """Resolve all ENV_VARS to their final {env_name: string_value} dict (non-None only)."""
        resolved: dict[str, str] = {}
        for env_var in self.ENV_VARS:
            raw = self._resolve_raw_value(env_var)
            if raw is None:
                continue
            coerced = _coerce_value(raw, env_var.type, env_var.choices, env_var.kwarg)
            if env_var.type == "bool":
                resolved[env_var.env] = (
                    env_var.bool_true if coerced else env_var.bool_false
                )
            else:
                resolved[env_var.env] = str(coerced)
        return resolved

    def resolve_env_vars(self) -> dict[str, str]:
        """Public access to resolved env vars dict."""
        return dict(self._resolved_env_vars)

    def _get_env(self, key: str) -> str | None:
        """Get a task capability, allowing an explicit agent override."""
        value = self._extra_env.get(key)
        if value is not None:
            validate_task_environment(
                {key: value}, protected_values=self._protected_values
            )
        return value

    def _has_env(self, key: str) -> bool:
        return self._get_env(key) is not None

    def _get_env_prefixed(self, prefix: str) -> dict[str, str]:
        """Get granted task variables with a prefix, applying agent overrides."""
        result: dict[str, str] = {}
        for key, value in self._extra_env.items():
            if key.startswith(prefix):
                validate_task_environment(
                    {key: value}, protected_values=self._protected_values
                )
                result[key[len(prefix) :]] = value
        return result

    def version(self) -> str | None:
        return self._version

    def get_version_command(self) -> str | None:
        """Return a shell command that prints the agent version to stdout.
        Override in subclasses to enable auto-detection after setup."""
        return None

    def parse_version(self, stdout: str) -> str:
        """Parse the output of get_version_command into a version string.
        Override in subclasses if the command output needs parsing."""
        return stdout.strip()

    async def _exec(
        self,
        environment: BaseEnvironment,
        command: str,
        user: str | int | None = None,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout_sec: int | None = None,
    ) -> Any:
        """Execute a command with logging, _extra_env merging, and error handling.

        Returns the ExecResult on success, raises RuntimeError on failure.
        """
        merged_env = env
        if self._extra_env:
            merged_env = dict(env) if env else {}
            merged_env.update(self._extra_env)
        validate_task_environment(
            merged_env or {}, protected_values=self._protected_values
        )
        redact_diagnostic = functools.partial(
            _redact_diagnostic_text, protected_values=self._protected_values
        )

        if self.logger.isEnabledFor(logging.DEBUG):
            self.logger.debug(
                "Running command: %s",
                redact_diagnostic(command),
                extra={
                    "user": str(user),
                    "env_keys": sorted(merged_env or {}),
                },
            )

        result = await environment.exec(
            command=f"set -o pipefail; {command}",
            user=user,
            env=merged_env,
            cwd=cwd,
            timeout_sec=timeout_sec,
        )
        if result.return_code != 0:
            await self._raise_command_failure_error(
                command=command, result=result, redact_diagnostic=redact_diagnostic
            )

        if self.logger.isEnabledFor(logging.DEBUG):
            self.logger.debug(
                "Command outputs captured",
                extra={
                    "stdout": _command_output_tail(
                        result.stdout, protected_values=self._protected_values
                    ),
                    "stderr": _command_output_tail(
                        result.stderr, protected_values=self._protected_values
                    ),
                },
            )
        return result

    async def _raise_command_failure_error(
        self,
        *,
        command: str,
        result: ExecResult,
        redact_diagnostic: Callable[[str | None], str],
    ) -> None:
        """Publish redacted evidence and chain write failures under the command error."""
        redacted_command = redact_diagnostic(command)
        redacted_tail = _command_output_tail(
            result.stdout, protected_values=self._protected_values
        )
        redacted_err_tail = _command_output_tail(
            result.stderr, protected_values=self._protected_values
        )
        failure_path = self.logs_dir / "command-failures" / f"{uuid4().hex}.json"
        evidence_error: Exception | None = None
        try:
            await write_required(
                failure_path,
                functools.partial(
                    _render_failure_evidence,
                    result.return_code,
                    redacted_command,
                    result.stdout,
                    result.stderr,
                    redact_diagnostic,
                ),
                description="redacted installed-agent command failure",
            )
        except Exception as error:
            evidence_error = error
        if self.logger.isEnabledFor(logging.DEBUG):
            self.logger.debug(
                "Command failed",
                extra={
                    "return_code": result.return_code,
                    "stdout": redacted_tail,
                    "stderr": redacted_err_tail,
                },
            )
        # Multi-step trials move the agent logs into the step directory.
        failure_relpath = failure_path.relative_to(self.logs_dir).as_posix()
        message = (
            f"Command failed (exit {result.return_code}): {redacted_command}\n"
            f"stdout tail: {redacted_tail}\n"
            f"stderr tail: {redacted_err_tail}\n"
            f"Full redacted output: {failure_relpath}"
        )
        if evidence_error is not None:
            message += f"\nEvidence publication failed: {redact_diagnostic(str(evidence_error))}"
        # A return code of 128 + N (N in 1..64) is the shell's convention for
        # "terminated by signal N" — distinct from an ordinary non-zero exit.
        # Classify it so a signal kill (e.g. the agent's own kill -HUP hitting
        # its process group -> exit 129; an OOM -> exit 137) is not dropped as
        # a generic non-zero exit.
        if 128 < result.return_code <= 128 + 64:
            raise AgentKilledBySignalError(
                message,
                signal_number=result.return_code - 128,
                result=result,
            ) from evidence_error
        raise NonZeroAgentExitCodeError(message, result=result) from evidence_error

    async def exec_as_root(
        self,
        environment: BaseEnvironment,
        command: str,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout_sec: int | None = None,
    ) -> Any:
        """Execute a command as root (for system packages, symlinks, etc.)."""
        return await self._exec(
            environment, command, user="root", env=env, cwd=cwd, timeout_sec=timeout_sec
        )

    async def exec_as_agent(
        self,
        environment: BaseEnvironment,
        command: str,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout_sec: int | None = None,
    ) -> Any:
        """Execute a command as the default agent user."""
        return await self._exec(
            environment, command, env=env, cwd=cwd, timeout_sec=timeout_sec
        )

    def render_instruction(self, instruction: str) -> str:
        """Render the instruction through the prompt template, if configured."""
        if self._prompt_template_path:
            return render_prompt_template(self._prompt_template_path, instruction)
        return instruction

    @abstractmethod
    async def install(self, environment: BaseEnvironment) -> None:
        """Install the agent in the environment.

        Use ``exec_as_root`` for system packages and ``exec_as_agent``
        for user-level installs.
        """
        pass

    async def setup(self, environment: BaseEnvironment) -> None:
        await environment.exec(command="mkdir -p /installed-agent", user="root")

        setup_dir = self.logs_dir / "setup"
        setup_dir.mkdir(parents=True, exist_ok=True)

        try:
            await self.install(environment)
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Agent install failed: {exc}") from exc

        if self._version is None:
            version_cmd = self.get_version_command()
            if version_cmd:
                try:
                    version_result = await environment.exec(command=version_cmd)
                    if version_result.return_code == 0 and version_result.stdout:
                        self._version = self.parse_version(version_result.stdout)
                except Exception:
                    pass  # Version detection is best-effort
