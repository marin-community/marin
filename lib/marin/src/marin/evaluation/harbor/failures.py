# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Classify transport failures preserved in Harbor's agent process diagnostics."""

import re

from rigging.task_errors import API_CONNECTION_ERROR

NONZERO_AGENT_EXIT_CODE_ERROR = "NonZeroAgentExitCodeError"

_COMMAND_FAILURE_PREFIX = "Command failed (exit "
_COMMAND_OUTPUT = re.compile(
    r".*\nstdout(?P<tail> tail|): (?P<stdout>.*?)\nstderr(?P=tail): (?P<stderr>.*)",
    re.DOTALL,
)
_TRANSPORT_FAILURE = re.compile(
    r"\b(?:500 Internal Server Error|502 Bad Gateway|503 Service Unavailable|504 Gateway Timeout)\b"
    r"|\b(?:HTTP status|status code)\s*[:=]?\s*(?:500|502|503|504)\b"
    r"|\b(?:APIConnectionError|APITimeoutError|ConnectError|ConnectTimeout|"
    r"ConnectionError|ReadError|ReadTimeout|RemoteProtocolError):",
    re.IGNORECASE,
)


def _agent_diagnostics(message: str) -> tuple[str, ...]:
    if not message.startswith(_COMMAND_FAILURE_PREFIX):
        return (message,)
    # The command can contain multiline instructions. Match the output fields from the end.
    output = _COMMAND_OUTPUT.fullmatch(message)
    if output is None:
        return ()
    stderr = output["stderr"]
    if output["tail"]:
        stderr = stderr.rsplit("\nFull redacted output: ", 1)[0]
    return output["stdout"], stderr


def harbor_exception_type(exception_type: str | None, message: str | None) -> str | None:
    """Recover typed transport failures from generic agent subprocess exits."""
    if (
        exception_type == NONZERO_AGENT_EXIT_CODE_ERROR
        and message
        and any(_TRANSPORT_FAILURE.search(output) for output in _agent_diagnostics(message))
    ):
        return API_CONNECTION_ERROR
    return exception_type
