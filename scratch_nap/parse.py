"""Extract the predicted bash command from a model reply (scratch, next-action probe).

Completion format: the reply starts after a prefilled ``$ `` and runs until the ``### Output`` stop, so the command is
the reply text. Chat format (Marin SFT template): the first ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``
block; returns (tool name, command) or (None, None) if none parses.
"""

import json
import re

_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TOOL_CALL_OPEN = re.compile(r"<tool_call>\s*(\{.*)", re.DOTALL)


def completion_command(reply: str) -> str:
    return reply.split("\n### Output")[0].rstrip("\n")


def chat_call(reply: str) -> tuple[str | None, str | None]:
    match = _TOOL_CALL.search(reply) or _TOOL_CALL_OPEN.search(reply)
    if match is None:
        return None, None
    raw = match.group(1)
    for candidate in (raw, raw.rsplit("}", 1)[0] + "}" if "}" in raw else raw):
        try:
            call = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(call, dict):
            continue
        arguments = call.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {"command": arguments}
        command = arguments.get("command") if isinstance(arguments, dict) else None
        return call.get("name"), command if isinstance(command, str) else None
    return None, None
