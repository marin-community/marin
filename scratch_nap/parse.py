"""Extract the predicted bash command from a model reply (scratch, next-action probe).

Completion format: the reply starts after a prefilled ``$ `` and runs until the ``### Output`` stop, so the command is
the reply text. Chat format (Marin SFT template, hermes tool calls): the first JSON object with a "name" key. The
server decodes with skip_special_tokens, and ``<tool_call>``/``</tool_call>`` are special tokens in the Marin
tokenizer, so the tags are usually absent from the returned text; the object is found either way.
Returns (tool name, command), or (None, None) if no call parses.
"""

import json

_DECODER = json.JSONDecoder()


def completion_command(reply: str) -> str:
    return reply.split("\n### Output")[0].strip("\n")


def chat_call(reply: str) -> tuple[str | None, str | None]:
    start = reply.find('{"name"')
    while start != -1:
        try:
            call, _ = _DECODER.raw_decode(reply, start)
        except json.JSONDecodeError:
            start = reply.find('{"name"', start + 1)
            continue
        arguments = call.get("arguments") if isinstance(call, dict) else None
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {"command": arguments}
        command = arguments.get("command") if isinstance(arguments, dict) else None
        return call.get("name"), command if isinstance(command, str) else None
    return None, None
