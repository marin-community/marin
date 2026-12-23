"""Tool calls that vLLM's own Hermes parser loses to text in the model's thinking."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")

from vllm.tool_parsers import ToolParserManager

import skyrl_train.inference_engines.vllm.tool_parsers  # noqa: F401

DRAFT = '<tool_call>\n{"name": "shell", "arguments": {"command": "which radare2"}}7872432'


def call(command: str) -> str:
    return f'<tool_call>\n{json.dumps({"name": "shell", "arguments": {"command": command}})}\n</tool_call>'


@pytest.mark.parametrize(
    ("reply", "commands"),
    [
        (f"<|start_think|>Try {DRAFT}<|end_think|>{call('ls')}<|eot_id|>", ["ls"]),
        (f"<|start_think|>Plan.<|end_think|>{DRAFT}<|end_think|>{call('ls')}", ["ls"]),
        (f"<|start_think|>Maybe {call('rm x')}<|end_think|>{call('ls')}", ["ls"]),
        (f"<thinking>Maybe {call('rm x')}</thinking>{call('ls')}", ["ls"]),
        (f"<|start_think|>Never closed. {call('ls')}", ["ls"]),
        (f"{call('ls')}{call('pwd')}", ["ls", "pwd"]),
        (f"<|start_think|>Plan.<|end_think|>{DRAFT}", []),
        ("<|start_think|>Plan.<|end_think|>Done.", []),
    ],
)
def test_calls_come_from_the_text_after_the_thinking(reply, commands):
    tokenizer = SimpleNamespace(get_vocab=lambda: {}, encode=lambda text, **_: [0], decode=lambda ids: "")
    parser = ToolParserManager.get_tool_parser("hermes_after_thinking")(tokenizer)

    extracted = parser.extract_tool_calls(reply, request=None)

    assert [json.loads(tool.function.arguments)["command"] for tool in extracted.tool_calls] == commands
    # The client and the archive still see the thinking that came before the calls.
    content = extracted.content or ""
    assert reply.startswith(content)
    for end in ("<|end_think|>", "</thinking>"):
        assert (end in content) == (end in reply)
