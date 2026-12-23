"""Tool calls that vLLM's own Hermes parser loses to text in the model's thinking."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

pytest.importorskip("vllm")

from vllm.tool_parsers import ToolParserManager

import skyrl_train.inference_engines.vllm.tool_parsers  # noqa: F401
from skyrl_train.inference_engines.base import InferenceEngineInput
from skyrl_train.trajectory_runners.model_clients import UNPARSED_TOOL_CALLS_KEY, DirectModelClient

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
<<<<<<< HEAD
    assert ("<|end_think|>" in content) == ("<|end_think|>" in reply)


@pytest.mark.parametrize(
    ("reply", "unparsed"),
    [
        ("<|start_think|>draft <tool_call>oops<|end_think|>Done.", False),
        ("<thinking>draft <tool_call>oops</thinking>Done.", False),
        (f"<|start_think|>Plan.<|end_think|>{DRAFT}", True),
        (f"<|start_think|>Never closed. {DRAFT}", True),
        (f"<|start_think|>Try {DRAFT}<|end_think|>{call('ls')}", False),
    ],
)
def test_the_client_reports_a_call_that_the_parser_should_have_read(reply, unparsed):
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0, reply: 1, "<|eot_id|>": 2}, unk_token="[UNK]")),
        unk_token="[UNK]",
        eos_token="<|eot_id|>",
    )

    class InferenceClient:
        async def tokenize(self, request):
            return {"tokens": [0]}

        async def chat_completion(self, request):
            parser = ToolParserManager.get_tool_parser("hermes_after_thinking")(tokenizer)
            parsed = parser.extract_tool_calls(reply, request=None)
            message = {
                "role": "assistant",
                "content": parsed.content,
                "tool_calls": [tool.model_dump() for tool in parsed.tool_calls],
            }
            return {"choices": [{"message": message, "token_ids": [1, 2], "finish_reason": "stop"}]}

    inference = InferenceClient()
    inference.tokenizer = tokenizer
    request = InferenceEngineInput(
        prompts=[[{"role": "user", "content": "go"}]], chat_completion_params=[{}], sampling_params={}
    )
    output = asyncio.run(DirectModelClient(inference).generate(request))

    assert output.get(UNPARSED_TOOL_CALLS_KEY, [False]) == [unparsed]
||||||| 4f9705a433
    assert ("<|end_think|>" in content) == ("<|end_think|>" in reply)
=======
    for end in ("<|end_think|>", "</thinking>"):
        assert (end in content) == (end in reply)
>>>>>>> task/1083-tool-calls-after-thinking
