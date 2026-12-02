# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rendered tasks retain exact prefills and content-sensitive grading."""

import pytest
from rolloutengine.models import ModelTurn, TaskRolloutSpec
from skyrl_gym.closure_task import ClosureReplaySession
from skyrl_train.dataset.tasks import TASK_ROLLOUT_COLUMN
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from experiments.post_training.structure_closure.render import rendered_case
from experiments.post_training.structure_closure.selection import selection_record


@pytest.fixture
def tokenizer():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({char: index for index, char in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    result = PreTrainedTokenizerFast(tokenizer_object=backend)
    result.chat_template = (
        "{% for m in messages %}{{ m.role ~ ': ' ~ m.content }}"
        "{% if not loop.last %}{{ '\n' }}{% endif %}{% endfor %}"
    )
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prefix,reference,continuation",
    [
        ('{"a":[1', '{"a":[1,2]}', ",2]}"),
        ('{"a":1 ', '{"a":1 }', "}"),
        ("<|start_think|>known", "<|start_think|>known<|end_think|>", "<|end_think|>"),
        ('<tool_call>{"name":"f","arguments":{}', '<tool_call>{"name":"f","arguments":{}}</tool_call>', "}</tool_call>"),
    ],
)
async def test_rendered_task_replays_new_tokens_and_grades_content(tokenizer, prefix, reference, continuation):
    format_name = (
        "reasoning" if prefix.startswith("<|start_think|>") else "tool" if prefix.startswith("<tool_call>") else "json"
    )
    row = {
        "case_id": "source-case",
        "task_id": "bfcl-source",
        "split": "train",
        "family": format_name,
        "control": "continue_required",
        "format": format_name,
        "instruction": "Complete the structure.",
        "prefix": prefix,
        "expected": reference,
        "prompt_token_ids": [999_999],
        "target_token_ids": [999_999],
    }
    document = rendered_case(row, tokenizer)
    task = TaskRolloutSpec.model_validate_json(document[TASK_ROLLOUT_COLUMN])
    record = selection_record(document)
    assert record["task_spec"] == task.task.model_dump_json()
    session = ClosureReplaySession(task, None)
    prompt = await session.prepare()
    assert tokenizer.decode(prompt.token_ids, skip_special_tokens=False).endswith(prefix)
    assert 999_999 not in prompt.token_ids
    assert task.task_machine is None and task.verifier_machine is None
    turn = ModelTurn(
        message={"role": "assistant", "content": continuation},
        prompt_token_ids=tuple(prompt.token_ids),
        response_token_ids=tuple(tokenizer.encode(continuation)),
        logprobs=None,
        stop_reason="stop",
        text=continuation,
    )
    transition = await session.advance(turn)
    assert transition.reward == 1.0
    assert transition.grade.diagnostics["closure"]["expected"] == reference
    assert document["source_task_id"] == "bfcl-source"
    wrong = ModelTurn(
        message={"role": "assistant", "content": "WRONG"},
        prompt_token_ids=tuple(prompt.token_ids),
        response_token_ids=tuple(tokenizer.encode("WRONG")),
        logprobs=None,
        stop_reason="stop",
        text="WRONG",
    )
    assert (await session.advance(wrong)).reward == 0.0
