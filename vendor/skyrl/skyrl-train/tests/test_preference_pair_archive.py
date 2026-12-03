# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from finestore.rl.preference_pairs import iter_preference_pairs
from finestore.rl.run_records import run_records_root
from omegaconf import OmegaConf
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from skyrl_train.dataset.preference_pairs import PreferencePairFormat
from skyrl_train.rollouts.buffer import RolloutLease, RolloutTask
from skyrl_train.task_inputs import PreferenceInput, TrajectoryMetadata
from skyrl_train.trajectory_runners.preference_pairs import PreferencePairTrajectoryRunner
from skyrl_train.trajectory_runners.trajectory_processing import prepare_trajectory_request


@pytest.mark.asyncio
@pytest.mark.parametrize("data_format", list(PreferencePairFormat))
async def test_static_dpo_archives_both_training_branches_in_fine_store(tmp_path, data_format):
    backend = Tokenizer(
        models.WordLevel({"[UNK]": 0, "question": 1, "chosen": 2, "rejected": 3, "tool": 4}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        chat_template="{{ messages[0].content }}",
    )
    if data_format is PreferencePairFormat.TEXT:
        prompt = [{"role": "user", "content": "question"}]
        preference = {"chosen": "chosen", "rejected": "rejected"}
        chosen_ids, chosen_mask = [2], [1]
    else:
        prompt = [1]
        preference = {
            "chosen_input_ids": [1, 2, 4, 2],
            "chosen_assistant_masks": [0, 1, 0, 1],
            "rejected_input_ids": [1, 3],
            "rejected_assistant_masks": [0, 1],
        }
        chosen_ids, chosen_mask = [2, 4, 2], [1, 0, 1]
    inputs = PreferenceInput(prompt, preference, TrajectoryMetadata("row-7", "preference_pair", "fixture"))
    row = {"uid": inputs.metadata.uid, "input": inputs}
    request, _ = prepare_trajectory_request([row], 2, {}, "train", 11)
    task = RolloutTask(RolloutLease("pair-lease", 11, 12), row, request)

    class Buffer:
        async def write_rollout(self, lease, group):
            self.batch = group.trajectory_batch

    records_uri = run_records_root(str(tmp_path))
    runner = PreferencePairTrajectoryRunner(
        tokenizer,
        data_format=data_format,
        max_generate_length=4,
        max_input_length=4,
        generator_config=OmegaConf.create(),
        records_uri=records_uri,
        attempt_id="attempt",
        dump_preference_pairs=True,
    )
    writer = Buffer()
    await runner.startup()
    try:
        await runner.run_task(task, writer)
    finally:
        await runner.shutdown()

    (pair,) = iter_preference_pairs(records_uri, attempt_id="attempt")
    assert (pair.phase, pair.step, pair.dataset_uid, pair.data_source) == ("train", 11, "row-7", "fixture")
    assert pair.prompt_token_ids == [1]
    assert (pair.chosen.token_ids, pair.chosen.loss_mask) == (chosen_ids, chosen_mask)
    assert (pair.rejected.token_ids, pair.rejected.loss_mask) == ([3], [1])
    assert pair.rejected.text == "rejected"
    if data_format is PreferencePairFormat.TEXT:
        assert json.loads(pair.prompt_messages_json) == prompt
    else:
        assert pair.prompt_messages_json is None
    assert writer.batch["pair_roles"] == [1, -1]
    assert writer.batch["loss_masks"] == [chosen_mask, [1]]
