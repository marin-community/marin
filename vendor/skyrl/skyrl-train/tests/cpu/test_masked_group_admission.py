"""Fully-masked prompt groups in the synchronous mismatch probe."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from transformers import PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

from skyrl_train.group_admission import (
    AdmissionRejection,
    GroupAdvantageInvariant,
    masked_group_admission,
)
from skyrl_train.trainer import RayPPOTrainer
from skyrl_train.config.driver_validation import validate_cfg


def _trajectory(rows: list[tuple[str, list[int], list[int]]]) -> tuple[dict, list[str]]:
    """Build a minimal trajectory batch from (uid, response, loss_mask) rows."""
    responses = [response for _, response, _ in rows]
    return (
        {
            "prompt_token_ids": [[1]] * len(rows),
            "response_ids": responses,
            "loss_masks": [mask for _, _, mask in rows],
            "rewards": [[0.0] * len(response) for response in responses],
            "is_last_step": [True] * len(rows),
            "student_topk_indices": [np.tile([5, 6, 7, 8], (len(response), 1)) for response in responses],
            "behavior_topk_logprobs": [
                np.tile(np.log([0.5, 0.3, 0.15, 0.05]), (len(response), 1)).astype(np.float32)
                for response in responses
            ],
            "verification_results": [None] * len(rows),
        },
        [uid for uid, _, _ in rows],
    )


def test_masked_admission_returns_fully_masked_uids_and_passes_others():
    invariant = GroupAdvantageInvariant.exact_physical(physical_group_size=3)
    batch, uids = _trajectory(
        [
            ("a", [5, 6], [1, 1]),
            ("a", [7], [1]),
            ("a", [8, 9], [1, 1]),
            ("b", [5], [0]),
            ("b", [6], [0]),
            ("b", [7], [0]),
        ]
    )
    assert masked_group_admission(batch, uids, invariant) == ("b",)


def test_masked_admission_fails_on_structural_rejections():
    invariant = GroupAdvantageInvariant.exact_physical(physical_group_size=3)
    # Group 'a' has one physical row where three were expected.
    batch, uids = _trajectory([("a", [5], [0])])
    with pytest.raises(Exception, match="physical_group_size"):
        masked_group_admission(batch, uids, invariant)


def test_masked_admission_fails_on_partial_masks():
    invariant = GroupAdvantageInvariant.exact_physical(physical_group_size=3)
    # Group 'a' is partially masked; its rows are trainable, so it is not
    # fully_masked and must not be tolerated.
    batch, uids = _trajectory(
        [("a", [5], [1]), ("a", [6], [0]), ("a", [7], [0])]
    )
    assert masked_group_admission(batch, uids, invariant) == ()


@pytest.fixture
def trainer():
    directory = str(Path(__file__).resolve().parents[2] / "skyrl_train/config")
    with initialize_config_dir(config_dir=directory, version_base=None):
        config = compose(
            config_name="ppo_base_config",
            overrides=[
                "+algorithm_recipe=ftpo",
                "trainer.use_sample_packing=false",
                "generator.sampling_params.logprobs=4",
                "generator.sampling_params.temperature=0",
                "trainer.logger=console",
                "trainer.train_batch_size=6",
                "trainer.policy_mini_batch_size=6",
                "generator.n_samples_per_prompt=3",
                "generator.trajectory_retention.enabled=false",
            ],
        )
    config.trainer.algorithm.ftpo = {
        "boundary": "verified_closure_and_continuation",
        "chosen_balance_strength": 0,
        "repair_sft_weight": 0.7,
        "auxiliary_weight": None,
    }
    validate_cfg(config)
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        ["assistant hello world"],
        trainers.BpeTrainer(
            vocab_size=258, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=["[PAD]", "[EOS]"]
        ),
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]")

    class RecordedRows:
        def set_trajectory_sink(self, sink):
            pass

    trainer = RayPPOTrainer(
        cfg=config,
        tracker=None,
        tokenizer=tokenizer,
        train_dataset=range(6),
        inference_engine_client=None,
        trajectory_runner=RecordedRows(),
        context=None,
        callbacks=[],
    )
    trainer.policy_model = SimpleNamespace(actor_infos=[SimpleNamespace(rank=SimpleNamespace(dp_size=2))])
    return trainer


def test_strict_admission_still_rejects_fully_masked_groups(trainer):
    batch, uids = _trajectory(
        [
            ("a", [5], [1]),
            ("a", [6], [1]),
            ("a", [7], [1]),
            ("b", [5], [0]),
            ("b", [6], [0]),
            ("b", [7], [0]),
        ]
    )
    with pytest.raises(Exception, match="fully_masked"):
        trainer.convert_to_training_input(batch, uids)


def test_convert_to_training_input_tolerates_fully_masked_groups(trainer):
    batch, uids = _trajectory(
        [
            ("a", [5], [1]),
            ("a", [6], [1]),
            ("a", [7], [1]),
            ("b", [5], [0]),
            ("b", [6], [0]),
            ("b", [7], [0]),
        ]
    )
    tolerated = []

    def admission(trajectory_batch, uids, invariant):
        masked = masked_group_admission(trajectory_batch, uids, invariant)
        tolerated.extend(masked)
        return masked

    training_input = trainer.convert_to_training_input(batch, uids, admission=admission)
    assert tuple(tolerated) == ("b",)
    # Group b's rows stay in the batch with zero loss weight; the ftpo
    # objective rewrites loss weights from its own candidate selection, so
    # row retention is what admission controls here.
    assert len(training_input["sequences"]) >= 6
    assert training_input.metadata["uids"][:6] == ["a", "a", "a", "b", "b", "b"]
