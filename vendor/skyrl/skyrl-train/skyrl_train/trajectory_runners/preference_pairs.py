"""Static trajectory runner that emits dataset-supplied preference pairs.

DPO reads chosen and rejected completions from the training parquet instead of
generating rollouts. Each prompt is leased with ``n_samples_per_prompt=2``; repetition
0 becomes the chosen row (+1 role) and repetition 1 the rejected row (-1 role), so the
trainer's group machinery delivers adjacent rows that the DPO loss pairs in order.
"""

import asyncio
import json
from collections.abc import Mapping
from uuid import uuid4

from finestore.rl.preference_pairs import PreferenceCompletion, PreferencePairLog, PreferencePairRow
from finestore.rl.run_records import EVAL_ONLY_STEP
from loguru import logger
from omegaconf import DictConfig
from transformers import PreTrainedTokenizerBase

from skyrl_train.dataset.preference_pairs import PreferencePairFormat, completion_text, tokenized_pair
from skyrl_train.rollouts.buffer import RolloutTask, RolloutWriter, write_trajectory_batch
from skyrl_train.rollouts.finalization import finalize_trajectory_batch
from skyrl_train.rollout_observability import rollout_phase
from skyrl_train.trajectory_runners.types import (
    TrajectoryBatch,
    PreferenceRequestBatch,
)


def _token_ids(tokenizer, prompt) -> list[int]:
    """Apply the chat template with a generation prompt, normalizing Transformers 5 returns."""
    encoded = tokenizer.apply_chat_template(prompt, add_generation_prompt=True)
    if isinstance(encoded, Mapping):
        encoded = encoded.get("input_ids")
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, list) and len(encoded) == 1 and isinstance(encoded[0], list):
        encoded = encoded[0]
    if not isinstance(encoded, list):
        raise TypeError(f"tokenizer chat template returned unsupported token IDs: {type(encoded).__name__}")
    return [int(token) for token in encoded]


class PreferencePairTrajectoryRunner:
    """Emit tokenized dataset completions without touching any inference engine."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        *,
        data_format: PreferencePairFormat,
        max_generate_length: int,
        max_input_length: int,
        generator_config: DictConfig,
        records_uri: str,
        attempt_id: str,
        dump_preference_pairs: bool,
    ):
        self.tokenizer = tokenizer
        self.data_format = data_format
        self.max_generate_length = max_generate_length
        self.max_input_length = max_input_length
        self.generator_config = generator_config
        self.records_uri = records_uri
        self.attempt_id = attempt_id
        self.dump_preference_pairs = dump_preference_pairs
        self._pair_log: PreferencePairLog | None = None

    async def run_task(self, task: RolloutTask, writer: RolloutWriter) -> int:
        if not isinstance(task.request, PreferenceRequestBatch):
            raise TypeError("The preference-pair runner requires a preference request")
        batch = await self.run(task.request, lease_id=task.lease.lease_id)
        return await write_trajectory_batch(task, writer, batch)

    async def startup(self) -> None:
        if self.dump_preference_pairs:
            self._pair_log = await asyncio.to_thread(PreferencePairLog, self.records_uri)

    async def shutdown(self) -> None:
        if self._pair_log is not None:
            log, self._pair_log = self._pair_log, None
            await asyncio.to_thread(log.close)

    async def start_eval_session(self, *, run_name: str, eval_step: int, val_set_name: str | None = None) -> None:
        logger.warning("preference-pair evaluation replays the fixed dataset completions without generation")

    async def stop_eval_session(self) -> None:
        pass

    def _tokenize_pair(self, prompt, chosen: str, rejected: str) -> tuple[list[int], list[list[int]]]:
        """Tokenize one pair, failing loudly when either side exceeds the rollout budget."""
        prompt_ids = _token_ids(self.tokenizer, prompt)
        completions = []
        for field, text in (("chosen", chosen), ("rejected", rejected)):
            completion_ids = [int(token) for token in self.tokenizer(text, add_special_tokens=False)["input_ids"]]
            if not completion_ids:
                raise ValueError(f"preference-pair {field} completion tokenized to zero tokens")
            if len(completion_ids) > self.max_generate_length:
                raise ValueError(
                    f"preference-pair {field} completion needs {len(completion_ids)} tokens but "
                    f"generator.sampling_params.max_generate_length is {self.max_generate_length}"
                )
            if len(prompt_ids) + len(completion_ids) > self.max_input_length + self.max_generate_length:
                raise ValueError(
                    f"preference-pair {field} completion exceeds the "
                    f"{self.max_input_length + self.max_generate_length}-token sequence budget; "
                    "filter the pair at dataset load instead"
                )
            completions.append(completion_ids)
        return prompt_ids, completions

    def _validate_request(self, input_batch: PreferenceRequestBatch) -> None:
        prompts = input_batch.prompts
        preferences = input_batch.preferences
        if len(prompts) % 2 or len(preferences) != len(prompts):
            raise ValueError(
                f"preference pairs arrive as chosen/rejected row pairs; got {len(prompts)} rows "
                f"with {len(preferences)} preference records"
            )
        trajectory_ids = input_batch.trajectory_ids
        if trajectory_ids is None:
            return
        for pair_index in range(len(prompts) // 2):
            chosen_id, rejected_id = trajectory_ids[2 * pair_index : 2 * pair_index + 2]
            if chosen_id.instance_id != rejected_id.instance_id or (
                chosen_id.repetition_id,
                rejected_id.repetition_id,
            ) != (0, 1):
                raise ValueError("preference pairs require trajectory IDs ordered as repetition 0 then 1")

    async def run(self, input_batch: PreferenceRequestBatch, *, lease_id: str | None = None) -> TrajectoryBatch:
        self._validate_request(input_batch)
        prompts = input_batch.prompts
        preferences = input_batch.preferences

        prompt_token_ids: list[list[int]] = []
        response_ids: list[list[int]] = []
        rewards: list[float] = []
        loss_masks: list[list[int]] = []
        pair_roles: list[int] = []
        for pair_index in range(len(prompts) // 2):
            prompt = prompts[2 * pair_index]
            preference = preferences[2 * pair_index]
            if prompts[2 * pair_index + 1] != prompt or preferences[2 * pair_index + 1] != preference:
                raise ValueError("Chosen and rejected rows must carry the same prompt and preference record")
            if self.data_format is PreferencePairFormat.TOKENIZED:
                pair = tokenized_pair(preference, max_sequence_length=self.max_input_length + self.max_generate_length)
                if pair.prompt_ids != prompt:
                    raise ValueError("Tokenized pair's initial prompt differs from the dataset prompt")
                prompt_ids, completions = pair.prompt_ids, pair.response_ids
                masks = pair.loss_masks
            else:
                prompt_ids, completions = self._tokenize_pair(
                    prompt,
                    completion_text(preference.get("chosen"), "chosen"),
                    completion_text(preference.get("rejected"), "rejected"),
                )
                masks = ([1] * len(completions[0]), [1] * len(completions[1]))
            prompt_token_ids.extend((prompt_ids, prompt_ids))
            response_ids.extend(completions)
            rewards.extend((1.0, 0.0))
            loss_masks.extend(masks)
            pair_roles.extend((1, -1))

        batch: TrajectoryBatch = {
            "prompt_token_ids": prompt_token_ids,
            "response_ids": response_ids,
            "data_sources": None,
            "rewards": rewards,
            "unshaped_rewards": None,
            "unshaped_reward_available": None,
            "reward_shaping_components": None,
            "reward_shaping_loop_spans": None,
            "loop_advantages": None,
            "reward_shaping_versions": None,
            "verification_results": [None] * len(response_ids),
            "evidence_messages": [None] * len(response_ids),
            "verifier_tests": None,
            "loss_masks": loss_masks,
            "stop_reasons": ["preference_pair"] * len(response_ids),
            "exception_types": None,
            "error_treatments": None,
            "server_errors": None,
            "rollout_metrics": {},
            "rollout_logprobs": None,
            "student_topk_indices": None,
            "behavior_topk_logprobs": None,
            "rollout_routed_experts": None,
            "teacher_evidence": None,
            "distillation": None,
            "token_level_shaping": None,
            "response_span_tags": None,
            "teacher_route_keys": None,
            "is_last_step": None,
            "exclude_from_baseline": None,
            "pair_roles": pair_roles,
        }
        batch = finalize_trajectory_batch(input_batch, batch, self.generator_config)
        self._archive_pairs(input_batch, batch, lease_id)
        return batch

    def _archive_pairs(self, request: PreferenceRequestBatch, batch: TrajectoryBatch, lease_id: str | None) -> None:
        metadata = request.batch_metadata
        if self._pair_log is None or metadata is None:
            return
        pair_id_prefix = lease_id or uuid4().hex
        step = EVAL_ONLY_STEP if metadata.global_step is None else metadata.global_step
        response_ids = batch["response_ids"]
        loss_masks = batch["loss_masks"]
        with rollout_phase("retain"):
            self._pair_log.write(
                [
                    PreferencePairRow(
                        attempt_id=self.attempt_id,
                        pair_id=f"{pair_id_prefix}:{index // 2}",
                        phase=metadata.training_phase,
                        step=step,
                        evaluation=metadata.evaluation,
                        dataset_uid=request.metadata[index].uid,
                        data_source=request.metadata[index].data_source,
                        prompt_messages_json=(
                            json.dumps(request.prompts[index]) if self.data_format is PreferencePairFormat.TEXT else None
                        ),
                        prompt_token_ids=batch["prompt_token_ids"][index],
                        chosen=self._completion(response_ids[index], loss_masks[index]),
                        rejected=self._completion(response_ids[index + 1], loss_masks[index + 1]),
                    )
                    for index in range(0, len(request.prompts), 2)
                ]
            )

    def _completion(self, token_ids: list[int], loss_mask: list[int]) -> PreferenceCompletion:
        return PreferenceCompletion(text=self.tokenizer.decode(token_ids), token_ids=token_ids, loss_mask=loss_mask)
