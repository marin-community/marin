from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, List, Optional

import torch
import torch.nn as nn
from omegaconf import OmegaConf

from megatron.core.pipeline_parallel import get_forward_backward_func
import megatron.core.parallel_state as mpu
from megatron.core.distributed import DistributedDataParallel as MegatronDDP
from megatron.core.distributed import finalize_model_grads
from megatron.core.transformer.module import Float16Module

from skyrl_train.distributed.megatron.model_utils import (
    from_parallel_logits_to_logprobs,
    from_parallel_logits_to_logprobs_packed_sequences,
    packed_next_token_targets,
    vocab_parallel_entropy,
)
from skyrl_train.distributed.megatron.megatron_utils import get_model_config
from skyrl_train.ftpo import FTPOTargets, FTPOInputs, boundary_values, compact_boundary_logits, ftpo_counts
from skyrl_train.distillation import (
    TopKEvidence,
    compact_student_topk_logprobs,
    INVALID_TOPK_INDEX,
)
from skyrl_train.models.megatron_router_replay import MegatronRouterReplay
from skyrl_train.dataset.replay_buffer import CandidateEvidence
from skyrl_train.config.objective_spec import topk_loss_params, score_centering_config
from skyrl_train.config.ftpo import ftpo_config
from skyrl_train.objective.objective import (
    FTPOAuxiliaryBatch,
    CandidateScores,
    TopKTeacherBatch,
    build_objective_micro_batch,
    compute_policy_objective,
    megatron_loss_scale,
)
from skyrl_train.objective.reduction import policy_data_weights, step_counts
from skyrl_train.utils.profiler import Profiler
from skyrl_train.timing_observability import PhaseBreakdown
from skyrl_train.projected_softmax import projected_token_statistics
from skyrl_train.utils.importance_ratio_diagnostics import LogRatioMonitor, gather_ratio_tensor

from skyrl_train.distributed.megatron.megatron_utils import (
    compact_left_padded_tokens,
    make_batch_generator,
    pack_padded_tokens,
    preprocess_packed_seqs,
    remove_left_padding,
    scatter_token_values,
    unpack_packed_token_values,
)
from skyrl_train.models.megatron_router_replay import (
    sequence_major_flatten,
    slice_sequence_parallel,
    validate_replay_geometry,
)
from skyrl_train.models.megatron_router_replay import dense_replay_targets


# Sentinel: distinguishes "caller did not pass logprob_chunk_size" (=> fall back to
# the policy config key, preserving prior behavior) from an explicit None (=> chunking
# disabled). A plain None default could not tell these apart.
_UNSET = object()


@dataclass(frozen=True)
class MegatronForwardMicroBatch:
    """Typed forward-only payload consumed by the Megatron pipeline scheduler."""

    sequences: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    num_actions: int
    rollout_routed_experts: Optional[torch.Tensor] = None
    ftpo_chosen_mask: torch.Tensor | None = None
    probe_row_indices: Optional[torch.Tensor] = None
    score_topk_indices: Optional[torch.Tensor] = None
    score_probe_positions: torch.Tensor | None = None


@dataclass(frozen=True)
class MegatronForwardResult:
    scores: torch.Tensor
    selected_logprobs: torch.Tensor | None = None


@dataclass(frozen=True)
class RouterReplayTargets:
    """Per-layer router targets and aligned row masks for one forward."""

    per_layer: dict[int, torch.Tensor]
    mask: torch.Tensor
    prediction_mask: torch.Tensor
    probe_positions: Optional[torch.Tensor]


@dataclass(frozen=True)
class MegatronPolicyMicroBatch:
    """Typed policy payload consumed by the Megatron pipeline scheduler."""

    sequences: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    num_actions: int
    old_action_log_probs: torch.Tensor
    base_action_log_probs: Optional[torch.Tensor]
    advantages: torch.Tensor
    loss_mask: torch.Tensor
    rollout_action_logprobs: Optional[torch.Tensor]
    response_span_tags: Optional[torch.Tensor]
    distillation: Optional[TopKEvidence] = None
    ftpo: FTPOTargets | None = None
    correction_weights: Optional[torch.Tensor] = None
    rollout_routed_experts: Optional[torch.Tensor] = None
    pair_roles: Optional[torch.Tensor] = None
    score_evidence: CandidateEvidence | None = None


class MegatronModelWrapper:
    # MoE router replay (R3); set as an instance attribute by the worker after
    # install. Class-level None keeps flag-off behavior for every wrapper.
    router_replay: Optional[MegatronRouterReplay] = None

    def __init__(
        self,
        config,
        actor_module: List[nn.Module],
        actor_optimizer: Optional[torch.optim.Optimizer] = None,
        policy_loss_fn: Optional[Callable] = None,
        logprob_chunk_size: Any = _UNSET,
        vocabulary_size: int | None = None,
        output_projection_chunk_size: int | None = None,
    ):
        self.cfg = config
        self.vocabulary_size = vocabulary_size
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        self.policy_loss_fn = policy_loss_fn
        self.use_sample_packing = self.cfg.trainer.use_sample_packing
        # Bound legacy FP32 temporaries and native TE scoring copies.
        # TE training uses one full model-dtype gradient buffer.
        #
        # Callers pass this EXPLICITLY (the policy worker its own
        # trainer.policy.megatron_config.logprob_chunk_size, the ref worker its own
        # trainer.ref.megatron_config.logprob_chunk_size) so each model honors its
        # own config key. If left unset we fall back to reading the policy key, so
        # any external caller that doesn't pass it keeps the prior behavior.
        if logprob_chunk_size is _UNSET:
            logprob_chunk_size = OmegaConf.select(
                self.cfg, "trainer.policy.megatron_config.logprob_chunk_size", default=None
            )
        self._logprob_chunk_size = logprob_chunk_size
        self._output_projection_chunk_size = output_projection_chunk_size

        config = get_model_config(self.actor_module[0])
        # This is set to None by default: https://github.com/NVIDIA/Megatron-LM/blob/07b22a05136a3cb08ece05f7de38cf6aeeb165fb/megatron/core/model_parallel_config.py#L95
        # use the build in finalize_model_grads function to all reduce gradients across parallelism dimensions
        config.finalize_model_grads_func = finalize_model_grads

    def _projection_targets(self, sequences, attention_mask, packed_seq_params, config):
        if packed_seq_params is not None:
            packed = pack_padded_tokens(sequences, attention_mask, packed_seq_params)
            targets = packed_next_token_targets(
                packed, packed_seq_params.cu_seqlens_q_padded, mpu.get_context_parallel_group()
            )
        else:
            if config.context_parallel_size != 1:
                raise ValueError("Chunked CP output projection requires sample packing")
            targets = compact_left_padded_tokens(sequences, attention_mask).roll(-1, dims=-1)
        return targets.transpose(0, 1).reshape(-1)

    def _output_statistics(self, *, hidden_states, output_layer, output_weight, context, config, scale_logits, **_):
        """Return per-token log probabilities and entropy in place of full vocabulary logits."""
        sequences, attention_mask, packed_seq_params, temperature = context
        if config.tensor_model_parallel_size != 1 or config.sequence_parallel:
            raise ValueError("Chunked output projection currently requires TP1 without sequence parallelism")
        if config.defer_embedding_wgrad_compute or config.delay_wgrad_compute:
            raise ValueError("Chunked output projection requires immediate weight-gradient computation")
        assert self._output_projection_chunk_size is not None
        weight = output_layer.weight if output_weight is None else output_weight
        target_rows = self._projection_targets(sequences, attention_mask, packed_seq_params, config)
        flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        if target_rows.shape[0] != flat_hidden.shape[0]:
            raise ValueError("Output projection target order does not match the decoder hidden states")

        def project(chunk, parameter):
            logits, bias = output_layer(chunk.unsqueeze(1), weight=parameter, runtime_gather_output=False)
            if bias is not None:
                raise ValueError("Chunked GPT output requires the native bias-free output projection")
            return scale_logits(logits).squeeze(1)

        statistics = projected_token_statistics(
            flat_hidden,
            weight,
            target_rows,
            chunk_size=self._output_projection_chunk_size,
            temperature=temperature,
            entropy_gradient=self.cfg.trainer.algorithm.use_entropy_loss,
            project=project,
            fused_weight_gradient=config.gradient_accumulation_fusion,
        )
        return statistics.reshape(*hidden_states.shape[:-1], 2).transpose(0, 1).contiguous()

    def _unpack_statistics(self, statistics, attention_mask, packed_seq_params):
        logprobs, entropy = statistics.unbind(-1)
        if packed_seq_params is not None:
            logprobs = unpack_packed_token_values(logprobs, packed_seq_params, attention_mask)
            entropy = unpack_packed_token_values(entropy, packed_seq_params, attention_mask)
            # A packed sequence's last token predicts its first token only to keep the
            # kernel rectangular. The existing scoring path excludes that circular target.
            for row in range(attention_mask.shape[0]):
                positions = attention_mask[row].nonzero(as_tuple=False).flatten()
                if positions.numel():
                    logprobs[row, positions[-1]] = 0
            return logprobs[:, :-1], entropy
        return (
            scatter_token_values(logprobs, attention_mask, drop_last=True),
            scatter_token_values(entropy, attention_mask, drop_last=False),
        )

    def train(self):
        [module.train() for module in self.actor_module]

    def eval(self):
        [module.eval() for module in self.actor_module]

    def _token_logprobs(
        self,
        logits: torch.Tensor,
        sequences: torch.Tensor,
        attention_mask: torch.Tensor,
        packed_seq_params,
    ) -> torch.Tensor:
        """Compute logprobs before reconstructing only scalar token values."""
        tp_group = mpu.get_tensor_model_parallel_group()
        tp_rank = mpu.get_tensor_model_parallel_rank()
        if self.use_sample_packing:
            if packed_seq_params is None:
                raise ValueError("Packed sequence parameters are required when sample packing is enabled.")
            packed_sequences = pack_padded_tokens(sequences, attention_mask, packed_seq_params)
            return from_parallel_logits_to_logprobs_packed_sequences(
                logits,
                packed_sequences,
                packed_seq_params.cu_seqlens_q_padded,
                attention_mask,
                vocab_start_index=tp_rank * logits.shape[-1],
                vocab_end_index=(tp_rank + 1) * logits.shape[-1],
                group=tp_group,
                inference_only=not self.actor_module[0].training,
                cp_group=mpu.get_context_parallel_group(),
                chunk_size=self._logprob_chunk_size,
            )

        compact_sequences = compact_left_padded_tokens(sequences, attention_mask)
        compact_logprobs = from_parallel_logits_to_logprobs(
            logits,
            compact_sequences,
            vocab_start_index=tp_rank * logits.shape[-1],
            vocab_end_index=(tp_rank + 1) * logits.shape[-1],
            tp_group=tp_group,
            inference_only=not self.actor_module[0].training,
            cp_group=None,
            chunk_size=self._logprob_chunk_size,
        )
        return scatter_token_values(compact_logprobs, attention_mask, drop_last=True)

    def _response_logprobs(
        self,
        logits: torch.Tensor,
        sequences: torch.Tensor,
        attention_mask: torch.Tensor,
        num_actions: int,
        packed_seq_params,
        candidate_ids: torch.Tensor | None = None,
        candidate_positions: torch.Tensor | None = None,
    ) -> MegatronForwardResult:
        """Return chosen [batch, response] and candidate [batch, positions, K] scores.

        Logits already include the scoring temperature. Candidate rows cover the
        response unless candidate_positions selects offsets in its original
        padded suffix. IDs index the vocabulary.
        """
        chosen = self._token_logprobs(logits, sequences, attention_mask.to(bool), packed_seq_params)[:, -num_actions:]
        if candidate_ids is None:
            return MegatronForwardResult(chosen, None)
        selected = self._candidate_logprobs(logits, sequences, attention_mask, chosen, candidate_ids, candidate_positions)
        return MegatronForwardResult(chosen, selected)

    def _candidate_logprobs(
        self,
        logits: torch.Tensor,
        sequences: torch.Tensor,
        attention_mask: torch.Tensor,
        chosen: torch.Tensor,
        candidate_ids: torch.Tensor,
        candidate_positions: torch.Tensor | None,
    ) -> torch.Tensor:
        """Return full-vocabulary logprobs aligned with candidate_ids, with NaN at padded IDs.

        Each candidate uses the sampled token's normalizer at the same causal query.
        """
        num_actions = chosen.shape[1]
        query_start = attention_mask.shape[1] - num_actions - 1
        if query_start < 0:
            raise ValueError("selected response IDs require at least one prompt token")
        if candidate_ids.ndim != 3 or candidate_ids.shape[0] != chosen.shape[0]:
            raise ValueError("selected response IDs must align with chosen logprobs")
        valid = candidate_ids != INVALID_TOPK_INDEX
        valid_rows = valid.any(-1)
        attended = attention_mask[:, query_start:].bool()
        attended_pairs = attended[:, :-1] & attended[:, 1:]
        sampled_ids = sequences[:, -num_actions:]
        # Map each candidate row to the query one position before its token.
        # Zero denotes padding and positive entries are row indices plus one.
        score_row_map = torch.zeros_like(sequences, dtype=torch.long)
        row_ids = torch.arange(1, valid_rows.numel() + 1, device=logits.device).view_as(valid_rows)
        if candidate_positions is None:
            if valid_rows.shape != chosen.shape:
                raise ValueError("selected response IDs must align with chosen logprobs")
            score_row_map[:, query_start:-1] = row_ids * valid_rows
        else:
            if candidate_positions.shape != valid_rows.shape:
                raise ValueError("compact selected response positions must align with candidate IDs")
            positions = candidate_positions.long()
            torch._assert_async(
                ((positions >= 0) & (positions < num_actions)).all(),
                "compact selected positions are outside the response",
            )
            # Collation guarantees unique offsets. Padded zeros may coincide
            # with token zero, so add their zero entries instead of overwriting.
            score_row_map[:, query_start:-1].scatter_add_(1, positions, row_ids * valid_rows)
            attended_pairs = attended_pairs.gather(1, positions)
            sampled_ids = sampled_ids.gather(1, positions)
            chosen = chosen.gather(1, positions)
        torch._assert_async(
            (~valid_rows | attended_pairs).all(),
            "selected response IDs refer to padded prompt or response positions",
        )
        torch._assert_async(
            ((candidate_ids >= INVALID_TOPK_INDEX) & (candidate_ids < logits.shape[-1])).all(),
            "selected token IDs are outside the student vocabulary",
        )
        if self.use_sample_packing:
            local_score_rows, _ = preprocess_packed_seqs(score_row_map, attention_mask.bool(), pre_process=True)
        else:
            local_score_rows = compact_left_padded_tokens(score_row_map, attention_mask.bool())
        local_rows, local_positions = local_score_rows.nonzero(as_tuple=True)
        score_row_indices = local_score_rows[local_rows, local_positions] - 1
        token_ids = torch.cat(
            (candidate_ids.flatten(0, 1)[score_row_indices].clamp_min(0), sampled_ids.flatten()[score_row_indices, None]),
            dim=-1,
        ).long()
        # Gather chosen and candidate logits together to need just one native-dtype
        # vocabulary gradient buffer for this indexing operation.
        candidate_and_chosen_logits = logits[local_rows[:, None], local_positions[:, None], token_ids].float()
        local_logit_deltas = candidate_and_chosen_logits[:, :-1] - candidate_and_chosen_logits[:, -1:]
        logit_deltas = local_logit_deltas.new_zeros((valid_rows.numel(), candidate_ids.shape[-1]))
        logit_deltas = logit_deltas.index_copy(0, score_row_indices, local_logit_deltas)
        if mpu.get_context_parallel_world_size() > 1:
            gathered = logit_deltas.detach().clone()
            torch.distributed.all_reduce(gathered, group=mpu.get_context_parallel_group())
            # Every CP rank evaluates the replicated loss. Keep gradients only
            # for its own logits; Megatron later sums parameter gradients over CP.
            logit_deltas = logit_deltas + (gathered - logit_deltas.detach())
        # Reuse the differentiable chosen normalizer; save no second FP32 vocabulary tensor.
        return (chosen.unsqueeze(-1) + logit_deltas.view_as(candidate_ids)).masked_fill(~valid, torch.nan)

    def _token_entropies(self, logits: torch.Tensor, attention_mask: torch.Tensor, packed_seq_params) -> torch.Tensor:
        """Compute entropy before reconstructing only scalar token values."""
        token_entropies = vocab_parallel_entropy(logits, chunk_size=self._logprob_chunk_size)
        if self.use_sample_packing:
            if packed_seq_params is None:
                raise ValueError("Packed sequence parameters are required when sample packing is enabled.")
            return unpack_packed_token_values(token_entropies, packed_seq_params, attention_mask)
        return scatter_token_values(token_entropies, attention_mask, drop_last=False)

    def _build_router_replay_targets(
        self,
        sequences: torch.Tensor,
        attention_mask: torch.Tensor,
        rollout_routed_experts: torch.Tensor,
        num_actions: int,
        layer_indices: tuple[int, ...],
        probe_row_indices: Optional[torch.Tensor] = None,
    ):
        """Build per-layer router targets in the exact token order the routers see.

        Pushes the dense ``[B, S, L, K]`` targets and the replay / prediction
        masks through the SAME sequence transform the model input takes
        (packing or left-pad removal, with the CP chunk split), flattens
        sequence-major (``s*B + b``, mirroring the router view), and slices to
        this TP rank's contiguous sequence chunk under sequence parallelism.
        The result contains per-layer targets, replay and prediction masks, and
        optional probe positions aligned to the model chunk's router rows.
        """
        controller = self.router_replay
        assert controller is not None
        config = get_model_config(self.actor_module[0])
        batch_size, seq_len = sequences.shape
        _, response_len, _, _ = rollout_routed_experts.shape
        validate_replay_geometry(
            num_layers_captured=rollout_routed_experts.shape[2],
            expected_moe_layers=controller.num_moe_layers_total,
            topk_captured=rollout_routed_experts.shape[3],
            expected_topk=controller.topk,
            num_experts=config.num_moe_experts,
            targets=rollout_routed_experts,
            response_len=response_len,
            num_actions=num_actions,
        )

        device = sequences.device
        dense, mask_BS = dense_replay_targets(rollout_routed_experts, batch_size, seq_len, num_actions)
        prediction_BS = torch.zeros_like(mask_BS)
        prediction_window = slice(seq_len - num_actions - 1, seq_len - 1)
        prediction_BS[:, prediction_window] = True
        probe_positions = None
        if probe_row_indices is not None:
            if probe_row_indices.shape != (batch_size,):
                raise ValueError("probe row indices must have one entry per sequence")
            # Zero encodes padding through the shared sequence transforms.
            probe_positions = torch.zeros((batch_size, seq_len, 2), dtype=torch.long, device=device)
            probe_positions[:, prediction_window, 0] = probe_row_indices[:, None] + 1
            probe_positions[:, prediction_window, 1] = torch.arange(1, num_actions + 1, device=device)

        if self.use_sample_packing:
            # The routes tensor is ours, not the pipeline's input: always run the
            # packing arithmetic locally (pre_process=True) so every PP stage
            # derives its own layer targets from the replicated batch.
            dense, _ = preprocess_packed_seqs(dense, attention_mask, pre_process=True)
            mask_BS, _ = preprocess_packed_seqs(mask_BS, attention_mask, pre_process=True)
            prediction_BS, _ = preprocess_packed_seqs(prediction_BS, attention_mask, pre_process=True)
            if probe_positions is not None:
                probe_positions, _ = preprocess_packed_seqs(probe_positions, attention_mask, pre_process=True)
        else:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids = position_ids.masked_fill(attention_mask == 0, 0)
            dense, _, _ = remove_left_padding(dense, attention_mask, position_ids, pre_process=True)
            mask_BS, _, _ = remove_left_padding(mask_BS, attention_mask, position_ids, pre_process=True)
            prediction_BS, _, _ = remove_left_padding(prediction_BS, attention_mask, position_ids, pre_process=True)
            if probe_positions is not None:
                probe_positions, _, _ = remove_left_padding(
                    probe_positions, attention_mask, position_ids, pre_process=True
                )

        flat = sequence_major_flatten(dense)
        mask = sequence_major_flatten(mask_BS)
        prediction_mask = sequence_major_flatten(prediction_BS)
        if probe_positions is not None:
            probe_positions = sequence_major_flatten(probe_positions) - 1
        tp_size = mpu.get_tensor_model_parallel_world_size()
        if tp_size > 1:
            # Under TP sequence parallelism the router sees this rank's
            # contiguous chunk of the sequence dim.
            transform_batch, transform_seq = dense.shape[0], dense.shape[1]
            slice_kwargs = dict(
                seq_len=transform_seq,
                batch_size=transform_batch,
                tp_rank=mpu.get_tensor_model_parallel_rank(),
                tp_size=tp_size,
            )
            flat = slice_sequence_parallel(flat, **slice_kwargs)
            mask = slice_sequence_parallel(mask, **slice_kwargs)
            prediction_mask = slice_sequence_parallel(prediction_mask, **slice_kwargs)
            if probe_positions is not None:
                probe_positions = slice_sequence_parallel(probe_positions, **slice_kwargs)
        # Backward replay retains these targets; do not keep the all-layer canvas alive through views.
        copy_local_targets = len(layer_indices) < flat.shape[1] or tp_size > 1
        per_layer = {idx: flat[:, idx, :].to(device=device, copy=copy_local_targets) for idx in layer_indices}
        return RouterReplayTargets(per_layer, mask.to(device), prediction_mask.to(device), probe_positions)

    def _forward_micro_batch(
        self,
        model,
        sequences,
        attention_mask,
        position_ids,
        rollout_routed_experts: Optional[torch.Tensor] = None,
        probe_row_indices: Optional[torch.Tensor] = None,
        num_actions: Optional[int] = None,
        record_recompute: bool = False,
        temperature: float = 1.0,
    ):
        """Run the shared packed or left-unpadded Megatron model boundary.

        When router replay is installed and routes are present, brackets the
        model call with ``begin_forward`` / ``end_forward`` (never falling back
        to native routing); with replay installed but no routes, fails fast
        before the model runs.
        """
        attention_mask = attention_mask.to(bool)
        armed = False
        if self.router_replay is not None:
            if rollout_routed_experts is None:
                raise ValueError("moe_router_replay is on but the micro-batch carries no rollout_routed_experts")
            # With virtual pipelining each chunk fires a disjoint layer set
            # inside its own bracket; single-chunk models arm every local layer.
            layer_indices = self.router_replay.local_indices_for_module.get(
                id(model), self.router_replay.local_layer_indices
            )
            targets = self._build_router_replay_targets(
                sequences, attention_mask, rollout_routed_experts, num_actions, layer_indices, probe_row_indices
            )
            self.router_replay.begin_forward(
                targets.per_layer,
                targets.mask,
                targets.prediction_mask,
                record_recompute=record_recompute,
                probe_positions=targets.probe_positions,
            )
            armed = True
        try:
            if self.use_sample_packing:
                model_sequences, packed_seq_params = preprocess_packed_seqs(
                    sequences,
                    attention_mask,
                    pre_process=mpu.is_pipeline_first_stage(ignore_virtual=True),
                )
                model_attention_mask = None
                model_position_ids = None
            else:
                model_sequences, model_attention_mask, model_position_ids = remove_left_padding(
                    sequences,
                    attention_mask,
                    position_ids,
                    pre_process=mpu.is_pipeline_first_stage(ignore_virtual=True),
                )
                packed_seq_params = None

            # Only the mixed-precision wrapper consumes the precision kwarg; a raw fp32
            # module (equivalence experiments) already returns module-precision outputs.
            inner = model.module if isinstance(model, MegatronDDP) else model
            precision_kwargs = {"fp32_output": False} if isinstance(inner, Float16Module) else {}
            if self._output_projection_chunk_size is not None:
                precision_kwargs.update(
                    output_processor=self._output_statistics,
                    output_processor_context=(sequences, attention_mask, packed_seq_params, temperature),
                )
            outputs = model(
                model_sequences,
                model_position_ids,
                model_attention_mask,
                packed_seq_params=packed_seq_params,
                **precision_kwargs,
            )
            if armed:
                self.router_replay.end_forward()
        except BaseException:
            if armed:
                # A strict end_forward would raise its own "layer never fired"
                # error and mask the original failure; reset and re-raise.
                self.router_replay.abort_forward()
            raise
        return outputs, packed_seq_params

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(
        self,
        micro_batches: List[MegatronForwardMicroBatch],
        seq_len: int,
        micro_batch_size: int,
        temperature: float = 1.0,
    ) -> MegatronForwardResult:
        """
        Score response tokens, or return raw vocabulary logits at FTPO boundaries.

        Args:
            micro_batches: Typed forward micro-batches.
            seq_len: Padded sequence length per sample.
            micro_batch_size: Per-micro-batch size.
            temperature: Optional temperature scaling for logits.

        Returns:
            Response scores [B,T], or FTPO boundary logits [B,V], and optional
            aligned selected log probabilities. Valid on the pipeline last stage only.
        """
        forward_backward_func = get_forward_backward_func()

        def collection_func(logits, data, packed_seq_params):
            sequences = data.sequences
            if data.ftpo_chosen_mask is not None:
                if self._output_projection_chunk_size is not None:
                    raise ValueError("FTPO boundary logits require the unchunked output projection")
                boundary_logits = compact_boundary_logits(
                    logits[..., : self.vocabulary_size], data.attention_mask, data.ftpo_chosen_mask
                )
                return boundary_logits.new_zeros(()), {"scores": boundary_logits}

            if self._output_projection_chunk_size is not None:
                token_logprobs, _ = self._unpack_statistics(logits, data.attention_mask.to(bool), packed_seq_params)
                return token_logprobs.new_zeros(()), {"scores": token_logprobs[:, -data.num_actions :]}
            if temperature != 1.0:
                logits.div_(temperature)

            response = self._response_logprobs(
                logits,
                sequences,
                data.attention_mask,
                data.num_actions,
                packed_seq_params,
                data.score_topk_indices,
                data.score_probe_positions,
            )
            result = {"scores": response.scores}
            if response.selected_logprobs is not None:
                result["selected_logprobs"] = response.selected_logprobs
            return response.scores.new_zeros(()), result

        def forward_step(batch_iter, model):
            batch = next(batch_iter)
            outputs, packed_seq_params = self._forward_micro_batch(
                model,
                batch.sequences,
                batch.attention_mask,
                batch.position_ids,
                rollout_routed_experts=batch.rollout_routed_experts,
                probe_row_indices=batch.probe_row_indices,
                num_actions=batch.num_actions,
                temperature=temperature,
            )

            return outputs, partial(collection_func, data=batch, packed_seq_params=packed_seq_params)

        batch_generator = make_batch_generator(micro_batches, vpp_size=len(self.actor_module))

        output = forward_backward_func(
            forward_step_func=forward_step,
            data_iterator=batch_generator,
            model=self.actor_module,
            num_microbatches=len(micro_batches),
            seq_length=seq_len,
            micro_batch_size=micro_batch_size,
            forward_only=True,
        )

        if self.router_replay is not None:
            # No backward ran, so nothing may be left to recompute; discard the
            # pass's metrics so they do not bleed into the next train step.
            self.router_replay.assert_drained()
            self.router_replay.pop_metrics()

        if mpu.is_pipeline_last_stage(ignore_virtual=True):
            scores = [o["scores"] for o in output]
            scores = torch.cat(scores, dim=0)
            selected_logprobs = (
                torch.cat([o["selected_logprobs"] for o in output], dim=0)
                if micro_batches[0].score_topk_indices is not None
                else None
            )
        else:
            # return dummy tensor for non-last pp stages
            device = micro_batches[0].sequences.device
            scores = torch.zeros(size=(1, 1), dtype=torch.bfloat16, device=device)
            selected_logprobs = None
        return MegatronForwardResult(scores, selected_logprobs)

    def _distillation_student_logprobs(
        self,
        logits: torch.Tensor,
        data: MegatronPolicyMicroBatch,
    ) -> Optional[torch.Tensor]:
        if data.distillation is None:
            return None
        token_ids = data.distillation.student_token_ids()
        if token_ids is None:
            return None
        if self.use_sample_packing or mpu.get_context_parallel_world_size() != 1:
            raise ValueError(
                "selected-ID distillation on Megatron does not yet support sample packing or context parallelism"
            )
        if mpu.get_tensor_model_parallel_world_size() != 1:
            raise ValueError("selected-ID distillation on Megatron requires a tensor-parallel top-K gather")
        return compact_student_topk_logprobs(logits, token_ids, data.attention_mask)

    def forward_backward_mini_batch(
        self,
        micro_batches: List[MegatronPolicyMicroBatch],
        seq_len: int,
        micro_batch_size: int,
        temperature: float = 1.0,
        timings: PhaseBreakdown | None = None,
        profiler: Profiler | None = None,
    ) -> List[dict]:
        """
        Run forward-backward over a full mini-batch consisting of multiple micro-batches.

        Args:
            micro_batches: Typed policy micro-batches containing model inputs,
                policy targets, response span tags, and teacher evidence.
            seq_len: Sequence length (tokens) per sample (assumed same across micros after padding).
            micro_batch_size: Micro-batch size per forward pass.
            temperature: Optional temperature for logits scaling.
            timings: Optional recorder for the forward-backward scheduler and pipeline metric broadcast.
            profiler: Optional profiler for the first forward micro-batch.

        Returns:
            List[dict]: one metrics dict per micro-batch in order.
        """
        forward_backward_func = get_forward_backward_func()
        log_ratio_monitor = None
        completed_microbatches = 0

        def sum_data_parallel(value):
            torch.distributed.all_reduce(value, group=mpu.get_data_parallel_group(with_context_parallel=False))
            return value

        counts = step_counts(
            [
                policy_data_weights(
                    micro.loss_mask, micro.response_span_tags, self.cfg.trainer.algorithm.think_token_weight
                )
                for micro in micro_batches
            ],
            [micro.loss_mask for micro in micro_batches],
            [
                micro.loss_mask * micro.distillation.valid_mask
                for micro in micro_batches
                if micro.distillation is not None
            ],
            [micro.advantages for micro in micro_batches],
            self.cfg.trainer.algorithm.max_seq_len,
            sum_data_parallel,
        )
        ftpo_normalization = None
        if micro_batches[0].ftpo is not None:
            ftpo_normalization = ftpo_counts(
                [micro.ftpo for micro in micro_batches], [micro.loss_mask for micro in micro_batches], sum_data_parallel
            )
        scale = megatron_loss_scale(
            len(micro_batches),
            torch.distributed.get_world_size(mpu.get_data_parallel_group(with_context_parallel=False)),
        )

        centering = score_centering_config(self.cfg.trainer.algorithm)

        def loss_func(logits, data, packed_seq_params):
            nonlocal completed_microbatches, log_ratio_monitor
            sequences = data.sequences
            num_actions = data.num_actions
            old_action_log_probs = data.old_action_log_probs
            base_action_log_probs = data.base_action_log_probs
            advantages = data.advantages
            loss_mask = data.loss_mask
            rollout_action_logprobs = data.rollout_action_logprobs
            response_span_tags = data.response_span_tags

            if self._output_projection_chunk_size is not None and (data.ftpo is not None or data.distillation is not None):
                raise ValueError("Chunked output projection currently supports PPO without FTPO or top-K distillation")
            ftpo_inputs = None
            if data.ftpo is not None:
                assert ftpo_normalization is not None
                ftpo_inputs = FTPOInputs(
                    compact_boundary_logits(
                        logits[..., : self.vocabulary_size], data.attention_mask, data.ftpo.chosen_mask
                    ),
                    data.ftpo,
                    boundary_values(sequences[:, -num_actions:], data.ftpo.chosen_mask),
                    ftpo_normalization,
                )
            # FTPO's logit margin and reference tether use unscaled model logits.
            if self._output_projection_chunk_size is None and data.ftpo is None and temperature != 1.0:
                logits.div_(temperature)

            candidates = None
            if self._output_projection_chunk_size is not None:
                token_logprobs, token_entropies = self._unpack_statistics(
                    logits, data.attention_mask.to(bool), packed_seq_params
                )
                if not self.cfg.trainer.algorithm.use_entropy_loss:
                    token_entropies = token_entropies.detach()
                action_log_probs = token_logprobs[:, -num_actions:]
            else:
                evidence = data.score_evidence if centering is not None else None
                response = self._response_logprobs(
                    logits,
                    sequences,
                    data.attention_mask,
                    num_actions,
                    packed_seq_params,
                    evidence.ids if evidence is not None else None,
                )
                action_log_probs = response.scores
                if centering is not None:
                    if response.selected_logprobs is None or evidence is None:
                        raise ValueError("score centering requires aligned current, pre-update and behavior scores")
                    candidates = CandidateScores(response.selected_logprobs, evidence.pre_update, evidence.behavior)

            structural = None
            if data.ftpo is not None and data.ftpo.weights is not None:
                params = ftpo_config(self.cfg.trainer.algorithm)
                if params is None or params.auxiliary_weight is None or ftpo_inputs is None:
                    raise ValueError("Separate structural weights require configured auxiliary FTPO")
                structural = FTPOAuxiliaryBatch(
                    ftpo_inputs, data.ftpo.weights, action_log_probs, params, params.auxiliary_weight
                )
                ftpo_inputs = None

            sparse_student_logprobs = self._distillation_student_logprobs(logits, data)

            # Without an entropy loss the entropy is a metric only. Computing it under no_grad
            # avoids saving two vocab-sized copies of the logits for backward on the last stage.
            if self._output_projection_chunk_size is None:
                with torch.set_grad_enabled(self.cfg.trainer.algorithm.use_entropy_loss):
                    token_entropies = self._token_entropies(logits, data.attention_mask.to(bool), packed_seq_params)
            teacher = None
            if data.distillation is not None:
                assert sparse_student_logprobs is not None
                teacher = TopKTeacherBatch(
                    data.distillation,
                    sparse_student_logprobs,
                    topk_loss_params(self.cfg.trainer.algorithm),
                    logits.shape[-1],
                )
            batch = build_objective_micro_batch(
                action_log_probs=action_log_probs,
                old_action_log_probs=old_action_log_probs,
                base_action_log_probs=base_action_log_probs,
                advantages=advantages,
                loss_mask=loss_mask,
                rollout_logprobs=rollout_action_logprobs,
                correction_weights=data.correction_weights,
                response_span_tags=response_span_tags,
                token_entropy=token_entropies[:, -num_actions - 1 : -1],
                think_token_weight=self.cfg.trainer.algorithm.think_token_weight,
                teacher=teacher,
                ftpo=ftpo_inputs,
                structural=structural,
                pair_roles=data.pair_roles,
                candidates=candidates,
            )
            objective = compute_policy_objective(
                batch,
                loss=self.policy_loss_fn,
                centering=centering,
                counts=counts,
                config=self.cfg.trainer.algorithm,
                loss_scale=scale,
                report_scale=scale,
            )
            if log_ratio_monitor is None:
                log_ratio_monitor = LogRatioMonitor(action_log_probs.device)
            log_ratio_monitor.add(action_log_probs, old_action_log_probs, loss_mask)
            completed_microbatches += 1

            metrics = {
                "final_loss": objective.optimization_loss.detach().item(),
                "policy_loss": objective.rows.policy.detach().item(),
                "policy_entropy": objective.rows.entropy.detach().item(),
                "policy_kl": objective.rows.kl.detach().item(),
            }
            metrics.update(objective.metrics)
            if completed_microbatches == len(micro_batches):
                # Token logprobs are already reconstructed across TP/CP, so pool across data-parallel ranks only.
                group = (
                    mpu.get_data_parallel_group(with_context_parallel=False)
                    if torch.distributed.is_initialized()
                    else None
                )
                metrics.update(log_ratio_monitor.metrics(gather_fn=partial(gather_ratio_tensor, group=group)))
            return objective.optimization_loss, metrics

        def forward_step(batch_iter, model):
            batch = next(batch_iter)

            with profiler.capture_forward() if profiler is not None else nullcontext():
                outputs, packed_seq_params = self._forward_micro_batch(
                    model,
                    batch.sequences,
                    batch.attention_mask,
                    batch.position_ids,
                    rollout_routed_experts=batch.rollout_routed_experts,
                    num_actions=batch.num_actions,
                    record_recompute=True,
                    temperature=temperature,
                )

            return outputs, partial(loss_func, data=batch, packed_seq_params=packed_seq_params)

        batch_generator = make_batch_generator(micro_batches, vpp_size=len(self.actor_module))

        timing = timings or PhaseBreakdown("ppo_train", enabled=False)
        with timing.span("megatron_forward_backward_scheduler"):
            metrics_list = forward_backward_func(
                forward_step_func=forward_step,
                data_iterator=batch_generator,
                model=self.actor_module,
                num_microbatches=len(micro_batches),
                seq_length=seq_len,
                micro_batch_size=micro_batch_size,
                forward_only=False,
            )

        if self.router_replay is not None:
            # Fail before the optimizer step: a non-empty FIFO or a masked row
            # that was not replayed means a layout bug, not a metric.
            self.router_replay.assert_drained()
            replay_metrics = self.router_replay.pop_metrics()
            if replay_metrics["hit_fraction"] != 1.0:
                raise ValueError(
                    f"router replay: hit_fraction {replay_metrics['hit_fraction']} != 1.0; "
                    "masked rows fell through to native routing"
                )
            if mpu.is_pipeline_last_stage(ignore_virtual=True):
                metrics_list[-1]["router_replay/hit_fraction"] = replay_metrics["hit_fraction"]
                metrics_list[-1]["router_replay/sentinel_fraction"] = replay_metrics["sentinel_fraction"]

        # broadcast metrics to all pp ranks
        if not mpu.is_pipeline_last_stage(ignore_virtual=True):
            metrics_list = [None] * len(micro_batches)
        with timing.span("megatron_pipeline_metric_broadcast"), torch.no_grad():
            torch.distributed.broadcast_object_list(
                metrics_list,
                src=mpu.get_pipeline_model_parallel_last_rank(),
                group=mpu.get_pipeline_model_parallel_group(),
            )

        return metrics_list
