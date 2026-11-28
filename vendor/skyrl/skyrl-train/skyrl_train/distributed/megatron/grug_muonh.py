# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grug MuonH and AdamH updates for Megatron's FP32 master parameters.

The BF16 Newton--Schulz transform is adapted from NVIDIA NeMo
Emerging-Optimizers at 6ef41445b246d2c64c2e6f82cc56fbc9c9c07937.
"""

import math
import re
from collections.abc import Iterable, Sequence
from enum import StrEnum
from typing import Any, Literal

import torch
import torch.distributed as dist
from torch import Tensor
from torch.optim import Optimizer

type MegatronGrugRoute = Literal["grug_muonh", "grug_muonh_qkv", "grug_muonh_gate_up", "grug_adamh", "adam"]


class GrugUpdateGroup(StrEnum):
    """Parameter groups whose relative update a MuonH policy logs; Adam-routed parameters have none."""

    ATTENTION = "attention"
    EXPERT_BANKS = "expert_banks"
    SHARED_DENSE_MLP = "shared_dense_mlp"
    # The MuonH projections of the gated norms; the norm gains are Adam-routed.
    GATED_NORM_PROJECTIONS = "gated_norm_projections"
    # The AdamH readout; the token embedding is Adam-routed.
    OUTPUT_PROJ = "output_proj"


# Local sums per update group for one step: [sum ||W_{t+1} - W_t||_F^2, sum ||W_t||_F^2].
type UpdateNorms = dict[GrugUpdateGroup, Tensor]
_GATED_NORM_MODULES = ("embed_norm", "final_layernorm", "input_layernorm", "pre_mlp_layernorm")
_DIRECTION_SCRATCH_BYTES = 16 * 1024 * 1024

_QUINTIC_COEFFICIENTS = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)
# JAX's weak scalar coefficients are converted to the matrix's BF16 dtype.
# Torch otherwise multiplies using the unrounded Python scalar in FP32.
_BF16_QUINTIC_COEFFICIENTS = torch.tensor(_QUINTIC_COEFFICIENTS, dtype=torch.bfloat16, device="cpu").tolist()
_HYPERBALL_EPS = 1e-10


def _muon_direction(matrix: Tensor, *, steps: int, eps: float) -> Tensor:
    """Return Marin's BF16 quintic direction with its matrix shape scale."""
    original_dtype = matrix.dtype
    x = matrix.to(torch.bfloat16)
    # Hero's compiled JAX norm accumulates squares in FP32, rounds the sum
    # to BF16, then takes sqrt. vector_norm rounds only after sqrt instead.
    norm = x.float().square_().sum(dim=(-2, -1), keepdim=True).to(torch.bfloat16).sqrt_()
    x = x / (norm + eps)
    # Linear weights are transposed relative to Levanter. Break square ties in
    # the opposite direction so BF16 contractions use the same orientation.
    transposed = x.shape[-2] >= x.shape[-1]
    if transposed:
        x = x.mT
    for index in range(steps):
        a, b, c = _BF16_QUINTIC_COEFFICIENTS[index % len(_BF16_QUINTIC_COEFFICIENTS)]
        gram = x @ x.mT
        polynomial = b * gram + c * (gram @ gram)
        x = a * x + polynomial @ x
    if transposed:
        x = x.mT
    # PyTorch Linear matrices are (fan_out, fan_in); Marin stores the transpose.
    rows, columns = matrix.shape[-2:]
    return x.to(original_dtype).mul_(max(1.0, rows / columns) ** 0.5)


def _matrix_norm(value: Tensor) -> Tensor:
    return torch.linalg.vector_norm(value, dim=(-2, -1), keepdim=True, dtype=torch.float32).square_().sqrt_()


def _squared_norm(value: Tensor) -> Tensor:
    """Return ||value||_F^2 from row norms.

    A single FP32 accumulation over a few million elements is accurate only to about 1e-4 on CPU.
    Each row is still one FP32 accumulation, so a row of millions of elements keeps that error;
    Grug weights have rows of at most tens of thousands.
    """
    return torch.linalg.vector_norm(value, dim=-1).square().sum()


def _squared_distance(left: Tensor, right: Tensor) -> Tensor:
    """Return ||left - right||_F^2, materializing the difference a few rows at a time."""
    rows_per_chunk = max(1, _DIRECTION_SCRATCH_BYTES // (left[0].numel() * left.element_size()))
    return torch.stack(
        [
            _squared_norm(left[start : start + rows_per_chunk] - right[start : start + rows_per_chunk])
            for start in range(0, left.shape[0], rows_per_chunk)
        ]
    ).sum()


def _matrix_step_(
    parameter: Tensor,
    direction: Tensor,
    *,
    lr: float,
    ns_steps: int | None = None,
    muon_eps: float = 1e-8,
    clamp_final_norm: bool,
    update_square: Tensor | None = None,
) -> None:
    """Apply HyperBall to each complete matrix, consuming direction as scratch.

    When given, ``update_square`` accumulates the applied update's squared Frobenius norm.
    """
    if ns_steps is not None:
        direction = _muon_direction(direction, steps=ns_steps, eps=muon_eps)
    parameter_norm = _matrix_norm(parameter)
    direction_norm = _matrix_norm(direction).clamp_min_(_HYPERBALL_EPS)
    direction.mul_(parameter_norm / direction_norm).mul_(-lr).add_(parameter)
    candidate_norm = _matrix_norm(direction)
    if clamp_final_norm:
        candidate_norm.clamp_min_(_HYPERBALL_EPS)
    direction.mul_(parameter_norm / candidate_norm)
    if update_square is not None:
        update_square.add_(_squared_distance(direction, parameter))
    parameter.copy_(direction)


def _is_gated_norm_projection(lower: str) -> bool:
    return "gated_norm" in lower or (
        lower.endswith((".down_proj.weight", ".up_proj.weight"))
        and any(f"{norm}." in lower for norm in _GATED_NORM_MODULES)
    )


def megatron_grug_route(name: str, parameter: Tensor) -> MegatronGrugRoute:
    """Classify Megatron's fused parameter names using the Grug recipe."""
    lower = name.lower()
    if _is_gated_norm_projection(lower):
        return "grug_muonh"
    if "output_layer.weight" in lower or "output_proj" in lower or "lm_head" in lower:
        return "grug_adamh"
    if (
        "embed" in lower
        or "sconv" in lower
        or "attn_gate" in lower
        or ".router." in lower
        or lower.startswith("router.")
    ):
        return "adam"
    if lower.endswith("linear_qkv.weight"):
        return "grug_muonh_qkv"
    if "linear_fc1.weight" in lower and (".experts." in lower or ".shared_experts." in lower):
        return "grug_muonh_gate_up"
    return "grug_muonh" if parameter.ndim in (2, 3) else "adam"


def megatron_grug_update_group(name: str, parameter: Tensor) -> GrugUpdateGroup | None:
    """Name the relative-update group of a parameter; Adam-routed parameters have none."""
    route = megatron_grug_route(name, parameter)
    lower = name.lower()
    if route == "adam":
        return None
    if route == "grug_adamh":
        return GrugUpdateGroup.OUTPUT_PROJ
    if _is_gated_norm_projection(lower):
        return GrugUpdateGroup.GATED_NORM_PROJECTIONS
    if ".mlp.experts." in lower:
        return GrugUpdateGroup.EXPERT_BANKS
    if ".self_attention." in lower:
        return GrugUpdateGroup.ATTENTION
    if ".mlp." in lower:
        return GrugUpdateGroup.SHARED_DENSE_MLP
    raise ValueError(f"No relative-update group for MuonH parameter: {name}")


def megatron_grug_update_groups(model_chunks: Iterable[torch.nn.Module]) -> dict[Tensor, GrugUpdateGroup]:
    """Map the MuonH and AdamH parameters of the model chunks to their relative-update group."""
    return {
        parameter: update_group
        for chunk in model_chunks
        for name, parameter in chunk.named_parameters()
        if (update_group := megatron_grug_update_group(name, parameter)) is not None
    }


def megatron_grug_expert_bank(name: str) -> str | None:
    """Identify a routed projection; reject unsupported routed expert names."""
    match = re.fullmatch(r"(.*\.mlp\.experts\.(?:experts\.)?linear_fc[12])\.weight\d*", name)
    if match is None and ".mlp.experts." in name:
        raise ValueError(f"Unsupported routed expert parameter for whole-bank normalization: {name}")
    return match[1] if match is not None else None


def megatron_grug_parameter_banks(model_chunks: Iterable[torch.nn.Module]) -> dict[Tensor, str]:
    """Map trainable routed projections to banks, qualified by chunk because virtual stages repeat local names."""
    return {
        parameter: f"{chunk_index}.{bank}"
        for chunk_index, chunk in enumerate(model_chunks)
        for name, parameter in chunk.named_parameters()
        if parameter.requires_grad and (bank := megatron_grug_expert_bank(name)) is not None
    }


def _expert_bank_step_(
    matrices: list[tuple[Tensor, Tensor, Tensor | None]], *, lr: float, expert_parallel_group: dist.ProcessGroup | None
) -> None:
    """Update a routed bank on one Frobenius sphere; consume its directions.

    Each entry is a local matrix, its direction and an optional update-norm accumulator.
    """
    # Reduce norm scalars across expert owners without gathering their matrices.
    norms = torch.stack(
        [
            torch.stack([_matrix_norm(value).square().sum() for value, _, _ in matrices]).sum(),
            torch.stack([_matrix_norm(direction).square().sum() for _, direction, _ in matrices]).sum(),
        ]
    )
    if expert_parallel_group is not None:
        dist.all_reduce(norms, group=expert_parallel_group)
    parameter_norm, direction_norm = norms.sqrt().unbind()
    scale = parameter_norm / direction_norm.clamp_min(_HYPERBALL_EPS)
    for parameter, direction, _ in matrices:
        direction.mul_(scale).mul_(-lr).add_(parameter)
    candidate_norm = torch.stack([_matrix_norm(direction).square().sum() for _, direction, _ in matrices]).sum()
    if expert_parallel_group is not None:
        dist.all_reduce(candidate_norm, group=expert_parallel_group)
    scale = parameter_norm / candidate_norm.sqrt().clamp_min_(_HYPERBALL_EPS)
    for parameter, direction, update_square in matrices:
        direction.mul_(scale)
        if update_square is not None:
            update_square.add_(_squared_distance(direction, parameter))
        parameter.copy_(direction)


def _muon_update_(
    parameter: Tensor,
    direction: Tensor,
    *,
    lr: float,
    ns_steps: int,
    eps: float,
    route: MegatronGrugRoute,
    qkv_split_shapes: tuple[int, int, int],
    update_square: Tensor | None,
) -> None:
    """Update complete logical matrices, gathering Q/K/V across all KV groups.

    A fused QKV tensor holds interleaved groups, but each Q, K or V projection
    is one matrix for Newton--Schulz and HyperBall. Gate/up halves are separate
    matrices. Parameters are updated in place; direction may be consumed.
    """
    if route == "grug_muonh_qkv":
        if parameter.ndim != 2 or parameter.shape[0] % sum(qkv_split_shapes):
            raise ValueError(f"Unexpected fused QKV shape: {tuple(parameter.shape)}")
        groups = parameter.shape[0] // sum(qkv_split_shapes)
        parameter_view = parameter.view(groups, sum(qkv_split_shapes), parameter.shape[1])
        direction_view = direction.view_as(parameter_view)
        for parameter_part, direction_part in zip(
            parameter_view.split(qkv_split_shapes, dim=1), direction_view.split(qkv_split_shapes, dim=1)
        ):
            # A single QKV group can leave the split contiguous, so contiguous()
            # would alias parameter_part and make the write-back overlap.
            logical_parameter = parameter_part.reshape(-1, parameter.shape[1]).clone()
            logical_direction = direction_part.reshape_as(logical_parameter).contiguous()
            _matrix_step_(
                logical_parameter,
                logical_direction,
                lr=lr,
                ns_steps=ns_steps,
                muon_eps=eps,
                clamp_final_norm=True,
                update_square=update_square,
            )
            parameter_part.copy_(logical_parameter.view_as(parameter_part))
        return

    if route == "grug_muonh_gate_up":
        if parameter.ndim not in (2, 3) or parameter.shape[-2] % 2:
            raise ValueError(f"Unexpected fused gate/up shape: {tuple(parameter.shape)}")
        for parameter_part, direction_part in zip(parameter.chunk(2, dim=-2), direction.chunk(2, dim=-2)):
            _matrix_step_(
                parameter_part,
                direction_part,
                lr=lr,
                ns_steps=ns_steps,
                muon_eps=eps,
                clamp_final_norm=True,
                update_square=update_square,
            )
        return

    _matrix_step_(
        parameter,
        direction,
        lr=lr,
        ns_steps=ns_steps,
        muon_eps=eps,
        clamp_final_norm=True,
        update_square=update_square,
    )


def _adamh_direction_in_grad_(
    gradient: Tensor, exp_avg: Tensor, exp_avg_sq: Tensor, *, step: int, betas: tuple[float, float], eps: float
) -> None:
    """Reuse the consumed FP32 gradient for AdamH's direction, with bounded scratch."""
    beta1, beta2 = betas
    bias1 = 1 - beta1**step
    bias2 = 1 - beta2**step
    row_bytes = gradient[0].numel() * gradient.element_size()
    rows_per_chunk = max(1, _DIRECTION_SCRATCH_BYTES // row_bytes)
    for start in range(0, gradient.shape[0], rows_per_chunk):
        end = start + rows_per_chunk
        direction_chunk = gradient[start:end]
        direction_chunk.copy_(exp_avg[start:end]).div_(bias1)
        denominator = exp_avg_sq[start:end].clone().div_(bias2).sqrt_().add_(eps)
        direction_chunk.div_(denominator)
        del denominator


def _offloaded_muon_direction_in_grad_(gradient: Tensor, momentum: Tensor, *, beta: float, nesterov: bool) -> None:
    """Update CPU momentum in bounded GPU chunks, leaving the direction in the consumed gradient."""
    if not gradient.is_contiguous():
        raise ValueError("Offloaded MuonH requires contiguous FP32 master gradients")
    gradient_flat = gradient.view(-1)
    momentum_flat = momentum.view(-1)
    elements_per_chunk = max(1, _DIRECTION_SCRATCH_BYTES // gradient.element_size())
    for start in range(0, gradient_flat.numel(), elements_per_chunk):
        gradient_chunk = gradient_flat[start : start + elements_per_chunk]
        momentum_chunk = momentum_flat[start : start + elements_per_chunk]
        scratch = torch.empty_like(gradient_chunk)
        scratch.copy_(momentum_chunk)
        scratch.mul_(beta).add_(gradient_chunk)
        momentum_chunk.copy_(scratch)
        if nesterov:
            gradient_chunk.add_(scratch, alpha=beta)
        else:
            gradient_chunk.copy_(scratch)
        del scratch


class MegatronGrugMuonH(Optimizer):
    """Flat optimizer state for Megatron's mixed-precision and sharded checkpoint wrappers.

    Megatron creates a separate instance per optimizer route and expert-parallel
    group. Its standard Adam path owns the remaining parameters.

    Parameters labeled in ``update_groups`` contribute to ``update_norms``, which
    each step refills with this rank's sums for those parameters.
    """

    def __init__(
        self,
        params: Iterable[dict[str, Any]],
        *,
        lr: float,
        betas: tuple[float, float],
        momentum: float,
        nesterov: bool,
        ns_steps: int,
        eps: float,
        muon_eps: float,
        qkv_split_shapes: tuple[int, int, int],
        offload_momentum: bool = False,
        parameter_banks: dict[Tensor, str] | None = None,
        expert_parallel_group: dist.ProcessGroup | None = None,
        update_groups: dict[Tensor, GrugUpdateGroup] | None = None,
    ) -> None:
        self.qkv_split_shapes = qkv_split_shapes
        self.offload_momentum = offload_momentum
        self.expert_parallel_group = expert_parallel_group
        super().__init__(
            params,
            defaults={
                "lr": lr,
                "betas": betas,
                "momentum": momentum,
                "nesterov": nesterov,
                "ns_steps": ns_steps,
                "eps": eps,
                "muon_eps": muon_eps,
                "weight_decay": 0.0,
            },
        )
        # Megatron replaces BF16 tensors with FP32 masters after construction,
        # preserving parameter/group order. Keep labels outside checkpointed
        # param_groups: their local lists differ between PP/EP ranks.
        banks = parameter_banks or {}
        self.parameter_bank_ids = [
            [banks.get(parameter) for parameter in group["params"]] for group in self.param_groups
        ]
        labels = update_groups or {}
        self.parameter_update_groups = [
            [labels.get(parameter) for parameter in group["params"]] for group in self.param_groups
        ]
        self.update_norms: UpdateNorms = {}

    def initialize_state(self) -> None:
        """Materialize all moments before Megatron builds a checkpoint load template."""
        for group in self.param_groups:
            route = group.get("optimizer", "grug_muonh")
            for parameter in group["params"]:
                state = self.state[parameter]
                if route == "grug_adamh":
                    if "step" not in state:
                        state["step"] = torch.zeros((), dtype=torch.int64, device=parameter.device)
                    if "exp_avg" not in state:
                        state["exp_avg"] = torch.zeros_like(parameter)
                    if "exp_avg_sq" not in state:
                        state["exp_avg_sq"] = torch.zeros_like(parameter)
                else:
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = (
                            torch.zeros(
                                parameter.shape, dtype=parameter.dtype, device="cpu", pin_memory=parameter.is_cuda
                            )
                            if self.offload_momentum
                            else torch.zeros_like(parameter)
                        )

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if not self.offload_momentum:
            super().load_state_dict(state_dict)
            return
        # PyTorch moves per-parameter state to the parameter's GPU on load.
        # Keep Muon moments on CPU without ever materializing that GPU copy.
        saved_momenta = {}
        stripped_state = {}
        for parameter_id, values in state_dict["state"].items():
            if "momentum_buffer" in values:
                saved_momenta[parameter_id] = values["momentum_buffer"]
                stripped_state[parameter_id] = {key: value for key, value in values.items() if key != "momentum_buffer"}
            else:
                stripped_state[parameter_id] = values
        existing = {parameter: values.get("momentum_buffer") for parameter, values in self.state.items()}
        super().load_state_dict({**state_dict, "state": stripped_state})
        for saved_group, current_group in zip(state_dict["param_groups"], self.param_groups, strict=True):
            for parameter_id, parameter in zip(saved_group["params"], current_group["params"], strict=True):
                if parameter_id not in saved_momenta:
                    continue
                saved = saved_momenta[parameter_id]
                buffer = existing.get(parameter)
                if buffer is None or buffer.shape != saved.shape:
                    buffer = torch.empty(saved.shape, dtype=parameter.dtype, device="cpu", pin_memory=parameter.is_cuda)
                buffer.copy_(saved)
                self.state[parameter]["momentum_buffer"] = buffer

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.update_norms.clear()
        expert_banks: dict[tuple[str, int], tuple[float, list[tuple[Tensor, Tensor, Tensor | None]]]] = {}
        for group, bank_ids, update_groups in zip(
            self.param_groups, self.parameter_bank_ids, self.parameter_update_groups, strict=True
        ):
            route = group.get("optimizer", "grug_muonh")
            if route not in ("grug_muonh", "grug_muonh_qkv", "grug_muonh_gate_up", "grug_adamh"):
                raise ValueError(f"Unsupported Grug Megatron optimizer route: {route}")
            for parameter, bank_id, update_group in zip(group["params"], bank_ids, update_groups, strict=True):
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError("Grug MuonH/AdamH does not support sparse gradients")
                if parameter.ndim not in (2, 3):
                    raise RuntimeError(f"Grug MuonH/AdamH received rank-{parameter.ndim} parameter")
                state = self.state[parameter]
                if not state:
                    self.initialize_state()
                update_square = None
                if update_group is not None:
                    norms = self.update_norms.setdefault(update_group, parameter.new_zeros(2))
                    norms[1].add_(_squared_norm(parameter))
                    update_square = norms[0]

                if route == "grug_adamh":
                    beta1, beta2 = group["betas"]
                    state["step"].add_(1)
                    state["exp_avg"].mul_(beta1).add_(gradient, alpha=1 - beta1)
                    state["exp_avg_sq"].mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                    step = int(state["step"].item())
                    _adamh_direction_in_grad_(
                        gradient,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        step=step,
                        betas=(beta1, beta2),
                        eps=group["eps"],
                    )
                    _matrix_step_(
                        parameter, gradient, lr=group["lr"], clamp_final_norm=False, update_square=update_square
                    )
                    continue

                momentum_buffer = state["momentum_buffer"]
                if momentum_buffer.device.type == "cpu" and gradient.is_cuda:
                    _offloaded_muon_direction_in_grad_(
                        gradient, momentum_buffer, beta=group["momentum"], nesterov=group["nesterov"]
                    )
                    direction = gradient
                else:
                    momentum_buffer.mul_(group["momentum"]).add_(gradient)
                    direction = (
                        gradient.add_(momentum_buffer, alpha=group["momentum"])
                        if group["nesterov"]
                        else gradient.copy_(momentum_buffer)
                    )
                if bank_id is not None:
                    parts = (
                        zip(parameter.chunk(2, dim=-2), direction.chunk(2, dim=-2), strict=True)
                        if route == "grug_muonh_gate_up"
                        else [(parameter, direction)]
                    )
                    for part_index, (parameter_part, direction_part) in enumerate(parts):
                        direction_part.copy_(
                            _muon_direction(direction_part, steps=group["ns_steps"], eps=group["muon_eps"])
                        )
                        _, matrices = expert_banks.setdefault((bank_id, part_index), (group["lr"], []))
                        matrices.append((parameter_part, direction_part, update_square))
                    continue
                _muon_update_(
                    parameter,
                    direction,
                    lr=group["lr"],
                    ns_steps=group["ns_steps"],
                    eps=group["muon_eps"],
                    route=route,
                    qkv_split_shapes=self.qkv_split_shapes,
                    update_square=update_square,
                )
        for key in sorted(expert_banks):
            lr, matrices = expert_banks[key]
            _expert_bank_step_(matrices, lr=lr, expert_parallel_group=self.expert_parallel_group)
        return loss


def grug_relative_updates(
    sources: Sequence[tuple[UpdateNorms, dist.ProcessGroup | None]], device: torch.device
) -> dict[GrugUpdateGroup, float]:
    """Return ||W_{t+1} - W_t||_F / ||W_t||_F for each update group over the latest step.

    Each source holds one optimizer's local sums and the process group over which summing them
    counts every parameter once, which is Megatron's gradient-norm group for that optimizer. Every
    rank passes the same sources in the same order. Groups without parameters are omitted.
    """
    update_groups = list(GrugUpdateGroup)
    totals = torch.zeros(len(update_groups), 2, device=device)
    for norms, group in sources:
        local = torch.zeros_like(totals)
        for update_group, sums in norms.items():
            local[update_groups.index(update_group)] += sums
        if group is not None:
            dist.all_reduce(local, group=group)
        totals += local
    return {
        update_group: math.sqrt(update / weight)
        for update_group, (update, weight) in zip(update_groups, totals.tolist(), strict=True)
        if weight > 0
    }
