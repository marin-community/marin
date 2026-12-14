# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SkyRL CPU half of differential.py. Keep JAX out of the vendored interpreter."""

import hashlib
import runpy
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig
from skyrl_train.config.objective_spec import CorrectionAction, LossReduction, OffPolicyCorrection, TokenRule
from skyrl_train.distributed.megatron.grug_muonh import (
    MegatronGrugMuonH,
    megatron_grug_expert_bank,
    megatron_grug_route,
)
from skyrl_train.models.grug_moe import (
    GRUG_ROUTER_RENORM_EPS,
    GRUG_ROUTING_RENORM_SUM,
    GrugMoeConfig,
    GrugMoeExperts,
    jax_top_k,
)
from skyrl_train.models.megatron_router_replay import MegatronRouterReplay, dense_replay_targets
from skyrl_train.objective.correction import compute_correction
from skyrl_train.objective.losses import PolicyLossInputs, ppo_policy_loss
from skyrl_train.objective.reduction import WeightCounts, reduce_to_step

from experiments.post_training.mochi_levanter.differential_batch import (
    STEPS,
    TEMPERATURE,
    FrozenBatch,
)
from experiments.post_training.mochi_levanter.optimizer import MuonHSettings

# SkyRL main has no score-centering objective. Only accept the precise #11066 source.
_CENTERING_SHA256 = "401a87e49ef10bec3fc5a0773cce6b6f5dbd670a6bd7087ebf3e2ddfc118ce45"


class _RoutedExperts(torch.nn.Module):
    """Run SkyRL's eager expert reference with views into the fused Megatron parameters."""

    def __init__(self, config):
        super().__init__()
        self.experts = GrugMoeExperts(config)

    def forward(self, hidden, routes, weights):
        return self.experts.forward_eager(hidden, routes, weights)


def _optimizers(params, settings: MuonHSettings):
    groups, banks, adam = [], {}, []
    for name, parameter in params.items():
        route = megatron_grug_route(name, parameter)
        if route == "adam":
            adam.append(parameter)
            continue
        groups.append({"params": [parameter], "optimizer": route})
        bank = megatron_grug_expert_bank(name)
        if bank is not None and settings.expert_normalization == "all_experts":
            banks[parameter] = bank
    betas = (settings.beta1, settings.beta2)
    return MegatronGrugMuonH(
        groups,
        lr=settings.learning_rate,
        betas=betas,
        momentum=settings.momentum,
        nesterov=settings.nesterov,
        ns_steps=settings.backend_steps,
        eps=settings.epsilon,
        muon_eps=settings.muon_epsilon,
        offload_momentum=settings.offload_momentum,
        qkv_split_shapes=(8, 4, 4),
        parameter_banks=banks,
    ), torch.optim.Adam(adam, lr=settings.adam_lr, betas=betas, eps=settings.epsilon)


def _loss(scores, batch, correction):
    current = scores[..., 0]
    old = current.detach()
    actions = batch.tokens[:, -batch.mask.shape[1] :]
    behavior = batch.behavior.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)
    inputs = PolicyLossInputs(current, old, behavior, batch.advantages, batch.mask)
    config = DictConfig({"eps_clip_low": 0.2, "eps_clip_high": 0.2})
    policy = ppo_policy_loss(inputs, config)
    rule = OffPolicyCorrection("tis", (TokenRule(CorrectionAction.TRUNCATE, high=2.0),))
    tis = compute_correction(old, behavior, batch.mask, rule)
    values = policy.values * tis.weights
    if correction is not None:
        head = scores[..., 1:]
        values = values + correction(
            head,
            head.detach(),
            batch.behavior.gather(-1, batch.candidates.long()),
            batch.advantages,
            batch.mask,
            tis_cap=2.0,
            eps_clip_low=config.eps_clip_low,
            eps_clip_high=config.eps_clip_high,
        )
    return reduce_to_step(
        values,
        batch.mask,
        WeightCounts(batch.mask.sum().item(), len(batch.mask)),
        LossReduction.TOKEN_MEAN,
        max_seq_len=batch.tokens.shape[1],
        nonzero_advantage_rows=len(batch.mask),
    )


def megatron_steps(batch: FrozenBatch[torch.Tensor], centering_reference: Path | None, settings: MuonHSettings):
    """Use actual replay, token PPO, TIS and Megatron optimizer with a local routed layer."""
    correction = None
    if centering_reference is not None:
        if hashlib.sha256(centering_reference.read_bytes()).hexdigest() != _CENTERING_SHA256:
            raise ValueError("The supplied score_centering.py is not the #11066 reference")
        correction = runpy.run_path(str(centering_reference))["ppo_tis_score_centering_correction"]
    b, length, width = batch.hidden.shape
    actions = batch.mask.shape[1]
    experts, topk = len(batch.bias), batch.routes.shape[-1]
    full, captured = dense_replay_targets(batch.routes, b, length, actions)
    replay = MegatronRouterReplay([0], recompute_enabled=False)
    model = _RoutedExperts(
        GrugMoeConfig(
            hidden_size=width,
            intermediate_size=batch.w_up.shape[-1],
            num_local_experts=experts,
            num_experts_per_tok=topk,
        )
    )
    router = torch.nn.Parameter(batch.router.T.contiguous())
    head = torch.nn.Parameter(batch.output_proj.T.contiguous())
    fused = [torch.nn.Parameter(torch.cat((gate.T, up.T))) for gate, up in zip(batch.w_gate, batch.w_up, strict=True)]
    down = [torch.nn.Parameter(w.T.contiguous()) for w in batch.w_down]
    params = {"decoder.layers.0.mlp.router.weight": router, "output_layer.weight": head}
    for index, bank in enumerate((fused, down), 1):
        for expert, weight in enumerate(bank):
            params[f"decoder.layers.0.mlp.experts.linear_fc{index}.weight{expert}"] = weight
    muon, adam = _optimizers(params, settings)

    def canonical(values):
        gate, up = torch.stack([values(w) for w in fused]).chunk(2, dim=1)
        return {
            "router": values(router).T,
            "w_gate": gate.mT,
            "w_up": up.mT,
            "w_down": torch.stack([values(w) for w in down]).mT,
            "output_proj": values(head).T,
        }

    def forward():
        hidden = batch.hidden.flatten(0, 1)
        logits = torch.nn.functional.linear(hidden, router)
        replay.begin_forward({0: full.reshape(-1, topk)}, captured.flatten())
        _, selected = replay.get_replay_topk(
            0,
            logits + batch.bias,
            topk,
            default_compute_topk=lambda x, k, **kwargs: jax_top_k(x, k),
        )
        replay.end_forward()
        # GrugTopKRouter.routing in grug_megatron.py selects on biased logits
        # but recomputes differentiable combine weights from the live unbiased logits.
        weights = logits.gather(1, selected).sigmoid()
        weights = weights * (GRUG_ROUTING_RENORM_SUM / (weights.sum(-1, keepdim=True) + GRUG_ROUTER_RENORM_EPS))
        matrices = canonical(lambda x: x)
        views = {
            "experts.gate_proj.weight": matrices["w_gate"].mT,
            "experts.up_proj.weight": matrices["w_up"].mT,
            "experts.down_proj.weight": matrices["w_down"].mT,
        }
        routed = torch.func.functional_call(model, views, (hidden, selected, weights), strict=True).reshape(
            b, length, width
        )
        logits = torch.nn.functional.linear(routed[:, -actions - 1 : -1], head) / TEMPERATURE
        ids = batch.tokens[:, -actions:, None]
        if correction is not None:
            ids = torch.cat((ids, batch.candidates), dim=-1)
        return logits.log_softmax(-1).gather(-1, ids.long()), routed

    result = {"routes": full.numpy()}
    for step in range(1, STEPS + 1):
        muon.zero_grad()
        adam.zero_grad()
        scores, routed = forward()
        loss = _loss(scores, batch, correction)
        loss.backward()
        before = canonical(lambda p: p.detach().clone())
        for name, grad in canonical(lambda p: p.grad).items():
            # Megatron consumes gradients in place.
            result[f"{step}.grad.{name}"] = grad.numpy().copy()
        muon.step()
        adam.step()
        for name, param in canonical(lambda p: p.detach()).items():
            result[f"{step}.delta.{name}"] = (param - before[name]).numpy()
        result[f"{step}.loss"] = loss.detach().numpy()
        result[f"{step}.routed"] = routed.detach().numpy()
        result[f"{step}.scores"] = scores.detach().numpy()
    with torch.no_grad():
        result["final"] = forward()[0].numpy()
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    with np.load(sys.argv[1], allow_pickle=False) as arrays:
        inputs = FrozenBatch(*(torch.from_numpy(arrays[name]) for name in FrozenBatch._fields))
        settings = MuonHSettings(**{field.name: arrays[field.name].item() for field in fields(MuonHSettings)})
    reference = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    np.savez(sys.argv[2], **megatron_steps(inputs, reference, settings))
