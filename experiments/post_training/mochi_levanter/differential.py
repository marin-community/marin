# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reduced CPU differential for routed Mochi PPO.

Run with JAX_PLATFORMS=cpu uv run --frozen --no-sync python -m
experiments.post_training.mochi_levanter.differential from the repository root.
The second interpreter is the vendored SkyRL CPU environment. To also test
score centering, supply --centering-reference pointing at #11066's score_centering.py.

Compare a routed layer and projection in FP32 with BF16 Newton-Schulz. This
isolates replay, PPO and optimizer arithmetic. It excludes attention, the
distributed Megatron forward, GPU kernels and any rollout reward measurement.

Each update takes fresh detached old scores, as in single-pass training.
The "delta" comparisons include gradient drift. The "matched" comparisons
feed Megatron's exact gradients through a separate copy of Hero's optimizer.
"""

import argparse
import json
import os
import subprocess
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from experiments.grug.moe_hero_ep.model import GrugModelConfig, MoEMLP, _flatten_tokens, _LayerReplay
from experiments.post_training.mochi_levanter.differential_batch import (
    GROUPS,
    OPTIMIZER,
    STEPS,
    TEMPERATURE,
    FrozenBatch,
    frozen_batch,
)
from experiments.post_training.mochi_levanter.hero_optimizer import hero_optimizer
from experiments.post_training.mochi_levanter.objective import (
    HeadScores,
    PolicyConfig,
    policy_token_losses,
    selected_logprobs,
)
from experiments.post_training.mochi_levanter.optimizer import MuonHSettings
from experiments.post_training.mochi_levanter.replay import ReplayRow, pack_replay

_ROOT = Path(__file__).resolve().parents[3]
_SKYRL = _ROOT / "vendor" / "skyrl"
_SKYRL_PYTHON = _SKYRL / ".venv" / "bin" / "python"


def _hero_batch(data: FrozenBatch, config: GrugModelConfig, centered: bool):
    actions = data.tokens[:, -data.mask.shape[1] :]
    behavior = np.take_along_axis(data.behavior, actions[..., None], axis=-1)[..., 0]
    head = np.take_along_axis(data.behavior, data.candidates, axis=-1)
    rows = [
        ReplayRow(
            tokens,
            data.mask[i],
            advantages=data.advantages[i],
            rollout_logprobs=behavior[i],
            replay_experts=data.routes[i],
            score_topk_indices=data.candidates[i] if centered else None,
            score_behavior_logprobs=head[i] if centered else None,
        )
        for i, tokens in enumerate(data.tokens)
    ]
    return pack_replay(rows, sequence_length=data.tokens.shape[1], batch_multiple=1, model=config)


def _hero_groups(params):
    layer = jax.tree.map(lambda x: x[0], params["mlp"])
    return {
        "router": layer.router,
        "w_gate": layer.expert_mlp.w_gate,
        "w_up": layer.expert_mlp.w_up,
        "w_down": layer.expert_mlp.w_down,
        "output_proj": params["output_proj"],
    }


def hero_steps(
    data: FrozenBatch[np.ndarray],
    *,
    centered: bool,
    optimizer_reference: dict[str, np.ndarray] | None = None,
    settings: MuonHSettings = OPTIMIZER,
) -> dict[str, np.ndarray]:
    """Apply three real Hero optimizer steps to identical rollout evidence."""
    axes = ("replica_dcn", "data", "expert", "context", "model")
    mesh = Mesh(np.asarray(jax.devices("cpu")[:1]).reshape((1,) * 5), axes, axis_types=(AxisType.Explicit,) * 5)
    config = GrugModelConfig(
        vocab_size=data.output_proj.shape[1],
        hidden_dim=data.hidden.shape[-1],
        intermediate_dim=data.w_up.shape[-1],
        num_experts=data.router.shape[-1],
        num_experts_per_token=data.routes.shape[-1],
        num_layers=1,
        moe_implementation="fixed_all_to_all",
        capacity_factor=4.0,
        report_capacity_overflow=True,
    )
    policy = PolicyConfig(temperature=TEMPERATURE)
    optimizer = replace(hero_optimizer(settings), use_syrk=False).build(STEPS)
    packed = _hero_batch(data, config, centered)
    with jax.set_mesh(mesh):
        shard = NamedSharding(mesh, P())
        stream = NamedSharding(mesh, P(("replica_dcn", "data", "expert"), None))
        batch = jax.device_put(packed, stream)
        hidden = jax.device_put(data.hidden, shard)
        mlp = MoEMLP.init(config, key=jax.random.key(0))

        def from_groups(groups, bias):
            experts = replace(mlp.expert_mlp, w_gate=groups["w_gate"], w_up=groups["w_up"], w_down=groups["w_down"])
            layer = replace(mlp, router=groups["router"], router_bias=bias, expert_mlp=experts)
            # Preserve the scanned layer dimension for the 4-D expert optimizer path.
            stacked = jax.tree.map(lambda x: x[None], layer)
            return jax.device_put({"mlp": stacked, "output_proj": groups["output_proj"]}, shard)

        params = from_groups(data._asdict(), data.bias)
        state = optimizer.init(params)
        control, control_state = params, state

        def loss(weights):
            ids = _flatten_tokens(batch.replay_experts[:, :, 0])
            replay = _LayerReplay(ids, jnp.any(ids != 0, axis=-1, keepdims=True))
            layer = jax.tree.map(lambda x: x[0], weights["mlp"])
            routed, stats = layer(hidden, batch.segment_ids >= 0, replay)
            targets = jnp.roll(batch.tokens, -1, axis=1)[..., None]
            if centered:
                targets = jnp.concatenate([targets, batch.score_topk_indices], axis=-1)
            scores = selected_logprobs(
                routed, weights["output_proj"], targets, loss_mask=batch.loss_mask, temperature=policy.temperature
            )
            total = jnp.sum(
                policy_token_losses(
                    scores[..., 0],
                    advantages=batch.advantages,
                    loss_mask=batch.loss_mask,
                    rollout_logprobs=batch.rollout_logprobs,
                    old_logprobs=None,
                    correction_weights=None,
                    config=policy,
                    head=HeadScores(scores[..., 1:], batch.score_behavior_logprobs) if centered else None,
                )
            )
            return total / batch.loss_mask.sum(), (scores, routed, stats["capacity_overflow"])

        def apply(weights, opt_state, gradients):
            updates, opt_state = optimizer.update(gradients, opt_state, weights)
            return optax.apply_updates(weights, updates), opt_state

        control_step = jax.jit(apply)

        @jax.jit
        def train(weights, opt_state):
            (value, aux), gradients = jax.value_and_grad(loss, has_aux=True)(weights)
            return *apply(weights, opt_state, gradients), value, aux, gradients

        assert packed.replay_experts is not None
        result: dict[str, np.ndarray] = {"routes": packed.replay_experts}
        for step in range(1, STEPS + 1):
            before = _hero_groups(params)
            params, state, value, (scores, routed, drops), gradients = train(params, state)
            if int(drops) or not np.array_equal(params["mlp"].router_bias[0], data.bias):
                raise ValueError("Hero dropped assignments or changed the frozen query bias")
            after = _hero_groups(params)
            for name, grad in _hero_groups(gradients).items():
                result[f"{step}.grad.{name}"] = np.asarray(grad)
                result[f"{step}.delta.{name}"] = np.asarray(after[name]) - np.asarray(before[name])
            if optimizer_reference is not None:
                # Feed the identical pre-optimizer gradients to a second Hero state to
                # separate numerical optimizer drift from policy-gradient drift.
                groups = {name: optimizer_reference[f"{step}.grad.{name}"] for name in GROUPS}
                old_control = _hero_groups(control)
                control, control_state = control_step(
                    control, control_state, from_groups(groups, np.zeros_like(data.bias))
                )
                for name, new in _hero_groups(control).items():
                    result[f"{step}.matched.{name}"] = np.asarray(new) - np.asarray(old_control[name])
            result[f"{step}.loss"] = np.asarray(value)
            result[f"{step}.routed"] = np.asarray(routed)
            result[f"{step}.scores"] = np.asarray(scores)[:, -data.mask.shape[1] - 1 : -1]
        result["final"] = np.asarray(jax.jit(loss)(params)[1][0])[:, -data.mask.shape[1] - 1 : -1]
        return result


def _agreement(levanter: np.ndarray, megatron: np.ndarray) -> dict[str, float]:
    """Compare signed vectors, counting zero-versus-nonzero as disagreement and ignoring shared zeros."""
    if levanter.shape != megatron.shape or not (np.all(np.isfinite(levanter)) and np.all(np.isfinite(megatron))):
        raise ValueError("Mismatched shapes or nonfinite optimizer evidence")
    x, y = levanter.astype(np.float64).ravel(), megatron.astype(np.float64).ravel()
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    if nx == 0 or ny == 0:
        raise ValueError("Missing signal in a trainable optimizer group")
    live = (x != 0) | (y != 0)
    return {
        "levanter_norm": float(nx),
        "megatron_norm": float(ny),
        "relative_l2": float(np.linalg.norm(x - y) / ny),
        "cosine": float((x @ y) / (nx * ny)),
        "sign_agreement": float(np.mean(np.sign(x[live]) == np.sign(y[live]))),
    }


def _effect(data: FrozenBatch, trace: dict[str, np.ndarray], step: int):
    """Signed action-score movement and first-order surrogate change within each update."""
    old = trace[f"{step}.scores"][..., 0].astype(np.float64)
    after = trace["final" if step == STEPS else f"{step+1}.scores"][..., 0].astype(np.float64)
    active = data.mask > 0
    delta = (after - old)[active]
    advantage = data.advantages[active]
    actions = data.tokens[:, -data.mask.shape[1] :]
    behavior = np.take_along_axis(data.behavior, actions[..., None], axis=-1)[..., 0]
    return {
        "loss": float(trace[f"{step}.loss"]),
        "tis_truncated_fraction": float(np.mean((old - behavior)[active] > np.log(2))),
        "advantage_weighted_logprob_change": float(np.mean(advantage * delta)),
        "positive_advantage_logprob_change": float(delta[advantage > 0].mean()),
        "negative_advantage_logprob_change": float(delta[advantage < 0].mean()),
        "gradient_dot_delta": float(
            sum(np.vdot(trace[f"{step}.grad.{key}"].astype(np.float64), trace[f"{step}.delta.{key}"]) for key in GROUPS)
        ),
    }


def compare(data: FrozenBatch, levanter: dict[str, np.ndarray], megatron: dict[str, np.ndarray]) -> list[dict]:
    """Compare activations, loss, derivatives, realized parameter displacements and policy movement."""
    np.testing.assert_array_equal(levanter["routes"], megatron["routes"])
    reports = []
    for step in range(1, STEPS + 1):
        metrics: dict[str, object] = {
            "step": step,
            "levanter": _effect(data, levanter, step),
            "megatron": _effect(data, megatron, step),
        }
        for name in ("loss", "scores", "routed"):
            left = levanter[f"{step}.{name}"]
            right = megatron[f"{step}.{name}"]
            if left.shape != right.shape:
                raise ValueError(f"Mismatched {name} shape")
            metrics[f"max_abs_{name}"] = float(np.max(np.abs(left - right)))
        for kind in ("grad", "delta", "matched"):
            reference = "grad" if kind == "grad" else "delta"
            metrics[kind] = {
                group: _agreement(levanter[f"{step}.{kind}.{group}"], megatron[f"{step}.{reference}.{group}"])
                for group in GROUPS
            }
        reports.append(metrics)
    return reports


def megatron_trace(
    data: FrozenBatch[np.ndarray],
    *,
    skyrl_python: Path = _SKYRL_PYTHON,
    centering_reference: Path | None = None,
    settings: MuonHSettings = OPTIMIZER,
) -> dict[str, np.ndarray]:
    """Run the frozen PPO batch in SkyRL's environment and return the step tensors."""
    with tempfile.TemporaryDirectory() as tmp:
        inputs = Path(tmp) / "inputs.npz"
        results = Path(tmp) / "results.npz"
        np.savez(inputs, **data._asdict(), **asdict(settings))
        args = [
            str(skyrl_python.absolute()),
            "-m",
            "experiments.post_training.mochi_levanter.differential_megatron",
            str(inputs),
            str(results),
        ]
        if centering_reference is not None:
            args.append(str(centering_reference.absolute()))
        pythonpath = os.pathsep.join(map(str, (_SKYRL, _SKYRL / "skyrl-train")))
        subprocess.run(args, env=dict(os.environ, PYTHONPATH=pythonpath), cwd=_ROOT, check=True)
        with np.load(results, allow_pickle=False) as archive:
            return dict(archive)


def run_differential(
    *, skyrl_python: Path = _SKYRL_PYTHON, centering_reference: Path | None = None, settings: MuonHSettings = OPTIMIZER
) -> list[dict]:
    """Use the same input archive across environments, including initial weights and behavior scores."""
    data = frozen_batch()
    megatron = megatron_trace(
        data, skyrl_python=skyrl_python, centering_reference=centering_reference, settings=settings
    )
    return compare(
        data,
        hero_steps(data, centered=centering_reference is not None, optimizer_reference=megatron, settings=settings),
        megatron,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skyrl-python", type=Path, default=_SKYRL_PYTHON)
    parser.add_argument("--centering-reference", type=Path)
    args = parser.parse_args()
    report = run_differential(skyrl_python=args.skyrl_python, centering_reference=args.centering_reference)
    print(
        json.dumps(
            {"mode": "top8-11066" if args.centering_reference else "ppo-tis", "steps": report}, indent=2, allow_nan=False
        )
    )
