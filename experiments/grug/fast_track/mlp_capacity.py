# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""How many bits a single MLP can memorize, as a function of its shape.

Each point trains one MLP (no attention, no mixing between samples) to memorize N random input/label pairs and
measures the information it stored: the label entropy minus the code length of the labels under the trained
model, after fitting one temperature on the training set,

    bits = N * log2(C) - sum_i -log2 p(y_i | x_i)          (classification, C classes)
    bits = N * k       - sum_ij -log2 p(y_ij | x_i)        (k independent binary outputs)

Capacity of an architecture is the maximum of ``bits`` over a grid of N. Every trained model is also re-scored
with its weight matrices rounded to bf16, fp8 and int8..int2 (per-output-channel absmax), which shows how many
physical bits per parameter the stored information needs.

Each sweep varies one factor around a base shape (d_in 64, hidden 128, 16 classes, relu) and prints one
``RESULT {json}`` line per (shape, N, seed, learning rate).

    python -m experiments.grug.fast_track.mlp_capacity --sweep width
"""

import argparse
import dataclasses
import itertools
import json
import math
import time
from collections.abc import Callable

import fsspec
import jax
import jax.numpy as jnp
import numpy as np
import optax

# "rbf" (radial basis units, see radial_layer) is handled in forward rather than here.
ACTIVATIONS: dict[str, Callable[[jax.Array], jax.Array]] = {
    "relu": jax.nn.relu,
    "gelu": jax.nn.gelu,
    "silu": jax.nn.silu,
    "tanh": jnp.tanh,
    "sigmoid": jax.nn.sigmoid,
    "relu2": lambda x: jnp.square(jax.nn.relu(x)),
    "abs": jnp.abs,
    "sin": jnp.sin,
    "identity": lambda x: x,
    "tanh2": lambda x: jnp.tanh(2 * x),
    "tanh_half": lambda x: jnp.tanh(0.5 * x),
    "sin2": lambda x: jnp.sin(2 * x),
    "sin4": lambda x: jnp.sin(4 * x),
    "erf": jax.scipy.special.erf,
    "gauss": lambda x: jnp.exp(-jnp.square(x)),
    "softsign": jax.nn.soft_sign,
    "hardtanh": lambda x: jnp.clip(x, -1.0, 1.0),
    "hardsigmoid01": lambda x: jnp.clip(x, 0.0, 1.0),
    "snake": lambda x: x + jnp.square(jnp.sin(x)),
    "gauss_wide": lambda x: jnp.exp(-0.5 * jnp.square(x)),
    "gauss_narrow": lambda x: jnp.exp(-2.0 * jnp.square(x)),
    "gauss_odd": lambda x: x * jnp.exp(-jnp.square(x)),
    "sech2": lambda x: 1.0 - jnp.square(jnp.tanh(x)),  # sech^2 without cosh overflow
    "cauchy": lambda x: 1.0 / (1.0 + jnp.square(x)),
    "triangle": lambda x: jax.nn.relu(1.0 - jnp.abs(x)),
    "softmax": lambda x: jax.nn.softmax(x, axis=-1) * x.shape[-1],
    "gauss_c1": lambda x: jnp.exp(-jnp.square(x - 1.0)),
    "gauss_c2": lambda x: jnp.exp(-jnp.square(x - 2.0)),
    "mix_relu2_gauss": lambda x: jnp.concatenate(
        [jnp.square(jax.nn.relu(x[..., : x.shape[-1] // 2])), jnp.exp(-jnp.square(x[..., x.shape[-1] // 2 :]))], axis=-1
    ),
    "topk8": lambda x: jnp.where(x >= jax.lax.top_k(x, max(1, x.shape[-1] // 8))[0][..., -1:], jax.nn.relu(x), 0.0),
}
LEARNING_RATES = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
SEEDS = (0, 1)
BITS_PER_PARAM_GRID = (0.5, 1.0, 2.0, 4.0, 8.0)
LOG_TEMPERATURES = np.linspace(-3.0, 3.0, 61)
QUANTIZATIONS = ("bf16", "fp8", "int8", "int6", "int4", "int3", "int2")
CURVE_POINTS = 20
LBFGS_MEMORY = 20
WARMUP_FRACTION = 0.02
ACTIVATION_BUDGET = 2.5e9
READOUT_SEED = 12345
OUTPUT_ROOT = "s3://marin-us-east-02a/marin/scratch/mlp_capacity"


@dataclasses.dataclass(frozen=True)
class Spec:
    d_in: int = 64
    hidden: int = 128
    outputs: int = 16
    task: str = "class"  # "class": softmax over `outputs` classes; "multilabel": `outputs` binary labels
    act: str = "relu"
    gated: bool = False
    depth: int = 1
    bias: bool = True
    inputs: str = "gaussian"
    weight_decay: float = 0.0
    steps: int = 20000
    precision: str = "highest"
    init_gain: float = 1.0  # multiplier on the hidden-layer init (the output layer starts at zero)
    optimizer: str = "adam"  # "adam": full-batch Adam, warmup + cosine; "lbfgs": full-batch L-BFGS, zoom line search
    # 0: the MLP's last layer emits the `outputs` logits. Otherwise it emits `out_dim` features, read out to the
    # `outputs` logits by a frozen random matrix (not counted as parameters), as an LM block writes to d_model.
    out_dim: int = 0
    tag: str = ""

    def layer_dims(self) -> list[int]:
        return [self.d_in] + [self.hidden] * self.depth + [self.out_dim or self.outputs]

    def param_count(self) -> int:
        dims = self.layer_dims()
        total = 0
        for i, (fan_in, fan_out) in enumerate(itertools.pairwise(dims)):
            copies = 2 if self.gated and i < self.depth else 1
            total += copies * (fan_in * fan_out + (fan_out if self.bias else 0))
        return total

    def label_bits(self) -> float:
        return math.log2(self.outputs) if self.task == "class" else float(self.outputs)


def init_params(spec: Spec, key: jax.Array) -> list[dict[str, jax.Array]]:
    dims = spec.layer_dims()
    layers = []
    for i, (fan_in, fan_out) in enumerate(itertools.pairwise(dims)):
        key, k_w, k_g = jax.random.split(key, 3)
        is_output = i == spec.depth
        layer = {
            "w": (
                jnp.zeros((fan_in, fan_out))
                if is_output
                else spec.init_gain * jax.random.normal(k_w, (fan_in, fan_out)) / math.sqrt(fan_in)
            )
        }
        if spec.gated and not is_output:
            layer["wg"] = spec.init_gain * jax.random.normal(k_g, (fan_in, fan_out)) / math.sqrt(fan_in)
        if spec.bias:
            layer["b"] = jnp.zeros((fan_out,))
            if "wg" in layer:
                layer["bg"] = jnp.zeros((fan_out,))
        layers.append(layer)
    return layers


def radial_layer(layer: dict[str, jax.Array], h: jax.Array) -> jax.Array:
    """Radial basis units exp(-exp(b_j) * |h - c_j|^2 / fan_in); the columns of ``w`` are the centers c_j."""
    w = layer["w"]
    sq_dist = jnp.sum(h * h, -1, keepdims=True) - 2 * h @ w + jnp.sum(w * w, 0)
    return jnp.exp(-jnp.exp(layer["b"]) * sq_dist / w.shape[0])


def frozen_readout(spec: Spec) -> np.ndarray:
    rng = np.random.default_rng(READOUT_SEED)
    return (rng.standard_normal((spec.out_dim, spec.outputs)) / math.sqrt(spec.out_dim)).astype(np.float32)


def forward(spec: Spec, params: list[dict[str, jax.Array]], x: jax.Array) -> jax.Array:
    if spec.out_dim:
        return mlp_forward(spec, params, x) @ frozen_readout(spec)
    return mlp_forward(spec, params, x)


def mlp_forward(spec: Spec, params: list[dict[str, jax.Array]], x: jax.Array) -> jax.Array:
    if spec.act == "rbf":
        h = x
        for layer in params[:-1]:
            h = radial_layer(layer, h)
        return h @ params[-1]["w"] + params[-1]["b"]
    act = ACTIVATIONS[spec.act]
    h = x
    for layer in params[:-1]:
        z = h @ layer["w"] + layer.get("b", 0.0)
        h = act(h @ layer["wg"] + layer.get("bg", 0.0)) * z if spec.gated else act(z)
    return h @ params[-1]["w"] + params[-1].get("b", 0.0)


def per_sample_nats(spec: Spec, logits: jax.Array, y: jax.Array) -> jax.Array:
    if spec.task == "class":
        return -jnp.take_along_axis(jax.nn.log_softmax(logits), y[:, None], axis=-1)[:, 0]
    signed = jnp.where(y > 0, logits, -logits)
    return jnp.sum(jax.nn.softplus(-signed), axis=-1)


def make_data(spec: Spec, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(10_000 + seed)
    if spec.inputs == "gaussian":
        x = rng.standard_normal((n, spec.d_in))
    elif spec.inputs == "binary":
        x = rng.choice([-1.0, 1.0], size=(n, spec.d_in))
    elif spec.inputs.startswith("lowrank"):
        rank = int(spec.inputs.removeprefix("lowrank"))
        x = rng.standard_normal((n, rank)) @ rng.standard_normal((rank, spec.d_in)) / math.sqrt(rank)
    else:
        raise ValueError(f"unknown inputs {spec.inputs}")
    if spec.task == "class":
        y = rng.integers(0, spec.outputs, size=(n,))
    else:
        y = rng.integers(0, 2, size=(n, spec.outputs))
    return x.astype(np.float32), y.astype(np.int32)


def lr_schedule(step: jax.Array, total: int) -> jax.Array:
    warmup = max(1, int(WARMUP_FRACTION * total))
    frac = jnp.clip((step - warmup) / max(1, total - warmup), 0.0, 1.0)
    return jnp.minimum(1.0, (step + 1) / warmup) * 0.5 * (1.0 + jnp.cos(jnp.pi * frac))


def train_one(spec: Spec, params, x, y, lr):
    """Full-batch training; returns final params and the loss at CURVE_POINTS evenly spaced steps."""
    b1, b2, eps = 0.9, 0.999, 1e-8

    def loss_fn(p):
        return jnp.mean(per_sample_nats(spec, forward(spec, p, x), y))

    if spec.optimizer == "lbfgs":
        return train_lbfgs(spec, loss_fn, params)

    def step(t, carry):
        p, m, v = carry
        g = jax.grad(loss_fn)(p)
        m = jax.tree.map(lambda a, b: b1 * a + (1 - b1) * b, m, g)
        v = jax.tree.map(lambda a, b: b2 * a + (1 - b2) * b * b, v, g)
        tt = t + 1
        scale = lr * lr_schedule(t, spec.steps)
        p = jax.tree.map(
            lambda w, mm, vv: w
            - scale * ((mm / (1 - b1**tt)) / (jnp.sqrt(vv / (1 - b2**tt)) + eps) + spec.weight_decay * w),
            p,
            m,
            v,
        )
        return p, m, v

    seg = spec.steps // CURVE_POINTS

    def segment(carry, i):
        carry = jax.lax.fori_loop(i * seg, (i + 1) * seg, step, carry)
        return carry, loss_fn(carry[0])

    zeros = jax.tree.map(jnp.zeros_like, params)
    (params, _, _), curve = jax.lax.scan(segment, (params, zeros, zeros), jnp.arange(CURVE_POINTS))
    return params, curve


def train_lbfgs(spec: Spec, loss_fn, params):
    opt = optax.lbfgs(memory_size=LBFGS_MEMORY)
    value_and_grad = optax.value_and_grad_from_state(loss_fn)

    def step(_, carry):
        p, state = carry
        value, grad = value_and_grad(p, state=state)
        updates, state = opt.update(grad, state, p, value=value, grad=grad, value_fn=loss_fn)
        return optax.apply_updates(p, updates), state

    seg = spec.steps // CURVE_POINTS

    def segment(carry, _):
        carry = jax.lax.fori_loop(0, seg, step, carry)
        return carry, loss_fn(carry[0])

    (params, _), curve = jax.lax.scan(segment, (params, opt.init(params)), jnp.arange(CURVE_POINTS))
    return params, curve


def quantize(w: jax.Array, scheme: str) -> jax.Array:
    if scheme == "bf16":
        return w.astype(jnp.bfloat16).astype(jnp.float32)
    absmax = jnp.maximum(jnp.max(jnp.abs(w), axis=0, keepdims=True), 1e-30)
    if scheme == "fp8":
        scale = absmax / 448.0
        return (w / scale).astype(jnp.float8_e4m3fn).astype(jnp.float32) * scale
    qmax = 2 ** (int(scheme.removeprefix("int")) - 1) - 1
    scale = absmax / qmax
    return jnp.clip(jnp.round(w / scale), -qmax, qmax) * scale


def stored_bits(spec: Spec, params, x, y) -> dict[str, jax.Array]:
    """Information stored (bits) at the best single temperature, plus accuracy and uncalibrated bits."""
    logits = forward(spec, params, x)
    info = x.shape[0] * spec.label_bits()
    nats = jax.lax.map(lambda lt: jnp.sum(per_sample_nats(spec, logits * jnp.exp(-lt), y)), LOG_TEMPERATURES)
    if spec.task == "class":
        acc = jnp.mean(jnp.argmax(logits, -1) == y)
    else:
        acc = jnp.mean((logits > 0) == (y > 0))
    return {
        # A zero temperature (uniform prediction) is always available, so stored bits are never negative.
        "bits": jnp.maximum(info - jnp.min(nats) / math.log(2), 0.0),
        "bits_uncal": info - jnp.sum(per_sample_nats(spec, logits, y)) / math.log(2),
        "acc": acc,
    }


def quantized_params(params, scheme: str):
    return [{k: quantize(v, scheme) if v.ndim == 2 else v for k, v in layer.items()} for layer in params]


def run_chunk(spec: Spec, xs, ys, keys, lrs):
    def one(x, y, key, lr):
        params = init_params(spec, key)
        params, curve = train_one(spec, params, x, y, lr)
        scores = stored_bits(spec, params, x, y)
        quant = {q: stored_bits(spec, quantized_params(params, q), x, y)["bits"] for q in QUANTIZATIONS}
        weight_rms = jnp.sqrt(
            sum(jnp.sum(v**2) for layer in params for v in layer.values() if v.ndim == 2)
            / sum(v.size for layer in params for v in layer.values() if v.ndim == 2)
        )
        return scores, quant, curve, weight_rms

    with jax.default_matmul_precision(spec.precision):
        return jax.jit(jax.vmap(one))(xs, ys, keys, lrs)


def run_point(spec: Spec, n: int, learning_rates: tuple[float, ...]) -> list[dict]:
    runs = [(seed, lr) for seed in SEEDS for lr in learning_rates]
    data = {seed: make_data(spec, n, seed) for seed in SEEDS}
    width = max(spec.d_in, spec.hidden * (2 if spec.gated else 1), spec.outputs, spec.out_dim)
    per_run = n * width * (spec.depth + 1) * 4
    chunk = max(1, min(len(runs), int(ACTIVATION_BUDGET // per_run)))
    records = []
    for start in range(0, len(runs), chunk):
        part = runs[start : start + chunk]
        t0 = time.time()
        xs = jnp.stack([data[s][0] for s, _ in part])
        ys = jnp.stack([data[s][1] for s, _ in part])
        keys = jnp.stack([jax.random.PRNGKey(s) for s, _ in part])
        lrs = jnp.array([lr for _, lr in part], dtype=jnp.float32)
        scores, quant, curve, weight_rms = jax.device_get(run_chunk(spec, xs, ys, keys, lrs))
        wall = time.time() - t0
        for i, (seed, lr) in enumerate(part):
            records.append(
                {
                    **dataclasses.asdict(spec),
                    "params": spec.param_count(),
                    "n": n,
                    "info": n * spec.label_bits(),
                    "seed": seed,
                    "lr": lr,
                    "bits": float(scores["bits"][i]),
                    "bits_uncal": float(scores["bits_uncal"][i]),
                    "acc": float(scores["acc"][i]),
                    "quant_bits": {q: float(quant[q][i]) for q in QUANTIZATIONS},
                    "loss_curve": [float(c) for c in curve[i]],
                    "weight_rms": float(weight_rms[i]),
                    "wall": wall / len(part),
                }
            )
    return records


def n_grid(spec: Spec, bits_per_param: tuple[float, ...]) -> list[int]:
    return sorted({max(8, round(spec.param_count() * b / spec.label_bits())) for b in bits_per_param})


def sweep_specs(name: str) -> list[Spec]:
    base = Spec()
    if name == "width":
        return [dataclasses.replace(base, hidden=h) for h in (8, 16, 32, 64, 128, 256, 512, 1024, 2048)]
    if name == "d_in":
        return [dataclasses.replace(base, d_in=d) for d in (1, 2, 4, 8, 16, 32, 128, 256, 1024)]
    if name == "classes":
        return [dataclasses.replace(base, outputs=c) for c in (2, 4, 64, 256, 1024)]
    if name == "multilabel":
        return [dataclasses.replace(base, task="multilabel", outputs=k) for k in (1, 4, 16, 64, 256)]
    if name == "fixed_params":
        # ~16k parameters split differently between the input and output side.
        shapes = [(4, 16, 800), (16, 16, 500), (64, 16, 200), (256, 16, 60), (1024, 16, 15), (64, 256, 50), (8, 2, 1500)]
        return [dataclasses.replace(base, d_in=d, outputs=c, hidden=h) for d, c, h in shapes]
    if name == "act":
        specs = [dataclasses.replace(base, act=a) for a in ACTIVATIONS if a != "relu"]
        specs += [dataclasses.replace(base, act=a, gated=True, hidden=h) for a in ("silu", "relu") for h in (85, 128)]
        specs += [dataclasses.replace(base, hidden=32, act=a) for a in ("gelu", "tanh", "identity", "relu2")]
        return specs
    if name == "inputs":
        return [dataclasses.replace(base, inputs=i) for i in ("binary", "lowrank8", "lowrank32")]
    if name == "depth":
        return [
            dataclasses.replace(base, depth=d, hidden=h, tag=f"depth{d}")
            for d, h in ((2, 64), (2, 100), (3, 64), (4, 55))
        ]
    if name == "convergence":
        return [dataclasses.replace(base, hidden=h, steps=s) for h in (32, 128) for s in (5000, 20000, 80000, 320000)]
    if name == "training":
        specs = [dataclasses.replace(base, bias=False), dataclasses.replace(base, weight_decay=0.1)]
        specs += [dataclasses.replace(base, hidden=h, precision="tensorfloat32") for h in (128, 512)]
        return specs
    if name == "forms_act":
        return [
            dataclasses.replace(base, act=a)
            for a in ("tanh2", "tanh_half", "sin2", "sin4", "erf", "gauss", "softsign", "hardtanh", "hardsigmoid01")
        ] + [dataclasses.replace(base, act=a) for a in ("snake", "softmax", "topk8", "sigmoid", "tanh", "silu")]
    if name == "forms_gated":
        return [
            dataclasses.replace(base, act=a, gated=True, hidden=85)
            for a in ("sigmoid", "tanh", "identity", "gelu", "gauss", "sin")
        ]
    if name == "forms_deep":
        return [
            dataclasses.replace(base, act=a, depth=d, hidden=h)
            for a in ("tanh", "sigmoid", "sin")
            for d, h in ((2, 64), (3, 64), (4, 55))
        ]
    if name == "forms_shapes":
        return [
            dataclasses.replace(base, act=a, d_in=d, hidden=h, outputs=c)
            for a in ("relu", "tanh", "sigmoid", "sin", "gauss")
            for d, h, c in ((16, 256, 16), (64, 512, 16), (64, 128, 2), (256, 32, 16))
        ]
    if name == "optim":
        specs = [
            dataclasses.replace(base, act=a, init_gain=g) for a in ("relu", "tanh", "sigmoid") for g in (0.25, 0.5, 2.0)
        ]
        return [*specs, dataclasses.replace(base, act="tanh_half", init_gain=0.5)]
    if name == "lbfgs":
        return [
            dataclasses.replace(base, act=a, optimizer="lbfgs", **shape)
            for a in ("relu", "tanh", "sigmoid")
            for shape in ({}, {"depth": 2, "hidden": 64})
        ]
    if name == "bumps":
        acts = ("gauss", "gauss_wide", "gauss_narrow", "gauss_odd", "sech2", "cauchy", "triangle")
        return [dataclasses.replace(base, act=a) for a in acts]
    if name == "bumps_deep":
        return [
            dataclasses.replace(base, act=a, depth=d, hidden=h)
            for a in ("gauss", "sech2")
            for d, h in ((2, 64), (3, 64))
        ] + [dataclasses.replace(base, act="gauss", init_gain=g) for g in (0.5, 2.0)]
    if name == "sech2":
        return [
            dataclasses.replace(base, act="sech2", d_in=d, hidden=h, outputs=c, depth=dep)
            for d, h, c, dep in ((64, 128, 16, 1), (64, 64, 16, 2), (16, 256, 16, 1), (64, 128, 2, 1), (64, 128, 256, 1))
        ]
    if name == "bump_width":
        return [dataclasses.replace(base, act=a, hidden=h) for a in ("gauss", "cauchy", "relu") for h in (32, 512, 2048)]
    if name == "radial":
        return [
            dataclasses.replace(base, act="rbf", d_in=d, hidden=h, depth=dep)
            for d, h, dep in ((64, 128, 1), (16, 256, 1), (4, 128, 1), (64, 512, 1), (64, 64, 2))
        ]
    if name == "bumps_shapes":
        return [
            dataclasses.replace(base, act=a, d_in=d, hidden=h, outputs=c)
            for a in ("gauss", "sech2")
            for d, h, c in ((4, 128, 16), (16, 256, 16), (64, 32, 16), (64, 512, 16), (64, 128, 2), (64, 128, 256))
        ]
    if name == "bump_nobias":
        # Bias-free hidden layers, as in the LM's experts: a centered bump can only carve slabs through the origin.
        acts = ("relu", "relu2", "gauss", "gauss_c1", "gauss_c2", "sech2", "mix_relu2_gauss")
        return [dataclasses.replace(base, act=a, bias=bias) for a in acts for bias in (False, True)]
    if name.startswith("io_"):
        # Factorial input/output grid for one task and input dim, e.g. io_class_256 or io_multilabel_64.
        _, task, d_in = name.split("_")
        return [
            dataclasses.replace(base, task=task, d_in=int(d_in), hidden=h, outputs=c)
            for h in (64, 256)
            for c in (64, 256, 1024)
        ]
    if name.startswith("readout_"):
        # Output features vs classes through a frozen readout, e.g. readout_64: 64 classes, out_dim 16..1024.
        classes = int(name.removeprefix("readout_"))
        return [dataclasses.replace(base, outputs=classes, out_dim=o) for o in (0, 16, 64, 256, 1024)]
    if name.startswith("readoutlo_"):
        # More classes than output features (the LM regime, vocab >> d_model), e.g. readoutlo_1024.
        classes = int(name.removeprefix("readoutlo_"))
        return [
            dataclasses.replace(base, outputs=classes, out_dim=o) for o in (16, 32, 64, 128, 256, 512) if o < classes
        ]
    if name == "smoke":
        return [dataclasses.replace(base, hidden=16, steps=2000)]
    raise ValueError(f"unknown sweep {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", required=True)
    parser.add_argument("--steps", type=int, help="Override training steps (sweeps that vary steps keep theirs).")
    parser.add_argument("--lrs", type=float, nargs="+", default=list(LEARNING_RATES))
    parser.add_argument("--bits-per-param", type=float, nargs="+", default=list(BITS_PER_PARAM_GRID))
    parser.add_argument("--tag", default="v1")
    args = parser.parse_args()
    print(f"devices: {jax.devices()}", flush=True)
    out_path = f"{OUTPUT_ROOT}/{args.tag}/{args.sweep}.jsonl"
    specs = sweep_specs(args.sweep)
    if args.steps and len({s.steps for s in specs}) == 1:
        specs = [dataclasses.replace(s, steps=args.steps) for s in specs]
    records: list[dict] = []
    for spec in specs:
        for n in n_grid(spec, tuple(args.bits_per_param)):
            for record in run_point(spec, n, tuple(args.lrs)):
                print("RESULT " + json.dumps(record), flush=True)
                records.append(record)
            with fsspec.open(out_path, "w") as f:
                f.write("\n".join(json.dumps(r) for r in records) + "\n")
    print(f"wrote {len(records)} records to {out_path}", flush=True)


if __name__ == "__main__":
    main()
