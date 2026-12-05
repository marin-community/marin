# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Online MTP-head training: the frozen target and the head(s) in one job; hidden states never leave the devices.

    python -m experiments.grug.moe_hero_ep.mtp.train --checkpoint TARGET --data DATA --output OUTPUT

TARGET is the target's HF export (merged weights) and DATA a packed data directory (`packs`, e.g. from
`chat_to_packs`). The mesh is expert-parallel over every local device, with one packed row per device.

Per frozen step, one row per device runs through the target, which returns each row's final normed hidden, raw
token embeddings and layer-`kv_layer` K/V. Each head then takes `windows` Adam updates on that batch, one per window
of pack_len / windows positions per row plus a halo of the attention window, in shuffled order. Several heads (one
per entry of `learning_rates`) share each frozen forward.

Eval (every `eval_every` frozen steps, and at the start and the end) runs the `eval_packs` largest validation packs
and logs per depth: KL, top-1 agreement with the target's argmax, P_target(head argmax) (a greedy draft under a
sampling target), sum_x min(p, q) at T = 1 and T = 0.7 (a sampled draft), and the chain's expected tokens per
verification step; and the same for offline prompt lookup (K = depths, n-gram 2-4) on the same positions.

Outputs: OUTPUT/log.jsonl, OUTPUT/eval.jsonl and OUTPUT/head<i>/ (f32 leaves and config.json; `export` writes the
drafter checkpoint).
"""

import dataclasses
import functools
import json
import logging
import math
import os
import shutil
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import draccus
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.grug.sharding import compact_grug_mesh

from experiments.grug.moe_hero_ep import model as hm
from experiments.grug.moe_hero_ep.mtp import head as hd
from experiments.grug.moe_hero_ep.mtp.frozen import BATCH_AXES, TargetActivations, make_target_forward
from experiments.grug.moe_hero_ep.mtp.hf_checkpoint import export_config, load_transformer
from experiments.grug.moe_hero_ep.mtp.lookup import row_drafts
from experiments.grug.moe_hero_ep.mtp.packs import PackedRow, PackedRows

# The Hero launcher's runtime settings (allocator, XLA flags the ragged transport requires); it has no public
# wrapper, and this trainer should not keep its own copy of them.
from experiments.grug.moe_hero_ep.train import (
    RAGGED_MOE_IMPLEMENTATION,
    _apply_hero_ep_runtime_defaults,
    verify_ragged_pjrt,
)

logger = logging.getLogger(__name__)

# Padding after each row, for the shifted inputs and targets of the last window's depths.
PAD_BACK = 8
LOSS_CHUNK = 1024
EVAL_TEMPERATURES = (0.7,)
ADAM_B1, ADAM_B2, ADAM_EPS = 0.9, 0.95, 1e-8
HEAD_SEED_STRIDE = 17
# The frozen BF16 target fills most of each device: the Hero's 535.5B parameters at 2 bytes, every leaf but the
# 1.58 GB token embedding sharded over 8 ranks, are 135.7 GB per GPU at EP8.
TARGET_MEM_FRACTION = "0.92"


class MoeTransport(StrEnum):
    """How the `ragged_all_to_all` MoE backend moves tokens between expert shards."""

    DEVICE = "device"
    """The Hero launcher's device-initiated transport. It needs Marin's patched PJRT, which is built for aarch64
    (GB200) only."""
    RAGGED_HOST = "ragged_host"
    """XLA's host-launched ragged all-to-all, for x86 B200 where the patched PJRT is unavailable: the runtime the
    measured heads were trained with."""


# The host-launched transport's runtime: no device kernel and no NCCL symmetric buffers, one collective at a time.
HOST_TRANSPORT_XLA_FLAGS = (
    "--xla_gpu_experimental_parallel_collective_overlap_limit=1",
    "--xla_gpu_enable_latency_hiding_scheduler=false",
    "--xla_gpu_memory_limit_slop_factor=85",
    "--xla_gpu_enable_command_buffer=",
    "--xla_gpu_disable_async_collectives=ALLCOLLECTIVES",
    "--xla_enable_nccl_symmetric_buffers_for_collectives=",
)


class RunMode(StrEnum):
    TRAIN = "train"
    EVAL = "eval"
    """Evaluate the `init` heads on this target and exit (e.g. transfer to another SFT of the same base)."""


@dataclass(frozen=True)
class MtpTrainConfig:
    checkpoint: str
    """The frozen target's HF export."""
    data: str
    """A packed data directory (`packs`)."""
    output: str
    mode: RunMode = RunMode.TRAIN
    train_tokens: float = 300e6
    max_steps: int | None = None
    """Cap on frozen steps (probes)."""
    windows: int = 4
    """Head updates per frozen batch."""
    learning_rates: tuple[float, ...] = (2e-4, 6e-4)
    """One head per peak learning rate."""
    init: tuple[str, ...] = ()
    """Head directories to start from (fine-tuning or eval), one per head."""
    warmup: int = 60
    """Head updates."""
    min_lr_ratio: float = 0.1
    clip: float = 1.0
    depths: int = 3
    depth_weights: tuple[float, ...] = (1.0, 0.7, 0.5)
    mlp_dim: int = 12288
    kv_layer: int = 46
    eval_packs: int = 16
    eval_every: int = 50
    save_every: int = 100
    capacity_factor: float = 8.0
    """MoE capacity of the frozen target; 8 dropped no assignment at 131,072 tokens per B200."""
    moe_token_chunks: int = 1
    """Sequence chunks the frozen target's routed MoE runs over, one at a time. Its dispatch buffers scale with one
    call's tokens: at 131,072 tokens per GPU, dropless at EP8 needs 16 chunks (1 needs a 30 GiB collective buffer)."""
    attention_implementation: str = "gpu_fa4_cute_sm100"
    moe_implementation: str = RAGGED_MOE_IMPLEMENTATION
    moe_transport: MoeTransport = MoeTransport.DEVICE
    """`ragged_host` runs `ragged_all_to_all` without the patched PJRT (x86 B200)."""
    lookup_eval: bool = True
    """Also score offline prompt lookup on the eval positions."""
    seed: int = 0

    def __post_init__(self):
        # The last window's shifted rows run past the pack: deeper drafts would clamp those slices into misaligned rows.
        if self.depths > PAD_BACK:
            raise ValueError(f"depths {self.depths} exceeds the {PAD_BACK} rows of padding after each pack")


@dataclass
class HeadState:
    lr: float
    params: hd.MtpHead
    m: hd.MtpHead
    v: hd.MtpHead
    updates: int = 0


def lr_at(t: int, total: int, peak: float, warmup: int, min_ratio: float) -> float:
    """Linear warmup over `warmup` updates, then cosine decay to `min_ratio` * peak at `total`."""
    if t < warmup:
        return peak * (t + 1) / warmup
    frac = min(1.0, (t - warmup) / max(1, total - warmup))
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * frac)))


def loss_chunk_for(body: int) -> int:
    """The largest divisor of a window body up to LOSS_CHUNK, so the chunked loss tiles the body exactly."""
    return next(c for c in range(min(LOSS_CHUNK, body), 0, -1) if body % c == 0)


@functools.partial(jax.jit, donate_argnums=(0, 1, 2, 3))
def adam_update(p, m, v, g, scale, lr, c1, c2):
    """One Adam step on gradient `g` * `scale` with bias corrections c1 = 1 - b1^t, c2 = 1 - b2^t."""

    def upd(p_, m_, v_, g_):
        g_ = g_ * scale
        m_ = ADAM_B1 * m_ + (1 - ADAM_B1) * g_
        v_ = ADAM_B2 * v_ + (1 - ADAM_B2) * g_ * g_
        return p_ - lr * (m_ / c1) / (jnp.sqrt(v_ / c2) + ADAM_EPS), m_, v_

    res = jax.tree.map(upd, p, m, v, g)

    def is_tuple(x):
        return isinstance(x, tuple)

    return tuple(jax.tree.map(lambda r, i=i: r[i], res, is_leaf=is_tuple) for i in range(3))


def device_memory_gib() -> dict[str, float]:
    stats = [d.memory_stats() or {} for d in jax.local_devices()]
    return {
        "in_use": round(max(s.get("bytes_in_use", 0) for s in stats) / 2**30, 2),
        "peak": round(max(s.get("peak_bytes_in_use", 0) for s in stats) / 2**30, 2),
    }


def _save_atomically(params: hd.MtpHead, cfg: hd.HeadConfig, dst: Path, extra: dict) -> None:
    tmp = dst.with_name(dst.name + ".partial")
    if tmp.exists():  # left by an interrupted save
        shutil.rmtree(tmp)
    hd.save_head(tmp, params, cfg, extra)
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)


def run(config: MtpTrainConfig, model: hm.Transformer, mesh: Mesh) -> None:
    """Train (or evaluate) heads on `model`, the frozen target on `mesh`, as `config` says."""
    out = Path(config.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps(dataclasses.asdict(config), indent=1))
    train_log = (out / "log.jsonl").open("a")
    eval_log = (out / "eval.jsonl").open("a")

    def write_record(f, **kw):
        f.write(json.dumps(kw) + "\n")
        f.flush()

    n = len(mesh.devices.flat)
    packs = PackedRows(config.data, "train")
    val = PackedRows(config.data, "val")
    S = packs.pack_len
    W = model.config.sliding_window
    if S % config.windows:
        raise ValueError(f"windows {config.windows} must divide the pack length {S}")
    body = S // config.windows
    ws = hd.WindowSpec(body=body, halo=W, depths=config.depths, loss_chunk=loss_chunk_for(body))
    hc = hd.HeadConfig.for_target(model.config, mlp_dim=config.mlp_dim, depths=config.depths, kv_layer=config.kv_layer)
    dw = config.depth_weights[: config.depths]
    implementation = model.config.attention_implementation
    rep = NamedSharding(mesh, P())
    bsh = NamedSharding(mesh, P(BATCH_AXES, None))
    if config.mode == RunMode.EVAL and not config.init:
        raise ValueError("eval mode needs init heads")
    inits = config.init or (None,) * len(config.learning_rates)
    if len(inits) != len(config.learning_rates):
        raise ValueError(f"{len(inits)} init heads for {len(config.learning_rates)} learning rates")

    with jax.set_mesh(mesh):
        target = hd.target_output(model)
        heads = []
        for i, (lr, init) in enumerate(zip(config.learning_rates, inits, strict=True)):
            if init is not None:
                p0, hc0, _ = hd.load_head(init)
                if hc0 != hc:
                    raise ValueError(f"head {init} has {hc0}, the target needs {hc}")
            else:
                p0 = hd.MtpHead.init(hc, jax.random.PRNGKey(config.seed + HEAD_SEED_STRIDE * i))
            p0 = jax.tree.map(lambda x: jax.device_put(x, rep), p0)
            heads.append(HeadState(lr, p0, jax.tree.map(jnp.zeros_like, p0), jax.tree.map(jnp.zeros_like, p0)))
        num_params = sum(int(x.size) for x in jax.tree.leaves(heads[0].params))
        logger.info("%d head(s) of %.1fM params, %s, memory %s", len(heads), num_params / 1e6, ws, device_memory_gib())

        forward = make_target_forward(config.kv_layer, W, PAD_BACK, config.moe_token_chunks)

        def window_slice(fr: TargetActivations, segp, lwp, start, lookup=None, lookup_hit=None) -> hd.Window:
            L, K = ws.length, ws.depths

            def ds(x, size):
                return jax.lax.dynamic_slice_in_dim(x, start, size, axis=1)

            if lookup is not None:  # prompt lookup's drafts of the loss rows
                lookup = jax.lax.dynamic_slice_in_dim(lookup, start + W, ws.body, axis=1)
                lookup_hit = jax.lax.dynamic_slice_in_dim(lookup_hit, start + W, ws.body, axis=1)
            return hd.Window(
                hidden=ds(fr.hidden, L + K),
                embed=ds(fr.embed, L + K),
                segment=ds(segp, L + K),
                label_weight=ds(lwp, L + K),
                k=ds(fr.k, L),
                v=ds(fr.v, L),
                positions=start - W + jnp.arange(L, dtype=jnp.int32),
                lookup=lookup,
                lookup_hit=lookup_hit,
            )

        def train_loss(p, fr, segp, lwp, start):
            total, o = hd.window_forward(p, target, hc, ws, window_slice(fr, segp, lwp, start), implementation, dw)
            n1 = jnp.maximum(o[1].weight_sum, 1.0)
            per_depth = {f"d{k}/kl": o[k].kl / jnp.maximum(o[k].weight_sum, 1.0) for k in o}
            return total / n1, per_depth | {"n1": o[1].weight_sum}

        @jax.jit
        def grads(p, fr, segp, lwp, start):
            (loss, aux), g = jax.value_and_grad(train_loss, has_aux=True)(p, fr, segp, lwp, start)
            gsq = sum(jnp.sum(jnp.square(x)) for x in jax.tree.leaves(g))
            return loss, aux, g, gsq

        @jax.jit
        def eval_window(p, fr, segp, lwp, start, lookup, lookup_hit):
            win = window_slice(fr, segp, lwp, start, lookup, lookup_hit)
            _, o = hd.window_forward(
                p, target, hc, ws, win, implementation, dw, temps=EVAL_TEMPERATURES, with_metrics=True, remat=False
            )
            res = hd.summarize(o)
            res["qmax"] = hd.query_absmax(
                p,
                hc,
                win.hidden[:, : ws.length],
                win.embed[:, 1 : 1 + ws.length],
                win.positions,
                win.segment[:, : ws.length] >= 0,
            )
            return res

        def put_rows(rows: list[PackedRow]):
            tok = np.stack([r.tokens for r in rows])
            seg = np.stack([r.segment_ids for r in rows])
            lw = np.stack([r.loss_weight for r in rows])
            segp = np.pad(seg, ((0, 0), (W, PAD_BACK)), constant_values=-1)
            lwp = np.pad(lw, ((0, 0), (W, PAD_BACK)))
            return [jax.device_put(x, bsh) for x in (tok, seg, segp, lwp)], float(lw.sum())

        vsel = list(np.argsort(-val.num_tokens)[: config.eval_packs])
        vsel = vsel[: (len(vsel) // n) * n]
        if not vsel and (config.mode == RunMode.EVAL or config.eval_every > 0):
            raise ValueError(f"eval needs at least {n} validation packs, the data has {len(val)}")
        rng = np.random.default_rng(config.seed)
        order = rng.permutation(len(packs))
        steps_total = int(config.train_tokens // (n * S))
        if config.max_steps is not None:
            steps_total = min(steps_total, config.max_steps)
        updates_total = steps_total * config.windows
        logger.info(
            "data: %d train packs, %d eval packs (%d tokens); %d frozen steps x %d updates",
            len(packs),
            len(vsel),
            int(val.num_tokens[vsel].sum()),
            steps_total,
            config.windows,
        )

        lookup_cache = {}

        def lookup_arrays(b: int, rows: list[PackedRow]):
            """Prompt lookup's drafts for eval batch b, padded like the frozen arrays."""
            if not config.lookup_eval:
                return None, None
            if b not in lookup_cache:
                drafts = [row_drafts(r.tokens, r.labels, r.segment_ids, config.depths) for r in rows]
                props = np.pad(np.stack([x[0] for x in drafts]), ((0, 0), (W, PAD_BACK), (0, 0)))
                hit = np.pad(np.stack([x[1] for x in drafts]), ((0, 0), (W, PAD_BACK)))
                lookup_cache[b] = (
                    jax.device_put(props, NamedSharding(mesh, P(BATCH_AXES, None, None))),
                    jax.device_put(hit, bsh),
                )
                logger.info("lookup drafts for eval batch %d (match at %.3f of positions)", b, hit.mean())
            return lookup_cache[b]

        def evaluate(step: int) -> None:
            te = time.time()
            sums: list[dict[str, float] | None] = [None] * len(heads)
            for b in range(0, len(vsel), n):
                rows = [val.row(int(i)) for i in vsel[b : b + n]]
                (tok, seg, segp, lwp), _ = put_rows(rows)
                lookup, lookup_hit = lookup_arrays(b, rows)
                fr, _ = forward(model, tok, seg)
                for j in range(config.windows):
                    for i, h in enumerate(heads):
                        s = jax.device_get(eval_window(h.params, fr, segp, lwp, jnp.int32(j * body), lookup, lookup_hit))
                        s = {k: float(v) for k, v in s.items()}
                        prev = sums[i]
                        sums[i] = (
                            s
                            if prev is None
                            else {k: max(prev[k], s[k]) if k.endswith("max") else prev[k] + s[k] for k in s}
                        )
                del fr
            for i, h in enumerate(heads):
                fin = hd.finalize(sums[i])
                write_record(
                    eval_log, step=step, head=i, lr=h.lr, updates=h.updates, **{k: round(v, 5) for k, v in fin.items()}
                )
                logger.info(
                    "eval step %d head %d (lr %g): %s",
                    step,
                    i,
                    h.lr,
                    " ".join(
                        f"{k}={fin[k]:.4f}"
                        for k in sorted(fin)
                        if k.startswith("chain") or k.endswith(("top1", "accept", "greedy", "lookup", "max"))
                    ),
                )
            logger.info("eval done in %.0fs", time.time() - te)

        def save(tag: str) -> None:
            for i, h in enumerate(heads):
                extra = {"lr": h.lr, "updates": h.updates, "tag": tag}
                _save_atomically(h.params, hc, out / f"head{i}", extra)
            logger.info("saved heads (%s)", tag)

        if config.mode == RunMode.EVAL:
            evaluate(0)
            return
        if config.eval_every > 0:
            evaluate(0)
        tokens_seen = 0
        for step in range(steps_total):
            t_step = time.time()
            idx = order[(step * n + np.arange(n)) % len(order)]  # wraps: len(order) need not be a multiple of n
            (tok, seg, segp, lwp), label_tokens = put_rows([packs.row(int(i)) for i in idx])
            t_data = time.time() - t_step
            fr, overflow = forward(model, tok, seg)
            jax.block_until_ready(fr.hidden)
            t_fwd = time.time() - t_step - t_data
            records = {i: [] for i in range(len(heads))}
            for j in rng.permutation(config.windows):
                for i, h in enumerate(heads):
                    loss, aux, g, gsq = grads(h.params, fr, segp, lwp, jnp.int32(int(j) * body))
                    gsq = float(gsq)
                    gnorm = math.sqrt(gsq) if np.isfinite(gsq) else float("nan")
                    lr = lr_at(h.updates, updates_total, h.lr, config.warmup, config.min_lr_ratio)
                    if np.isfinite(gsq):  # a non-finite gradient skips the update
                        t = h.updates + 1
                        h.params, h.m, h.v = adam_update(
                            h.params,
                            h.m,
                            h.v,
                            g,
                            jnp.float32(min(1.0, config.clip / (gnorm + 1e-6))),
                            jnp.float32(lr),
                            jnp.float32(1 - ADAM_B1**t),
                            jnp.float32(1 - ADAM_B2**t),
                        )
                        h.updates = t
                    del g
                    records[i].append(
                        dict(loss=float(loss), gnorm=gnorm, lr=lr, **{k: float(v) for k, v in aux.items()})
                    )
            del fr
            t_all = time.time() - t_step
            tokens_seen += n * S
            for i, r in records.items():
                write_record(
                    train_log,
                    step=step,
                    head=i,
                    updates=heads[i].updates,
                    tokens=tokens_seen,
                    label_tokens=label_tokens,
                    drops=float(overflow),
                    t_data=round(t_data, 2),
                    t_fwd=round(t_fwd, 2),
                    t_step=round(t_all, 2),
                    **{k: float(np.mean([x[k] for x in r])) for k in r[0]},
                )
            if step % 10 == 0 or step < 3:
                logger.info(
                    "step %d/%d: forward %.1fs, total %.1fs (%.0f tok/s/device) | %s | memory %s",
                    step,
                    steps_total,
                    t_fwd,
                    t_all,
                    S / t_all,
                    " | ".join(
                        f"h{i} loss {np.mean([x['loss'] for x in r]):.4f} d1 "
                        f"{np.mean([x['d1/kl'] for x in r]):.4f} gn {r[-1]['gnorm']:.3f}"
                        for i, r in records.items()
                    ),
                    device_memory_gib(),
                )
            if config.eval_every > 0 and step > 0 and step % config.eval_every == 0:
                evaluate(step)
            if config.save_every > 0 and step > 0 and step % config.save_every == 0:
                save(f"step{step}")
        if config.eval_every > 0:
            evaluate(steps_total)
        save("final")
    train_log.close()
    eval_log.close()


@draccus.wrap()
def main(config: MtpTrainConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", TARGET_MEM_FRACTION)
    if config.moe_transport == MoeTransport.RAGGED_HOST:
        if config.moe_implementation != RAGGED_MOE_IMPLEMENTATION:
            raise ValueError(f"moe_transport ragged_host applies to {RAGGED_MOE_IMPLEMENTATION} only")
        os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "cuda_async")
        os.environ["XLA_FLAGS"] = " ".join([os.environ.get("XLA_FLAGS", ""), *HOST_TRANSPORT_XLA_FLAGS]).strip()
    else:
        _apply_hero_ep_runtime_defaults(
            inline_watch_enabled=False, moe_implementation=config.moe_implementation, remat_mode="recompute_all"
        )
        if config.moe_implementation == RAGGED_MOE_IMPLEMENTATION:
            verify_ragged_pjrt()
    mesh = compact_grug_mesh(expert_axis_size=jax.device_count(), replica_axis_size=1, model_axis_size=1)
    cfg = dataclasses.replace(
        export_config(config.checkpoint),
        capacity_factor=config.capacity_factor,
        attention_implementation=config.attention_implementation,
        moe_implementation=config.moe_implementation,
        report_capacity_overflow=True,
    )
    t0 = time.time()
    model = load_transformer(config.checkpoint, cfg, mesh)
    logger.info("target loaded in %.0fs, memory %s", time.time() - t0, device_memory_gib())
    run(config, model, mesh)


if __name__ == "__main__":
    main()
