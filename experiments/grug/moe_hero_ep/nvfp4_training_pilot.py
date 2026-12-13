# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare routed-expert precision on two B200s using byte-level Tiny Shakespeare."""

import argparse
import hashlib
import json
import math
import os
import time
import urllib.request
from pathlib import Path

import jax
import jmp
import numpy as np
import optax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.data.text.examples import GrugLmExample
from levanter.grug.grug_moe import MOE_DROPPED_ASSIGNMENTS_METRIC, MOE_VALID_ASSIGNMENTS_METRIC
from levanter.grug.mxfp8 import ExpertMxfp8
from levanter.grug.sharding import compact_grug_mesh

from experiments.grug.moe_hero_ep.model import GrugModelConfig, apply_qb_betas
from experiments.grug.moe_hero_ep.train import (
    GRAD_NORM_METRIC,
    _apply_hero_ep_runtime_defaults,
    _make_train_step,
    initial_state,
)

CORPUS_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt"
)
CORPUS_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
SEED = 20261202
BATCH = 32
LENGTH = 256
STEPS = 256
EVAL_EVERY = 8
EVAL_BATCHES = 8
TARGET_NATS_PER_BYTE = 2.50


def _data(corpus_path: Path | None):
    if corpus_path is None:
        with urllib.request.urlopen(CORPUS_URL, timeout=30) as response:
            corpus = response.read()
    else:
        corpus = corpus_path.read_bytes()
    if hashlib.sha256(corpus).hexdigest() != CORPUS_SHA256:
        raise ValueError("Tiny Shakespeare corpus checksum mismatch")
    data = np.frombuffer(corpus, dtype=np.uint8)
    split = len(data) * 9 // 10
    starts = np.random.default_rng(SEED).integers(0, split - LENGTH + 1, size=(STEPS, BATCH), dtype=np.int32)
    # Non-overlapping windows held fixed for all checkpoints and both arms.
    val_starts = np.linspace(split, len(data) - LENGTH, EVAL_BATCHES * BATCH, dtype=np.int32)
    return data, split, starts, val_starts.reshape(EVAL_BATCHES, BATCH)


def _parameter_digest(params) -> str:
    # Static config fields differ between arms. Compare the actual initial parameter arrays.
    digest = hashlib.sha256()
    for leaf in jax.tree.leaves(params):
        digest.update(np.asarray(leaf).tobytes())
    return digest.hexdigest()


def _emit(event, **values):
    print(json.dumps({"event": event, **values}, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=("mxfp8", "nvfp4"))
    parser.add_argument("--corpus", type=Path, help="Local copy of the pinned Tiny Shakespeare input.txt")
    args = parser.parse_args()
    started = time.monotonic()
    precision = ExpertMxfp8.ALL if args.arm == "mxfp8" else ExpertMxfp8.NVFP4
    config = GrugModelConfig(
        vocab_size=256,
        hidden_dim=512,
        intermediate_dim=512,
        shared_expert_intermediate_dim=512,
        num_experts=8,
        num_experts_per_token=2,
        num_layers=6,
        num_heads=8,
        num_kv_heads=2,
        max_seq_len=LENGTH,
        sliding_window=128,
        capacity_factor=1.25,
        report_capacity_overflow=True,
        moe_implementation="ragged_all_to_all",
        expert_mxfp8=precision,
        attention_implementation="reference",
    )
    _apply_hero_ep_runtime_defaults(
        inline_watch_enabled=False, moe_implementation=config.moe_implementation, remat_mode=config.remat_mode
    )
    devices = jax.local_devices()
    if jax.process_count() != 1 or len(devices) != 2 or any("B200" not in d.device_kind for d in devices):
        raise ValueError(f"The matched pilot requires two B200s on one host, found {devices}")
    data, split, starts, val_starts = _data(args.corpus)
    optimizer = optax.adamw(learning_rate=3e-4, b1=0.9, b2=0.95, weight_decay=0.1)
    mp = jmp.get_policy("params=float32,compute=bfloat16,output=float32")
    mesh = compact_grug_mesh(expert_axis_size=2)
    schedule_digest = hashlib.sha256(starts.tobytes() + val_starts.tobytes()).hexdigest()
    with jax.set_mesh(mesh):
        sharding = NamedSharding(mesh, P(("replica_dcn", "data", "expert"), None))
        weights = np.ones((BATCH, LENGTH), np.float32)
        # The last position of each window has no next byte in this example.
        weights[:, -1] = 0
        loss_weight = jax.device_put(weights, sharding)
        positions = np.arange(LENGTH)

        def batch(offsets):
            tokens = data[offsets[:, None] + positions].astype(np.int32)
            return GrugLmExample(tokens=jax.device_put(tokens, sharding), loss_weight=loss_weight)

        @jax.jit
        def initialize(key):
            return initial_state(config, optimizer=optimizer, mp=mp, key=key, ema_beta=None)

        @jax.jit
        def validation_loss(params, pending_qb_betas, example):
            model = mp.cast_to_compute(apply_qb_betas(params, pending_qb_betas))
            return model.next_token_loss(example.tokens, example.loss_weight, mask=example.attn_mask)

        state = jax.block_until_ready(initialize(jax.random.key(SEED)))
        _emit(
            "protocol",
            arm=args.arm,
            seed=SEED,
            initial_params_sha256=_parameter_digest(state.params),
            corpus_sha256=CORPUS_SHA256,
            corpus_bytes=len(data),
            train_end=split,
            tokenizer="raw_bytes",
            starts_sha256=schedule_digest,
            batch_size=BATCH,
            sequence_length=LENGTH,
            steps=STEPS,
            eval_every=EVAL_EVERY,
            eval_batches=EVAL_BATCHES,
            target_nats_per_byte=TARGET_NATS_PER_BYTE,
            expert_precision=precision.value,
            device_kinds=[d.device_kind for d in devices],
            jax_version=jax.__version__,
            xla_flags=os.environ.get("XLA_FLAGS", ""),
        )
        val_batches = [batch(offsets) for offsets in val_starts]
        sample = batch(starts[0])
        train = _make_train_step(
            optimizer,
            mp,
            z_loss_weight=0.0,
            ema_beta=None,
            max_grad_norm=1.0,
            rounding_seed=SEED if precision == ExpertMxfp8.NVFP4 else None,
        )
        compile_start = time.monotonic()
        step_fn = train.lower(state, sample).compile()
        eval_fn = validation_loss.lower(state.params, state.pending_qb_betas, val_batches[0]).compile()
        compile_seconds = time.monotonic() - compile_start

        def evaluate():
            losses = [float(eval_fn(state.params, state.pending_qb_betas, example)) for example in val_batches]
            loss = float(np.mean(losses))
            if not math.isfinite(loss):
                raise FloatingPointError(f"Non-finite validation loss: {losses}")
            return loss

        loss = evaluate()
        ready_seconds = time.monotonic() - started
        _emit(
            "validation",
            step=0,
            input_tokens=0,
            predicted_bytes=0,
            loss=loss,
            compile_seconds=compile_seconds,
            seconds_from_start=ready_seconds,
        )
        train_seconds = 0.0
        wall_start = time.monotonic()
        target = None
        if loss <= TARGET_NATS_PER_BYTE:
            target = {"step": 0, "train_seconds": 0.0, "wall_seconds": 0.0, "seconds_from_start": ready_seconds}
        durations = []
        for step, offsets in enumerate(starts, start=1):
            before = time.monotonic()
            state, metrics, _ = jax.block_until_ready(step_fn(state, batch(offsets)))
            elapsed = time.monotonic() - before
            durations.append(elapsed)
            train_seconds += elapsed
            train_loss = float(metrics["train/loss"])
            grad_norm = float(metrics[GRAD_NORM_METRIC])
            if not math.isfinite(train_loss) or not math.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite training at step {step}: loss={train_loss}, grad_norm={grad_norm}")
            if step % EVAL_EVERY == 0:
                loss = evaluate()
                checkpoint_time = time.monotonic()
                dropped = int(np.asarray(metrics[MOE_DROPPED_ASSIGNMENTS_METRIC]).sum())
                valid = int(np.asarray(metrics[MOE_VALID_ASSIGNMENTS_METRIC]).sum())
                checkpoint = {
                    "step": step,
                    "train_seconds": train_seconds,
                    "wall_seconds": checkpoint_time - wall_start,
                    "seconds_from_start": checkpoint_time - started,
                }
                _emit(
                    "validation",
                    **checkpoint,
                    input_tokens=step * BATCH * LENGTH,
                    predicted_bytes=step * BATCH * (LENGTH - 1),
                    loss=loss,
                    train_loss=train_loss,
                    grad_norm=grad_norm,
                    dropped_fraction=dropped / valid,
                )
                if target is None and loss <= TARGET_NATS_PER_BYTE:
                    target = checkpoint
        _emit(
            "result",
            arm=args.arm,
            final_validation_loss=loss,
            first_target=target,
            train_seconds=train_seconds,
            wall_seconds=time.monotonic() - wall_start,
            seconds_from_start=time.monotonic() - started,
            compile_seconds=compile_seconds,
            input_tokens_per_second=STEPS * BATCH * LENGTH / train_seconds,
            predicted_bytes_per_second=STEPS * BATCH * (LENGTH - 1) / train_seconds,
            median_step_seconds=float(np.median(durations)),
            peak_bytes_per_device=[(d.memory_stats() or {}).get("peak_bytes_in_use") for d in devices],
        )


if __name__ == "__main__":
    main()
