# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Planner q0160: the speedrun on one TPU host. The TPU layout must change only where the run lands (experts over the
host's chips, the off-GPU kernels of the same math, the eval batch, microbatches) and leave the model, the global batch,
the schedule, the data and the optimizer exactly as the GB200 tray's (known good: bsb/bsx/uhs2 ran that layout)."""

import dataclasses
import os

import pytest

from experiments.belay_loop import speedrun_arm as sa


@pytest.fixture
def tpu_env(monkeypatch):
    def set_host(pool, chips):
        monkeypatch.setenv("LOOP_POOL", pool)
        monkeypatch.setenv("TPU_VISIBLE_CHIPS", ",".join(str(i) for i in range(chips)))

    yield set_host
    for kind in [k for k in sa.HARDWARE if sa.is_tpu(k)]:
        sa.HARDWARE.pop(kind)


@pytest.mark.parametrize(
    "pool,chips,kind,variant",
    [("v4-512", 4, "TPU-v4", "v4-8"), ("v4-32", 4, "TPU-v4", "v4-8"), ("v4-8", 4, "TPU-v4", "v4-8"),
     ("v5e-4", 4, "TPU-v5e", "v5litepod-4"), ("v5e-8", 8, "TPU-v5e", "v5litepod-8"), ("v5p-8", 4, "TPU-v5p", "v5p-8"),
     ("v6e-4", 4, "TPU-v6e", "v6e-4")],
)  # fmt: skip
def test_tpu_hosts_are_detected_without_jax(tpu_env, pool, chips, kind, variant):
    tpu_env(pool, chips)
    assert sa.detect_hardware() == (kind, [f"TPU {kind.removeprefix('TPU-')}"] * chips)
    assert sa.HARDWARE[kind] == chips and sa.TPU_VARIANTS[(kind.removeprefix("TPU-"), chips)] == variant
    assert sa.hardware_suffix() == f"-tpu-{kind.removeprefix('TPU-')}"


def test_gpu_hosts_keep_their_smoke_tags(monkeypatch):
    for name in ("LOOP_POOL", "TPU_ACCELERATOR_TYPE", "TPU_VISIBLE_CHIPS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOOP_POOL", "gb200")
    if not os.path.exists("/dev/accel0"):
        assert sa.tpu_generation() is None and sa.hardware_suffix() == ""


def test_grad_accum_is_passed_at_d512():
    args = sa.recipe_args("muonc-tld", 0, 3030, "x", "d512", grad_accum=4)
    assert args[args.index("--grad-accum") + 1] == "4"
    assert "--grad-accum" not in sa.recipe_args("muonc-tld", 0, 3030, "x", "d512")  # unchanged without it


# The two q0160 smoke cells, as ``ladder`` builds them: MuonC + tl-d at lambda 0.4 (bsx/bsb) and nonsi + tl-d at r0 x2.83 (bsx).
CELLS = {
    "muonc-tld": sa.ladder_label("muonc-tld", 1.0, 0.4, 0.05, 3030)[1],
    "nonsi-tld": sa.ladder_label("nonsi-tld", 1.0, 0.1, 0.1, 3030, r0_mult=2.8284271247461903)[1],
}


def built(variant, grad_accum=None):
    extra = CELLS[variant]
    try:
        config, _ = sa.build_config(variant, 0, 3030, "tpu-test", "/tmp/tpu-test", "d512", extra, grad_accum)
    except Exception as exc:  # noqa: BLE001 - building reads the eval sets' records from the CoreWeave caches
        pytest.skip(f"config build needs the data caches: {exc!r}")
    return config


@pytest.mark.parametrize("variant", sorted(CELLS))
def test_tpu_layout_changes_only_the_layout(tpu_env, variant):
    tpu_env("v4-512", 4)
    kind, _ = sa.detect_hardware()
    gb = sa.fit_hardware(built(variant), "GB200")
    config = built(variant, 4)
    tpu = sa.fit_hardware(config, kind)
    assert tpu.trainer.expert_axis_size == gb.trainer.expert_axis_size == 4
    assert tpu.trainer.grad_accum_microbatches == 4 and gb.trainer.grad_accum_microbatches == 1
    assert tpu.trainer.trainer.train_batch_size == gb.trainer.trainer.train_batch_size == 128
    assert tpu.resources.device.variant == "v4-8"
    assert tpu.model.sconv_impl == "reference" and gb.model.sconv_impl == "triton_gpu"
    assert dataclasses.replace(tpu.model, sconv_impl=gb.model.sconv_impl) == gb.model
    assert tpu.optimizer == gb.optimizer
    assert tpu.trainer.trainer.num_train_steps == gb.trainer.trainer.num_train_steps == 3030
    assert tpu.trainer.trainer.seed == gb.trainer.trainer.seed
    assert tpu.eval.eval_batch_size == sa.TPU_EVAL_PER_DEVICE * 4
    assert tpu.eval.dropless_eval_moe_implementation == "scatter"
    assert dataclasses.replace(tpu.eval, eval_batch_size=gb.eval.eval_batch_size,
                               dropless_eval_moe_implementation=gb.eval.dropless_eval_moe_implementation) == gb.eval  # fmt: skip
    assert tpu.data == gb.data


def test_a_tpu_slice_is_named_as_cloud_tpu_names_it():
    assert [sa.tpu_slice_variant(gen, chips) for gen, chips in (("v4", 64), ("v4", 16), ("v5p", 32), ("v6e", 16), ("v5e", 16))] == [
        "v4-128", "v4-32", "v5p-64", "v6e-16", "v5litepod-16"]


@pytest.mark.parametrize("variant", sorted(CELLS))
def test_a_whole_slice_is_data_parallel_over_its_hosts(tpu_env, monkeypatch, variant):
    """The loop's whole_slice pool (v4-128: 16 hosts of 4 chips, one JAX process each): hosts are replicas, experts stay on
    each host's chips, and only the layout changes from one host's (the GB200 gang's layout, node l16)."""
    tpu_env("v4-128-whole", 4)
    kind, _ = sa.detect_hardware()
    monkeypatch.setenv("LOOP_NUM_TASKS", "1")
    host = sa.fit_hardware(built(variant, 8), kind)
    monkeypatch.setenv("LOOP_NUM_TASKS", "16")
    whole = sa.fit_hardware(built(variant), kind, 16)
    assert (whole.trainer.replica_axis_size, whole.trainer.expert_axis_size, whole.trainer.grad_accum_microbatches) == (16, 4, 1)
    assert (host.trainer.replica_axis_size, host.trainer.expert_axis_size, host.trainer.grad_accum_microbatches) == (1, 4, 8)
    assert whole.resources.device.variant == "v4-128" and host.resources.device.variant == "v4-8"
    assert whole.trainer.trainer.train_batch_size == host.trainer.trainer.train_batch_size == 128
    assert whole.eval.eval_batch_size == sa.TPU_EVAL_PER_DEVICE * 64
    assert whole.model == host.model and whole.optimizer == host.optimizer and whole.data == host.data
    assert whole.trainer.trainer.num_train_steps == host.trainer.trainer.num_train_steps
    assert whole.trainer.trainer.seed == host.trainer.trainer.seed
    with pytest.raises(RuntimeError, match="does not split"):
        sa.fit_hardware(built(variant, 4), kind, 16)  # 128 sequences can't be 4 microbatches over 64 chips
    with pytest.raises(RuntimeError, match="16 TPU hosts in a job of 1"):
        monkeypatch.setenv("LOOP_NUM_TASKS", "1")
        sa.fit_hardware(built(variant), kind, 16)


def test_the_recorder_takes_only_its_own_runs_url():
    """On a whole slice the loop's task 0 may be any JAX process; a process other than JAX's 0 has a disabled W&B run whose
    URL is not the arm's (wsl-check r13738)."""
    run = type("Run", (), {})()
    tracker = type("Tracker", (), {"run": run})()
    recorder = sa.Recorder()
    recorder.run_id = "bs-r1-x-gang"
    run.url = "https://wandb.ai/e/p/runs/dummy-x5hq15zk"
    recorder.record(tracker, {}, 0)
    assert recorder.url is None
    run.url = "https://wandb.ai/e/p/runs/bs-r1-x-gang"
    recorder.record(tracker, {}, 1)
    assert recorder.url == run.url


def test_a_batch_that_does_not_split_is_refused(tpu_env):
    tpu_env("v5e-8", 8)
    kind, _ = sa.detect_hardware()
    config = built("muonc-tld", 16)
    with pytest.raises(RuntimeError, match="does not split"):
        sa.fit_tpu(dataclasses.replace(config, trainer=dataclasses.replace(config.trainer, grad_accum_microbatches=32)), kind)


def test_off_gpu_batched_newton_schulz_matches_the_local_one():
    """r2256: off-GPU the batched (QuACK) Newton-Schulz now forms X X^T through XLA; it must equal the per-matrix NS."""
    import jax
    import jax.numpy as jnp

    from experiments.grug.fast_track import grugmuon_stacked as gm

    if jax.default_backend() == "gpu":
        pytest.skip("checks the off-GPU path")
    x = jax.random.normal(jax.random.PRNGKey(0), (3, 64, 96), jnp.float32)
    gram = gm._xla_symmetric_gemm(x.astype(jnp.bfloat16))
    ref = jnp.einsum("lmk,lnk->lmn", x.astype(jnp.bfloat16).astype(jnp.float32), x.astype(jnp.bfloat16).astype(jnp.float32))
    assert gram.dtype == jnp.bfloat16 and gram.shape == (3, 64, 64)
    assert float(jnp.max(jnp.abs(gram.astype(jnp.float32) - ref) / (jnp.abs(ref) + 1.0))) < 1e-2
    for shape in ((3, 64, 96), (3, 96, 64)):
        x = jax.random.normal(jax.random.PRNGKey(1), shape, jnp.float32)
        batched = gm._newtonschulz_batched_syrk(x, 5, 1e-7, "quintic")
        local = jnp.stack([gm._zeropower_via_newtonschulz_local(m, 5, 1e-7, "quintic") for m in x])
        assert batched.shape == x.shape
        assert float(jnp.max(jnp.abs(batched - local))) < 2e-2
