"""Belay's MuonH baseline at d1536, without (``baseline``) and with (``air``) the AIR matrix angle schedule.

The baseline ladder (belay-8min-ckpt-oct20, s7n) stops at d1280, so CE at d1536 was read against an extrapolated fit;
``baseline`` gives the rung its own run. ``air`` is the same recipe with only the MuonH matrix angle path replaced by the
AIR table the WN default uses (alpha = K/4, cumulative angle x1.05): MuonH's own X0250 -> X0281 step. Everything else
(fixed-radius MuonH, AdamH head, the recipe's Adam side) is the baseline's. Same d1536 architecture, layout and seed-0 data
order as X0281 r13831 and the WN default r13947 (``historical_center``). ``D1536_MUONH`` selects the variant."""

import dataclasses
import os
import uuid
from datetime import timedelta

import fsspec
import jax
from jax.experimental import multihost_utils

from experiments.belay import d1536_verify as pair_log
from experiments.belay_loop import speedrun_arm as arm
from experiments.grug.fast_track import belay_s7, train

ISSUE = "https://github.com/marin-community/marin/issues/11785"
VARIANTS = ("baseline", "air")
VARIANT_ENV = "D1536_MUONH"


def build(variant, store, name):
    if variant not in VARIANTS:
        raise ValueError(f"{VARIANT_ENV} must be one of {VARIANTS}, got {variant!r}")
    steps = belay_s7.RUNGS["d1536"][1]
    _, options = arm.ladder_label("control", 1.0, 0.05, 0.05, steps=steps)
    if variant == "air":
        table = arm.air_table("air", steps, alpha_div=4.0, cumulative_mult=1.05)
        options, _ = arm.elt_table_extras(options, table, steps)
    config, _ = arm.build_config("control", 0, steps, name, store + "/run", "d1536", options, grad_accum=4)
    arm.check_recipe_assumptions(config)
    return config


def check(cfg, variant):
    """The recipe's MuonH baseline at d1536; ``air`` differs only in the matrix angle table."""
    t = cfg.trainer.trainer
    assert (
        cfg.model.hidden_dim,
        cfg.model.num_layers,
        t.train_batch_size,
        cfg.model.max_seq_len,
        t.num_train_steps,
    ) == (1536, 20, 1024, 4096, 35568)
    opt = cfg.optimizer
    assert not opt.radial_muonh and not opt.muonw and not opt.radial_pin and not opt.adam_align, opt
    assert opt.embed_lr_mult == 1.0, opt
    assert (opt.elr_table is not None) == (variant == "air"), opt
    assert cfg.trainer.grad_accum_microbatches == 4 and cfg.trainer.expert_axis_size == 8 and t.seed == 0


def main():
    variant = os.environ.get(VARIANT_ENV, "")
    store = os.environ["LOOP_GCS_DIR"].rstrip("/")
    os.environ.setdefault("MARIN_PREFIX", arm.DATA_PREFIX)
    os.environ.setdefault("MARIN_TEMP_PREFIX", store + "/tmp")
    name = os.environ["LOOP_RUN_ID"] + f"-d1536-muonh-{variant}-s0"
    cfg = build(variant, store, name)
    t = cfg.trainer.trainer
    tracker = dataclasses.replace(
        t.tracker,
        entity=os.environ.get("WANDB_ENTITY") or "marin-community",
        project=os.environ.get("WANDB_PROJECT") or "belay-wn",
        group="d1536-center-x0281-s0",
        name=name,
        id=uuid.uuid4().hex[:16],
        resume="never",
        mode="online",
        background=False,
        tags=["d1536", "muonh-baseline", "seed0", "issue-11785"] + (["air"] if variant == "air" else []),
    )
    ck = dataclasses.replace(
        t.checkpointer,
        base_path=store + "/checkpoints",
        temporary_base_path=store + "/rolling",
        save_interval=timedelta(minutes=20),
        append_run_id_to_base_path=False,
        keep=[{"every": 1, "until": 1}],
        keep_last_temporary_checkpoints=2,
    )
    fs, root = fsspec.core.url_to_fs(store)
    predecessor = os.environ.get("BELAY_PAIR_PREDECESSOR")
    require_restore = bool(predecessor) or fs.exists(root + "/started-step-one.json")
    if require_restore:
        os.environ["BELAY_HISTORICAL_RESTORE_EXPECTED"] = "1"
    t = dataclasses.replace(
        t,
        tracker=tracker,
        checkpointer=ck,
        load_checkpoint=True if require_restore else None,
        load_checkpoint_path=[ck.base_path, ck.temporary_base_path]
        + ([predecessor + "/rolling", predecessor + "/checkpoints"] if predecessor else []),
        allow_partial_checkpoint=False,
    )
    cfg = dataclasses.replace(
        cfg, trainer=dataclasses.replace(cfg.trainer, trainer=t, replica_axis_size=4, completion_marker_path=None)
    )
    check(cfg, variant)
    os.environ.update(
        BELAY_PAIR_VARIANT=f"muonh-{variant}",
        BELAY_PAIR_STORE=store,
        BELAY_PAIR_REVISION=os.environ.get("LOOP_GIT_COMMIT", ""),
        BELAY_PAIR_ISSUE=ISSUE,
    )
    train._apply_runtime_defaults(
        inline_watch_enabled=t.watch.is_enabled,
        ragged_transport=cfg.ragged_transport,
        processes_per_task=cfg.processes_per_task,
    )
    pair_log.install_logging()
    train._run_grug_local(cfg)
    if jax.process_index() == 0:
        pair_log.result()
    multihost_utils.sync_global_devices("d1536_muonh_completed")
    os._exit(0)


if __name__ == "__main__":
    main()
