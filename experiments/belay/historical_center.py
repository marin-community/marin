"""Run the r13788 center on the d1536 architecture and the paired X0281 execution layout."""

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

SOURCE = "4e4aee1da6a5ce577ef398c1db10c2d5c3f39bb5"
ISSUE = "https://github.com/marin-community/marin/issues/11785"


def build(rung, store, name):
    steps = belay_s7.RUNGS[rung][1]
    variant = "softcap-tld-hlw-" + rung
    _, options = arm.ladder_label(variant, 1.0, 0.05, 0.05, steps=steps, r0_mult=8**0.5)
    table = arm.air_table("air", steps, alpha_div=4.0, cumulative_mult=1.05)
    options, _ = arm.elt_table_extras(options, table, steps)
    if os.environ.get(arm.ADAM_ALIGN_ENV):
        # Node aam (2026-12-04): X0281s Adam side in place of the recipes embedding LR x4 (adam_align).
        options, _ = arm.adam_align_extras((*options, "radial_muonh_cap=2"))
    else:
        options, _ = arm.embed_lr_mult_extras((*options, "radial_muonh_cap=2"), 4.0)
    # Node pinb (2026-12-02): RADIAL_PIN / RADIAL_PIN_RHO put a (bounded) pin on the learned radii; unset: as before.
    options, _ = arm.radial_pin_extras(options)
    config, _ = arm.build_config(
        variant,
        1 if rung == "d1280" else 0,
        steps,
        name,
        store + "/run",
        rung,
        options,
        grad_accum=1 if rung == "d1280" else 4,
    )
    arm.check_recipe_assumptions(config)
    return config


def main():

    store = os.environ["LOOP_GCS_DIR"].rstrip("/")
    os.environ.setdefault("MARIN_PREFIX", arm.DATA_PREFIX)
    os.environ.setdefault("MARIN_TEMP_PREFIX", store + "/tmp")
    _, pin_label = arm.radial_pin_extras(())
    _, align_label = arm.adam_align_extras(())
    pin_label += align_label
    name = os.environ["LOOP_RUN_ID"] + "-d1536-historical-center" + pin_label + "-s0"
    cfg = build("d1536", store, name)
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
        tags=["d1536", "historical-center", "r13788-recipe", "seed0", "issue-11785"] + (["radial" + pin_label] if pin_label else []),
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
    # A resume arm names the stopped arm's store; its checkpoints are read after this arm's own.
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
    assert (
        cfg.model.hidden_dim,
        cfg.model.num_layers,
        t.train_batch_size,
        cfg.model.max_seq_len,
        t.num_train_steps,
    ) == (1536, 20, 1024, 4096, 35568)
    opt = cfg.optimizer
    want_pin = os.environ.get("RADIAL_PIN") or ""
    want_rho = float(os.environ.get("RADIAL_PIN_RHO") or 0.0)
    assert (opt.radial_muonh, opt.radial_muonh_cap, opt.radial_pin, opt.radial_pin_rho) == ("softcap", 2.0, want_pin, want_rho), opt
    want_align = os.environ.get(arm.ADAM_ALIGN_ENV) or ""
    assert (opt.adam_align, opt.embed_lr_mult) == (want_align, 1.0 if want_align else 4.0), opt
    assert (
        cfg.trainer.save_checkpoints
        and cfg.trainer.grad_accum_microbatches == 4
        and cfg.trainer.expert_axis_size == 8
        and t.seed == 0
    )
    os.environ.update(
        BELAY_PAIR_VARIANT="historical-center",
        BELAY_PAIR_STORE=store,
        BELAY_PAIR_REVISION=SOURCE,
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
    multihost_utils.sync_global_devices("d1536_historical_center_completed")
    os._exit(0)


if __name__ == "__main__":
    main()
