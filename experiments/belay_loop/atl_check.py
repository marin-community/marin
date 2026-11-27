# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve ATL's emitted training commands and verify their realized schedules on CPU."""

import dataclasses
import json
import math
import os
import shlex
import sys
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from experiments.belay_loop import hlw_law
from experiments.belay_loop import speedrun_arm as sa


class CapturedTraining(Exception):
    """Stop at the child-process boundary, before any training or store I/O."""


def capture_command(cell):
    words = shlex.split(cell["command"])
    split = words.index("bash")
    env = dict(word.split("=", 1) for word in words[1:split])
    assert words[split : split + 3] == ["bash", "experiments/belay_loop/arm.sh", "gpu"]
    captured = {}

    def capture(variant, seed, steps, tag, fraction_base, fraction_span, **kwargs):
        captured.update(variant=variant, seed=seed, steps=steps, tag=tag, **kwargs)
        raise CapturedTraining

    with patch.dict(os.environ, env), patch.object(sa, "train_child", capture):
        with patch.object(sys, "argv", ["speedrun_arm", *words[split + 3 :]]):
            try:
                sa.main()
            except CapturedTraining:
                pass
        assert captured, "Command did not reach training boundary"
        cfg, _ = sa.build_config(
            captured["variant"],
            captured["seed"],
            captured["steps"],
            "atl-check",
            "/tmp/atl-check",
            captured["rung"],
            captured["extra_opt"],
            captured["grad_accum"],
        )
    return cfg, captured


def main():
    # Node atl1: ATL_CELLS names another manifest of the same schema (atl1_cells.json); the default is atl's own.
    manifest = json.loads(Path(os.environ.get("ATL_CELLS", "experiments/belay_loop/atl_cells.json")).read_text())
    report = []
    for cell in manifest["arms"]:
        cfg, captured = capture_command(cell)
        want = cell["coordinates"]
        steps = cell["budget"]
        rung = cell["rung"]
        opt = cfg.optimizer
        assert captured["seed"] == cell["seed"]
        assert captured["steps"] == cfg.trainer.trainer.num_train_steps == steps
        assert cfg.model.hidden_dim == int(rung[1:])
        assert cfg.trainer.trainer.train_batch_size == cell["batch"]
        assert opt.radial_muonh == want["carrier"]
        assert opt.radial_r0_mult == math.sqrt(8)
        assert opt.adam_lr_mult == want["A"]
        # j14145 (d7m): token_embed LR multiplier, absent = 1.0 (recipe update, token_embed in the Adam group).
        want_e = want.get("E", 1.0)
        assert opt.embed_lr_mult == want_e, (opt.embed_lr_mult, want_e)
        if want_e != 1.0:
            assert opt.embed_optimizer == "ademamix", opt.embed_optimizer
        else:
            assert opt.embed_optimizer == "adam_group", opt.embed_optimizer
        assert opt.radial_muonh_cap == want["cap"]
        assert cfg.model.logit_mult == (hlw_law.training_c(rung) if want["head"] == "hlw" else 1.0)
        fitted = sa.fit_hardware(cfg, cell["hardware"], cell["chips"] // 4 if cell["hardware"] == "GB200" else 1)
        assert fitted.trainer.grad_accum_microbatches == 1
        assert fitted.trainer.expert_axis_size * fitted.trainer.replica_axis_size == cell["chips"]
        assert not opt.muonw and not opt.muonc
        localized = sa.localize(fitted, sub=captured["tag"], wandb_name="check", wandb_id="attempt-one")
        again = sa.localize(fitted, sub=captured["tag"], wandb_name="check", wandb_id="attempt-two")
        assert localized.trainer.trainer.load_checkpoint_path == again.trainer.trainer.load_checkpoint_path
        assert localized.trainer.trainer.tracker.mode == "online"
        times = np.arange(steps)
        base = dataclasses.replace(opt, elr_table=None, elr_table_seq=None, adam_lr_mult=1.0)

        def evaluate(fn, times=times):
            return np.asarray(jax.jit(fn)(times))

        sched, base_sched = opt.annealed_schedules(steps), base.annealed_schedules(steps)
        angle = evaluate(sched["angle_lr"])
        ctrl = evaluate(base_sched["angle_lr"])
        np.testing.assert_array_equal(evaluate(sched["head_lr"]), evaluate(base_sched["head_lr"]))
        np.testing.assert_array_equal(evaluate(opt.muonh_schedule(steps)), evaluate(base.muonh_schedule(steps)))
        warm = int(sa.RECIPE_WARMUP * steps)
        np.testing.assert_array_equal(angle[:warm], ctrl[:warm])
        assert angle[-1] == ctrl[-1]
        realized_c = float(angle.astype(np.float64).sum() / ctrl.astype(np.float64).sum())
        assert abs(realized_c - want["C"]) < 1e-6
        row = dict(
            name=cell["name"],
            steps=steps,
            batch=cell["batch"],
            coordinates=want,
            realized_C=realized_c,
            logit_mult=cfg.model.logit_mult,
            checkpoint_path=localized.trainer.trainer.checkpointer.base_path,
        )
        if want["tail"] == "air":
            table = json.loads(Path(opt.elr_table).read_text())["sequences"][opt.elr_table_seq]
            info = table["air"]
            assert math.isclose(info["air_cum_path"] / info["air_cum_ctrl"], want["C"], rel_tol=1e-9)
            assert info["air_alpha"] / info["air_K"] == want["alpha_over_K"]
            assert info["air_alpha_div"] == 4.0
            path = np.asarray(table["matrix"])
            k = np.arange(steps - warm)
            q = (1 + k / ((steps - warm - 1) / 4)) ** -0.5
            formula = path[-1] + (path[warm] - path[-1]) * (q - q[-1]) / (1 - q[-1])
            np.testing.assert_allclose(path[warm:], formula, atol=1e-12, rtol=0)
            np.testing.assert_allclose(angle[warm:-1] / opt.learning_rate, path[warm:-1], atol=1e-7, rtol=1e-6)
            row["air"] = info
        else:
            np.testing.assert_array_equal(angle, ctrl)
        report.append(row)
        sa.progress(len(report) / len(manifest["arms"]), cells_checked=len(report))
    out = dict(
        metrics=dict(dispatch_check_pass=1, cells_checked=len(report)), state={}, cost=0.0, tracking_url="", cells=report
    )
    (sa.run_dir() / "result.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["metrics"]))


if __name__ == "__main__":
    main()
