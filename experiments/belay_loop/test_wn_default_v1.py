# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""WN default v1 recipe file: every setting reaches the optimizer, and the commands are the controls' commands."""

import re
from pathlib import Path

import pytest

from experiments.belay_loop import speedrun_arm as sa
from experiments.belay_loop import wn_default_v1 as rec
from experiments.grug.fast_track import belay_s7

HERE = Path(__file__).resolve().parent
LOGGING_ONLY = ("PSN_SLICE_NORMS", "KEEP_TRAIN_LOSS", "LOOP_HIDDEN_NORM_EVERY", "LOOP_ANGLE_EVERY", "LOOP_CHIPS")

# The commands the default-v1 controls ran (campaign ledger), without their LAD_INDEX.
R14007 = ("env LOOP_CHIPS=8 PSN_SLICE_NORMS=1 KEEP_TRAIN_LOSS=1 LOOP_HIDDEN_NORM_EVERY=10 LOOP_ANGLE_EVERY=10 "
          "ADAM_LR_MULT=1 ELR_AIR=air AIR_ALPHA_DIV=4 AIR_CUM_MULT=1.05 RADIAL_CAP=2 RADIAL_PIN=family "
          "RADIAL_PIN_RHO=1.25 ADAM_ALIGN=muonc bash experiments/belay_loop/arm.sh gpu ladder --rung d512 "
          "--num-steps 3030 --variant softcap-tld-hlw-speedrun --seed 408 --r0-mult 2.8284271247461903 --grad-accum 1")


def test_optimizer_settings_reach_the_config():
    env = rec.env_for("d512")
    assert sa.radial_cap_from_env("softcap-tld-hlw-d512", env) == 2.0
    assert sa.adam_lr_mult_from_env(env) == 1.0
    pin, _ = sa.radial_pin_extras((), env)
    assert set(pin) == {"radial_pin=family", "radial_pin_rho=1.25"}
    align, _ = sa.adam_align_extras((), env)
    assert align == ("adam_align=muonc",)
    steps = belay_s7.RUNGS["d512"][1]
    air = sa.air_table_from_env(steps, env)
    assert air is not None and air["seq"] == "air"
    assert air["entry"] == sa.air_table("air", steps, alpha_div=4.0, cumulative_mult=1.05)["entry"]
    assert air["entry"] != sa.air_table("air", steps)["entry"]  # the K/4 x1.05 settings change the path


def test_every_key_is_read():
    """A misspelt key would be silently ignored by ``env``; every key must be one the arm reads."""
    src = (HERE / "speedrun_arm.py").read_text()
    for key in [*rec.ENV, "LOOP_CHIPS"]:
        assert re.search(rf"[\"']{key}[\"']", src), key
    assert set(rec.ENV) - set(LOGGING_ONLY) == {
        "ADAM_LR_MULT", "ELR_AIR", "AIR_ALPHA_DIV", "AIR_CUM_MULT", "RADIAL_CAP", "RADIAL_PIN", "RADIAL_PIN_RHO",
        "ADAM_ALIGN",
    }


@pytest.mark.parametrize("rung", list(rec.RUNGS))
def test_rungs_are_known(rung):
    r = rec.RUNGS[rung]
    variant = r.args[r.args.index("--variant") + 1]
    assert variant in sa.VARIANTS
    setting = r.args[r.args.index("--rung") + 1]
    if "--num-steps" not in r.args:
        assert belay_s7.RUNGS[setting][1] == r.steps


def test_speedrun_command_is_the_controls():
    assert rec.command("speedrun") == R14007
    assert rec.command("speedrun", "s3://x/i").startswith("env LAD_INDEX=s3://x/i LOOP_CHIPS=8 ")
    assert " tpu ladder " in rec.command("speedrun-tpu") and "LOOP_CHIPS" not in rec.command("speedrun-tpu")
    assert "ARM_MODULE=experiments.belay.historical_center" in rec.command("d1536")
