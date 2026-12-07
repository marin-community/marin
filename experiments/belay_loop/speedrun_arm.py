# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Research-loop arm driver for the Marin Belay speedrun (belay-wn plan node bs) on one 8xH100 host.

The speedrun's baseline command is ``experiments.grug.fast_track.belay_s7 --ladder s7n --size d512 --num-steps 3030``
(``experiments/belay/config.py``, Track ``speedrun``). Belay submits it as an Iris job whose coordinator dispatches the
train child through Fray. A research-loop arm already owns one 8xH100 host, so this driver builds exactly that run's
``GrugRunConfig`` through the same launcher (``belay_s7.recipe_args`` -> ``launch.main``) and runs the recipe's own
in-process entry point ``train._run_grug_local`` here, with the env the dispatcher would give the child
(``_apply_runtime_defaults`` + ``resolve_training_env``). Only bookkeeping changes: W&B goes to the campaign's project,
checkpoints and outputs to ``$LOOP_GCS_DIR``, and each run gets one W&B run per process attempt.

Commands:
  pair  --variant {softcap,nonsi} --seed S : same-seed control and variant on this host (order alternates with the
        seed), stage A at the baseline's 3030 steps; stage B (equal time) when the variant's s/step differs from the
        control's by more than 1%: the variant again at round(3030 * control s/step / variant s/step) steps.
  single --variant V --seed S [--num-steps N] : one run (the control arm).
  bsn-eqtime --seed S                      : node bsn Stage B: five arms at 3030 steps, then each at round(480 s / its
        own s/step) steps with its whole schedule refitted (one 8xH100 node).
  seedset --seed S [--variants a,b,...] [--stage-b] : node bs2: every variant at one seed on this host (control
        included, so each seed's runs are paired on one hardware type), stage A at 3030 steps; with --stage-b
        (H100 only) each candidate whose s/step differs from this host's control by more than 1% is rerun at equal
        time.
  run-one ...                              : one training process (used by the two above).
  check                                    : CPU: build every variant's config (reads the eval sets' records).
"""

import argparse
import dataclasses
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

DATA_PREFIX = "s3://marin-us-east-02a/marin"
BASELINE_STEPS = 3030
BASELINE_PALOMA_MACRO = 3.0441  # belay-8min-ckpt-oct20 (experiments/belay/config.py)
STEP_TIME_TOLERANCE = 0.01
SKIP_STEPS = 5  # Belay's results.SKIP_STEPS: compile and warm-up steps left out of the median s/step
PALOMA_MACRO = "eval/paloma/macro_loss"
PALOMA_MACRO_BPB = "eval/paloma/macro_bpb"
SOFTCAP = ("radial_muonh=softcap", "radial_muonh_cap=2.0")
LQK = ("learnable_qk_mult=true",)
# variant -> (--opt-set settings, --model-set settings). lqk: the recipe's learnable_qk_mult (plan revision 166).
VARIANTS = {
    "control": ((), ()),
    "softcap": (SOFTCAP, ()),
    "nonsi": (("radial_muonh=nonsi",), ()),
    "control-lqk": ((), LQK),
    "softcap-lqk": (SOFTCAP, LQK),
    # node lad: the KMA MuonW port behind the recipe's ``muonw`` flag; its LR multiplier and decays come from
    # ``ladder --lr-mult/--matrix-wd/--aux-wd`` as extra --opt-set settings.
    "muonw": (("muonw=true",), ()),
    # node lad4: MuonC (Defazio 2506.02285) = the MuonW port with Muon-matrix decay lambda * lr_t / lr_max.
    "muonc": (("muonw=true", "muonc=true"), ()),
    # node ltd: tl-d = softcap + the AdamH head step x s(t) once more (head s^2) + the Muon matrix angle falling as s^2
    # (continuous) from round(TLD_START_FRACTION x the run's steps); ``ladder`` adds matrix_anneal_start per rung.
    "tld": (SOFTCAP + ("head_anneal_power=2.0", "matrix_anneal_power=2.0", "matrix_anneal_continuous=true"), ()),
    # node ltd's control: the same flags at power 1, which must be softcap bitwise (anneal_on is False).
    "tld-p1": (SOFTCAP + ("head_anneal_power=1.0", "matrix_anneal_power=1.0", "matrix_anneal_continuous=true"), ()),
}
# node lmca: lad4's MuonC port with tl-d's identical head s(t)^2 and late continuous s^2 matrix anneal (the same start
# fraction), as KMA's AnnealMuonCConfig (mcs-ii); ``-p1``: the same flags at power 1, which must be lad4's MuonC bitwise.
LMCA_ANNEAL = ("head_anneal_power=2.0", "matrix_anneal_power=2.0", "matrix_anneal_continuous=true")
LMCA_P1 = ("head_anneal_power=1.0", "matrix_anneal_power=1.0", "matrix_anneal_continuous=true")
VARIANTS["muonc-tld"] = (("muonw=true", "muonc=true", *LMCA_ANNEAL), ())
VARIANTS["muonc-tld-p1"] = (("muonw=true", "muonc=true", *LMCA_P1), ())
LMCA_VARIANTS = ("muonc-tld", "muonc-tld-p1")
TLD_START_FRACTION = 5500 / 6930  # tl's late-anneal start at KMA d768 (update 5500 of 6930) = 0.79365
TLD_VARIANTS = ("tld", "tld-p1")
# node lbt (t0065): the law-cap no-decay ball (fast_track/law_ball.py, KMA lcb) on tl-d's head and matrix anneals: every
# Muon matrix takes Muon's step with no decay at MuonC's LR multiplier (1) and is projected onto
# |W| <= kappa_mult x sqrt(39 e_max / (2 x 0.1)) |U_l| per slice; AdamH head and Adam groups as tl-d. ``ladder
# --ball-kappa-mult`` sets kappa_mult (default 0.70711, lcb's best; label ``lawball-k<mult>`` otherwise).
LAWBALL_KAPPA_MULT = 0.7071067811865476
VARIANTS["lawball"] = ((*LMCA_ANNEAL,), ())
LAWBALL_VARIANTS = ("lawball",)
# node lna: nonsi (learned log-radius on every MuonH sphere but the scale-invariant frozen set, no bound) with tl-d's
# identical head s(t)^2 and late continuous s^2 matrix-angle anneal from round(TLD_START_FRACTION x steps), the same
# flags as tl-d and MuonC + tl-d. The radius keeps its unannealed rate (as in tl-d). ``-p1``: power 1, nonsi bitwise.
VARIANTS["nonsi-tld"] = (("radial_muonh=nonsi", *LMCA_ANNEAL), ())
VARIANTS["nonsi-tld-p1"] = (("radial_muonh=nonsi", *LMCA_P1), ())
# Node lgs (q0170): nonsi + tl-d with one fixed scalar multiplier c on the lm_head logits (model ``logit_mult``), held
# constant and not learned. c = exp(0.7904257112575501), tdg's measured end log ratio (r2275,
# cell/bsx/nonsi-tld-m1-r1-i2-82843/dlog_eff_end = -0.79043) of same-commit MuonC + tl-d lambda 0.4's effective logit
# scale |W_head|_F x |g_final_norm|_2 to nonsi + tl-d r0 x2.83's at the speedrun (bsx, seeds 6-11). Set before any run.
LGS_LOGIT_MULT = 2.2043346366086247
VARIANTS["nonsi-tld-lgs"] = (("radial_muonh=nonsi", *LMCA_ANNEAL), (f"logit_mult={LGS_LOGIT_MULT!r}",))
NONSI_TLD_VARIANTS = ("nonsi-tld", "nonsi-tld-p1", "nonsi-tld-lgs")


# Node lgd (L165): the logit-multiplier dose on both carriers, c = LGS_LOGIT_MULT ** k, so the doses are lgs's c and its
# powers (k -1 / 0 / 1 / 2 / 3 = 0.4537 / 1 / 2.2043 / 4.8591 / 10.711). WN: nonsi + tl-d at k = 0 (``nonsi-tld``),
# 1 (``nonsi-tld-lgs``, lgs's cell exactly), 2, 3. MuonC + tl-d (head stays MuonC's AdamW): k = -1, 0 (``muonc-tld``),
# 1, 2. Each new variant is its carrier's flags unchanged plus the model's ``logit_mult``; nothing else moves.
def lgd_mult(k: int) -> float:
    return LGS_LOGIT_MULT**k


LGD_NONSI = {2: "nonsi-tld-lgk2", 3: "nonsi-tld-lgk3"}
LGD_MUONC = {-1: "muonc-tld-lgkm1", 1: "muonc-tld-lgk1", 2: "muonc-tld-lgk2"}
for _k, _name in LGD_NONSI.items():
    VARIANTS[_name] = (VARIANTS["nonsi-tld"][0], (f"logit_mult={lgd_mult(_k)!r}",))
for _k, _name in LGD_MUONC.items():
    VARIANTS[_name] = (VARIANTS["muonc-tld"][0], (f"logit_mult={lgd_mult(_k)!r}",))
NONSI_TLD_VARIANTS = (*NONSI_TLD_VARIANTS, *LGD_NONSI.values())
# Node lgd revision 430 (t0096): the law head. nonsi + tl-d with the AdamH head's sphere radius on the AdamW norm law
# (``head_law_decay`` = MuonC's head decay 0.05; adamh.scale_by_adamh_law), c = 1, the final-norm gain learned.
LGD_LAW_HEAD_DECAY = 0.05
VARIANTS["nonsi-tld-lawhead"] = ((*VARIANTS["nonsi-tld"][0], f"head_law_decay={LGD_LAW_HEAD_DECAY!r}"), ())
NONSI_TLD_VARIANTS = (*NONSI_TLD_VARIANTS, "nonsi-tld-lawhead")
LMCA_VARIANTS = (*LMCA_VARIANTS, *LGD_MUONC.values())
# Node lgt (t0098): a learned head log-temperature s, z = exp(s) * (h @ W_head), s a scalar model leaf from 0 trained by
# plain Adam at the head's (tl-d-annealed) LR with no decay (model and optimizer ``learned_logit_temp``), c = 1. The head
# direction keeps its carrier's optimizer (AdamH sphere under nonsi; AdamW under MuonC). Nothing else moves.
LGT = ("learned_logit_temp=true",)
VARIANTS["nonsi-tld-lgt"] = ((*VARIANTS["nonsi-tld"][0], *LGT), LGT)
VARIANTS["muonc-tld-lgt"] = ((*VARIANTS["muonc-tld"][0], *LGT), LGT)
LGT_VARIANTS = ("nonsi-tld-lgt", "muonc-tld-lgt")
NONSI_TLD_VARIANTS = (*NONSI_TLD_VARIANTS, "nonsi-tld-lgt")
LMCA_VARIANTS = (*LMCA_VARIANTS, "muonc-tld-lgt")
# Node hlw (the 2026-11-20 10:00 ruling), ported for node d7h from ee2c5340f: nonsi + tl-d with the head logit
# multiplier c from the closed-form head law (``hlw_law.training_c``: the derived law if it passes its five checks, else
# the fallback fitted with d768 held out; 1.4401696257710037 at d768, as r3146/r3147), one variant per ladder rung so
# each rung's c is fixed by the variant; ``ladder`` refuses another rung or step count.
from experiments.belay_loop import hlw_law as _hlw_law  # noqa: E402  (pure Python, no JAX)

HLW_VARIANTS = {f"nonsi-tld-hlw-{_s}": _s for _s in ("d512", "d768", "d1024", "d1280")}  # d1024/d1280: d7x, scr
for _name, _setting in HLW_VARIANTS.items():
    VARIANTS[_name] = (VARIANTS["nonsi-tld"][0], (f"logit_mult={_hlw_law.training_c(_setting)!r}",))
NONSI_TLD_VARIANTS = (*NONSI_TLD_VARIANTS, *HLW_VARIANTS)
# Node cmbc (q0335 / w0017): MuonC + tl-d with the same fixed head constant WN's hlw cell trains with (the w0016
# equal-freedom transfer): muonc-tld's flags unchanged plus logit_mult = hlw_law.training_c(rung). The head stays
# MuonC's AdamW; nothing else moves. Takes ELR_FH like muonc-tld (d5t's side cell).
HLWC_VARIANTS = {f"muonc-tld-hlw-{_s}": _s for _s in ("d512", "d768")}
for _name, _setting in HLWC_VARIANTS.items():
    VARIANTS[_name] = (VARIANTS["muonc-tld"][0], (f"logit_mult={_hlw_law.training_c(_setting)!r}",))
LMCA_VARIANTS = (*LMCA_VARIANTS, *HLWC_VARIANTS)
HLW_RUNG_VARIANTS = {**HLW_VARIANTS, **HLWC_VARIANTS}
# AIR joint search: softcap carries the same accepted head law and radius start.
SOFTCAP_HLW_VARIANTS = {}
for _setting in ("d512", "speedrun", "d768", "d1024", "d1280"):  # d768-d1280: node scr (softcap at every rung)
    _variant = f"softcap-tld-hlw-{_setting}"
    SOFTCAP_HLW_VARIANTS[_variant] = _setting
    VARIANTS[_variant] = (VARIANTS["tld"][0], (f"logit_mult={_hlw_law.training_c(_setting)!r}",))
NONSI_TLD_VARIANTS = (*NONSI_TLD_VARIANTS, *SOFTCAP_HLW_VARIANTS)
# Operator center recipe (the person, 2026-11-27): softcap carrier + tl-d's s^2 head, no hlw head constant; tld's flags
# exactly, listed with the WN carriers so the AIR angle path and --r0-mult apply at every rung.
VARIANTS["softcap-tld"] = (VARIANTS["tld"][0], ())
NONSI_TLD_VARIANTS = (*NONSI_TLD_VARIANTS, "softcap-tld")
for _setting in ("d512", "d768", "d1024", "d1280"):
    HLW_RUNG_VARIANTS[f"softcap-tld-hlw-{_setting}"] = _setting
# Node scr: softcap's bound size as a knob. RADIAL_CAP=<c> sets radial_muonh_cap (the log-radius bound, radius within
# r0 e^{+-c}; the recipe's softcap is c = 2) on a softcap variant and adds ``-c<c>`` to its label. Unset: nothing moves.
RADIAL_CAP_ENV = "RADIAL_CAP"


def radial_cap_from_env(variant: str, env=None) -> float | None:
    raw = (os.environ if env is None else env).get(RADIAL_CAP_ENV)
    if raw is None or raw == "":
        return None
    cap = float(raw)
    if not (math.isfinite(cap) and cap > 0):
        raise ValueError(f"{RADIAL_CAP_ENV} must be a positive log-radius bound, got {raw!r}")
    if "radial_muonh=softcap" not in VARIANTS[variant][0]:
        raise ValueError(f"{RADIAL_CAP_ENV} is softcap's bound; {variant} is not a softcap variant")
    return cap
# Node tr0 (t0407, labelled mechanism test): WN nonsi + tl-d with the log-temperature leaf s on a prescribed path built
# from the same seed's logged effective logit scales of node clg's control and bar (experiments/belay_loop/tr0.py;
# fast_track/logit_treplay.py). ``trp``: open loop, s(t) = ln E_bar(t) - ln E_ctrl(t); ``trk``: closed loop, the run's
# own E = exp(s) |W_head| |g| held on E_bar(t). The ladder arm builds the path file and adds logit_treplay_path.
TREPLAY_VARIANTS = {"nonsi-tld-trp": "open", "nonsi-tld-trk": "track"}
for _name, _mode in TREPLAY_VARIANTS.items():
    VARIANTS[_name] = ((*VARIANTS["nonsi-tld"][0], *LGT, f"logit_treplay={_mode}"), LGT)
NONSI_TLD_VARIANTS = (*NONSI_TLD_VARIANTS, *TREPLAY_VARIANTS)
# Node hyb (t0466): the parameter-group crossover at the speedrun (optimizer.hyb_group2). hyb-a = nonsi-tld's Muon
# matrices (its mask and x r0 start) with the frozen bar's group 2 (MuonC's AdamW head/embeddings/gains at aux decay
# --aux-wd, the same tl-d head schedule); hyb-b = the frozen bar's MuonC matrices (LR x --lr-mult, decay --matrix-wd,
# x --mc-init-mult start) with nonsi-tld's group 2 (the AdamH head and MuonH's Adam groups).
VARIANTS["hyb-a"] = (("radial_muonh=nonsi", *LMCA_ANNEAL, "hyb_group2=swap"), ())
VARIANTS["hyb-b"] = (("muonw=true", "muonc=true", *LMCA_ANNEAL, "hyb_group2=swap"), ())
# Node hys: hyb's group 2 split into the head (2h) and the fallbacks (2f), on either carrier. hyb-an = WN's matrices and
# AdamH head + the bar's AdamW fallbacks (embeddings, routers, gates, gains at --aux-wd); hyb-ah = WN's matrices and
# fallbacks + the bar's AdamW head (at --aux-wd); hyb-bn = the bar's matrices and AdamW head + WN's fallbacks; hyb-bh =
# the bar's matrices and fallbacks + WN's AdamH head.
VARIANTS["hyb-an"] = (("radial_muonh=nonsi", *LMCA_ANNEAL, "hyb_group2=swap_fallback"), ())
VARIANTS["hyb-ah"] = (("radial_muonh=nonsi", *LMCA_ANNEAL, "hyb_group2=swap_head"), ())
VARIANTS["hyb-bn"] = (("muonw=true", "muonc=true", *LMCA_ANNEAL, "hyb_group2=swap_fallback"), ())
VARIANTS["hyb-bh"] = (("muonw=true", "muonc=true", *LMCA_ANNEAL, "hyb_group2=swap_head"), ())
HYB_WN_VARIANTS = ("hyb-a", "hyb-an", "hyb-ah")  # WN (radial MuonH) carrier
HYB_VARIANTS = ("hyb-a", "hyb-b", "hyb-an", "hyb-ah", "hyb-bn", "hyb-bh")
HYB_CELL_IDS = {"hyb-a": 1.0, "hyb-b": 2.0, "hyb-an": 3.0, "hyb-ah": 4.0, "hyb-bn": 5.0, "hyb-bh": 6.0}
# Node elt (wn-max, plan j13199): hyb-an (WN's matrices and AdamH head + the bar's AdamW fallbacks at --aux-wd) with
# hlw's fixed d512 head constant (model logit_mult = hlw_law.training_c("d512"), as nonsi-tld-hlw-d512); takes ELR_TABLE.
VARIANTS["hyb-an-hlw-d512"] = (VARIANTS["hyb-an"][0], (f"logit_mult={_hlw_law.training_c('d512')!r}",))
HYB_WN_VARIANTS = (*HYB_WN_VARIANTS, "hyb-an-hlw-d512")
HYB_VARIANTS = (*HYB_VARIANTS, "hyb-an-hlw-d512")
HYB_CELL_IDS["hyb-an-hlw-d512"] = 7.0
HLW_RUNG_VARIANTS["hyb-an-hlw-d512"] = "d512"
# Node uhs2 (L143/L144): the unnormalized hyperball (UH, ``unnorm_hyperball.py``) on the MuonW/MuonC path: MuonH's
# relative step -eta_t |W| O/|O| with no rescale to the sphere, plus MuonC-form (``uhc``) or MuonW-form (``uhw``) decay
# -eta_t lambda_t W; the head and Adam groups are MuonC's AdamW (aux decay, head x1); ``-tld``: tl-d's head s(t)^2 and
# late s^2 matrix anneal, the same flags as MuonC + tl-d. Per-slice step statistics are logged (logging only).
# ``muonh-tld``: the recipe's MuonH (AdamH head) with tl-d's anneals and no radius (the MuonH + schedule bar).
UH_STATS = ("muon_step_stats=true",)
VARIANTS["uhc"] = (("muonw=true", "muonc=true", "muonw_uh=true", *UH_STATS), ())
VARIANTS["uhw"] = (("muonw=true", "muonw_uh=true", *UH_STATS), ())
VARIANTS["uhc-tld"] = (("muonw=true", "muonc=true", "muonw_uh=true", *UH_STATS, *LMCA_ANNEAL), ())
VARIANTS["uhw-tld"] = (("muonw=true", "muonw_uh=true", *UH_STATS, *LMCA_ANNEAL), ())
VARIANTS["muonh-tld"] = ((*LMCA_ANNEAL,), ())
UH_VARIANTS = ("uhc", "uhw", "uhc-tld", "uhw-tld")
UH_TLD_VARIANTS = ("uhc-tld", "uhw-tld")
# Node psn: nonsi + tl-d with every learned slice's r0 set to tuned MuonC + schedule's end norm (lambda 0.2, LR x1,
# seed 0, bmt r1732), learned (``learned``) or pinned (``frozen``). The table lives next to the optimizer.
PSN_TABLE = "psn_r0_table.json"
PSN_CELLS = ("learned", "frozen")
# node lna's same-commit MuonC + tl-d controls (training code identical at 23e20efe3, ffd6d5701 and lna's commit):
# lbt's index at d512/d768 (r1624, r1626), lbx's at d1024/d1280 (r1651, r1653).
LNA_CONTROL_LABEL = "muonc-tld-m1-w0.1-a0.05"
LNA_CONTROL_INDEX = {
    "d512": "s3://marin-us-east-04a/kaiyuew/research-loop/index-lbt",
    "d768": "s3://marin-us-east-04a/kaiyuew/research-loop/index-lbt",
    "d1024": "s3://marin-us-east-04a/kaiyuew/research-loop/index-lbx",
    "d1280": "s3://marin-us-east-04a/kaiyuew/research-loop/index-lbx",
}


def tld_start(steps: int) -> int:
    """tl-d's matrix-anneal start for a run of ``steps`` updates: the same fraction of the run as at KMA d768."""
    return int(round(TLD_START_FRACTION * steps))

VARIANT_OPT_SETS = {name: opt for name, (opt, _) in VARIANTS.items()}
TIMING_FROM_STEP = 100  # plan revision 167: step time over steps 100 to the end
# bs2's built-in smoke gate. RUNBOOK.md records no step-0 loss, so the reference is the one the recipe's
# initialization implies: near-uniform logits give ln(vocab) (9.704 at 16384; bs's smoke r0645 logged 9.7453 at step 0).
# A step-0 loss further than STEP0_FLOOR from it, or a non-finite loss in steps 0-3, stops the arm as a harness defect.
STEP0_FLOOR = 0.15
# Node lgs: the two factors of the effective logit scale E = logit_mult x |W_head|_F x |g|_2 (tdg_read's HEAD, GAIN).
LGS_NORM_KEYS = {"output_proj": "lgs/head_norm", "final_norm.weight": "lgs/final_norm_gain"}
LGT_LOG_TEMP_KEY = "lgs/log_temp"  # node lgt: s per logged step; in lgs_series so the index entries keep it
GATE_EXIT = 97
# Hardware the speedrun may run on: one 8xH100 node (the speedrun's shape) or one 4xGB200 tray (plan revision 167,
# extra seeds; expert axis 4 instead of 8, which the 2026-11-17 ruling counts as hardware noise).
HARDWARE = {"H100": 8, "GB200": 4}
CHILD_EXIT_GRACE_S = 180
STARTED = time.time()
# Node l16: a d1280 run may span several 4xGB200 trays as one gang-scheduled Iris job, one JAX process per tray
# (iris.runtime.jax_init builds the world from IRIS_NUM_TASKS; the loop's host script sets LOOP_TASK_INDEX and
# LOOP_NUM_TASKS). Experts stay sharded over each tray's 4 GPUs and the trays are data-parallel replicas, as
# Belay's own d1280 shards experts within each 8xH100 node. Only task 0 writes the arm's records and the store.
SLOW_EXIT = 96
STEP_GATE_FROM, STEP_GATE_AT = 10, 60  # a run with --max-step-s stops if the median of steps 10-60 is slower


def task_index() -> int:
    return int(os.environ.get("LOOP_TASK_INDEX") or 0)


def num_tasks() -> int:
    return int(os.environ.get("LOOP_NUM_TASKS") or 1)


def primary() -> bool:
    return task_index() == 0


def log(message: str) -> None:
    print(f"[speedrun_arm {time.strftime('%H:%M:%S')}] {message}", flush=True)


def run_dir() -> Path:
    path = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def store() -> str:
    value = os.environ.get("LOOP_GCS_DIR")
    if not value:
        raise RuntimeError("LOOP_GCS_DIR is not set; outputs and checkpoints need a durable store")
    return value.rstrip("/")


def progress(fraction: float, **metrics) -> None:
    with open(run_dir() / "progress.jsonl", "a") as f:
        f.write(json.dumps({"fraction": round(min(max(fraction, 0.0), 1.0), 4), "metrics": metrics}) + "\n")


def read_json(url: str):
    from rigging.filesystem.storage_path import StoragePath

    path = StoragePath(url)
    return json.loads(path.read_bytes()) if path.exists() else None


def write_json(url: str, value) -> None:
    from rigging.filesystem.storage_path import StoragePath

    StoragePath(url).write_bytes(json.dumps(value, indent=1, sort_keys=True).encode())


# ---------------------------------------------------------------- building the recipe's run


# node lad4: Belay's d1280 rung is four 8xH100 nodes (batch 1024, experts sharded over each node's 8 GPUs, data
# parallel across nodes). An arm is one host, so d1280 runs on one node with the same global batch split into 4
# microbatches (gradient accumulation): 32 sequences per GPU per microbatch, as on four nodes, the same model, steps,
# LR schedule and data order. The MoE load-balancing (QB) bias update is the mean over the 4 microbatches instead of
# the 4 replicas' combined batch.
SINGLE_NODE_D1280 = ("--nodes", "1", "--grad-accum", "4")


def hlw_setting(variant: str) -> str | None:
    """The hlw_law setting whose head constant ``variant``'s model carries, or None for a variant without one."""
    return HLW_RUNG_VARIANTS.get(variant) or SOFTCAP_HLW_VARIANTS.get(variant)


def hlw_model_sets(variant: str, num_steps: int) -> tuple[str, ...]:
    """``variant``'s model settings at ``num_steps`` updates. An hlw variant's ``logit_mult`` is its setting's
    closed-form head constant at that horizon (hlw_law.training_c_at): unchanged at the setting's own step count, the
    law's value for an equal-wall-clock arm that runs fewer steps (operator-optimizer, 2026-12-06)."""
    model_sets = VARIANTS[variant][1]
    setting = hlw_setting(variant)
    if setting is None or int(num_steps) == _hlw_law.SETTINGS[setting][3]:
        return model_sets
    c = _hlw_law.training_c_at(setting, int(num_steps))
    if sum(m.startswith("logit_mult=") for m in model_sets) != 1:
        raise ValueError(f"{variant} should carry exactly one logit_mult, got {model_sets}")
    return tuple(f"logit_mult={c!r}" if m.startswith("logit_mult=") else m for m in model_sets)


def recipe_args(
    variant: str,
    seed: int,
    num_steps: int,
    run_id: str,
    rung: str = "d512",
    extra_opt: tuple[str, ...] = (),
    grad_accum: int | None = None,
) -> list[str]:
    """``grad_accum`` (node l16) overrides d1280's 4 microbatches, for a run that spans several trays; at the other
    rungs (q0160, TPU hosts) it splits the batch into that many microbatches. The global batch is unchanged. None
    keeps every rung exactly as before."""
    from experiments.grug.fast_track import belay_s7

    args = [*belay_s7.recipe_args(belay_s7.Ladder.S7N, rung), "--num-steps", str(num_steps)]
    if rung == "d1280":
        args += SINGLE_NODE_D1280 if grad_accum is None else ("--nodes", "1", "--grad-accum", str(grad_accum))
    elif grad_accum not in (None, 1):
        # q0160: a TPU host (or a same-layout reference smoke) splits the same global batch into microbatches.
        args += ["--grad-accum", str(grad_accum)]
    args += ["--run-id", run_id, "--seed", str(seed)]
    opt_sets, model_sets = VARIANTS[variant][0], hlw_model_sets(variant, num_steps)
    model_sets = (*model_sets, *act_grad_clip_env()[0])  # read from the env the run-one child inherits
    for setting in (*opt_sets, *extra_opt):
        args += ["--opt-set", setting]
    for setting in model_sets:
        args += ["--model-set", setting]
    return args


def build_step(args: list[str]):
    """The ``ArtifactStep`` the Belay launcher builds for ``args`` (captured; nothing is run or printed)."""
    import marin.experiment.cli as cli

    from experiments.grug.fast_track import launch

    captured = {}
    original = launch.build_h100_ladder_run

    def capture(**kwargs):
        step = original(**kwargs)
        captured["step"], captured["kwargs"] = step, kwargs
        return step

    launch.build_h100_ladder_run = capture
    printer = cli._print_plan
    cli._print_plan = lambda handles: None
    try:
        launch.main.main(args=args, standalone_mode=False)
    finally:
        launch.build_h100_ladder_run = original
        cli._print_plan = printer
    if "step" not in captured:
        raise RuntimeError(f"the launcher built no run for {args}")
    return captured["step"], captured["kwargs"]


def build_config(
    variant: str,
    seed: int,
    num_steps: int,
    run_id: str,
    out: str,
    rung: str = "d512",
    extra_opt: tuple[str, ...] = (),
    grad_accum: int | None = None,
):
    from marin.execution.lazy import StepContext

    step, kwargs = build_step(recipe_args(variant, seed, num_steps, run_id, rung, extra_opt, grad_accum))
    ctx = StepContext.for_run(output_path=out, prefix=DATA_PREFIX, runtime_args=step.runtime_args, deps=step.deps)
    return step.build_config(ctx), kwargs


def check_recipe_assumptions(config) -> dict:
    """The frozen set of ``radial_muonh`` (``RADIAL_FROZEN``) assumes the recipe's MLA q/k norms and latent MoE."""
    model = config.model
    facts = {
        "mla": model.mla,
        "mla_q_norm": model.mla_q_norm,
        "mla_k_norm": model.mla_k_norm,
        "learnable_qk_mult": model.learnable_qk_mult,
        "qk_norm": model.qk_norm,
        "latent_dim": model.latent_dim,
        "local_mixer": str(model.local_mixer),
        "hidden_dim": model.hidden_dim,
        "num_layers": model.num_layers,
    }
    if not (model.mla and model.mla_q_norm and model.mla_k_norm and not model.qk_norm and model.latent_dim):
        raise RuntimeError(f"recipe no longer matches radial_muonh's frozen set assumptions: {facts}")
    return facts


def wandb_run_id(run_id: str, sub: str, attempt: str) -> str:
    """W&B run id of one attempt, 'bs-<run_id>-<sub>-<attempt>' within W&B's 64 characters.

    The tag is cut, never the attempt: a non-gang attempt must open its own W&B run. With the old plain [:64] the long
    tags lost the attempt stamp, so a restarted attempt reattached to the previous attempt's run and levanter refused
    every step below that run's last step ("Cowardly refusing to log metrics"; r14007 after the 2026-12-06 outage).
    """
    head = re.sub(r"[^A-Za-z0-9_-]+", "-", f"bs-{run_id}-{sub}")
    tail = re.sub(r"[^A-Za-z0-9_-]+", "-", f"-{attempt}")
    return head[:64 - len(tail)] + tail


SPEEDRUN_SAVE_EVERY = 500  # steps between temporary checkpoints of a short run (operator 2026-12-06 19:45)
SPEEDRUN_MAX_STEPS = 4000  # a run this short (the s408 speedrun, 3030 steps) never reaches the 20-minute save interval


def temporary_save_every(num_steps: int, env=os.environ) -> int | None:
    """Steps between temporary checkpoints: ``SPEEDRUN_SAVE_EVERY`` for a speedrun-length run, else none (the
    checkpointer's 20-minute interval). ``LOOP_SAVE_EVERY_STEPS`` overrides (0: off). Without it a speedrun preempted at
    step 2270 found no checkpoint and retrained from step 0 on a different H100 trajectory (r14007)."""
    raw = env.get("LOOP_SAVE_EVERY_STEPS")
    if raw is not None:
        return int(raw) or None
    return SPEEDRUN_SAVE_EVERY if num_steps <= SPEEDRUN_MAX_STEPS else None


def gang_attempt(prior_loss: dict) -> str:
    """A gang's W&B attempt stamp, the same on every tray: every tray reads the store's step records before any tray of
    this attempt writes them (task 0 writes first at step 250, after the trays' first collective step). A first attempt
    is 'gang'; a later one 'gang-s<last recorded step>', so it opens a new W&B run instead of resuming the earlier one,
    which refuses every step below its last."""
    return f"gang-s{max(prior_loss)}" if prior_loss else "gang"


def localize(config, *, sub: str, wandb_name: str, wandb_id: str, checkpoint_dir: str = "checkpoints"):
    """Point online tracking and resumable checkpoints at this arm's durable store."""
    trainer_cfg = config.trainer
    trainer = trainer_cfg.trainer
    tracker = dataclasses.replace(
        trainer.tracker,
        entity=os.environ.get("WANDB_ENTITY") or "marin-community",
        project=os.environ.get("WANDB_PROJECT") or "belay-wn",
        name=wandb_name,
        id=wandb_id,
        group=os.environ.get("WANDB_RUN_GROUP") or f"belay-wn-{os.environ.get('LOOP_NODE') or 'bs2'}",
        tags=["belay-speedrun", "belay-wn", os.environ.get("LOOP_NODE") or "bs2", *trainer.tracker.tags],
        mode="online",
        replicate_path=f"{store()}/{sub}/wandb",
    )
    checkpointer = dataclasses.replace(
        trainer.checkpointer,
        base_path=f"{store()}/{sub}/{checkpoint_dir}",
        temporary_base_path=f"{store()}/{sub}/{checkpoint_dir}-tmp",
    )
    trainer = dataclasses.replace(
        trainer,
        id=wandb_id,
        tracker=tracker,
        checkpointer=checkpointer,
        load_checkpoint_path=[checkpointer.base_path, checkpointer.temporary_base_path],
    )
    return dataclasses.replace(config, trainer=dataclasses.replace(trainer_cfg, trainer=trainer))


# ---------------------------------------------------------------- one training process


class Recorder:
    """Every value the run logs to W&B that this arm reports, captured at the tracker's ``log`` call."""

    KEEP = re.compile(r"^(train/loss|throughput/duration|throughput/total_tokens|eval/|params/norm/|hidden/|lawball/|muonstep/"
                      r"|cbar/|angle/hidden_median$|geometry/|train/aux/logit_log_temp$)")

    def __init__(self):
        self.url = None
        self.loss = {}
        self.duration = {}
        self.eval = {}
        self.norms_first = None
        self.norms_last = None
        self.norm_steps = []
        self.early_loss = {}
        self.step0_reference = None
        self.norms_first_url = None
        self.max_step_s = None  # node l16: stop a run whose steps 10-60 are slower than this (median)
        self.series = {}  # node lbt: hidden/ and lawball/ rows (law_ball.HiddenNormLog), key -> {step: value}
        # A resumed process sees only its own steps. Earlier attempts' train loss and step durations are kept in the store
        # (records_url) and merged, so a run preempted after its last checkpoint keeps its step time and its training record
        # (psn r2028 restored at step 3030, logged its final eval and no step, and failed 'no 5+ step durations'; infra j7267).
        self.prior_loss = {}
        self.prior_duration = {}
        self.records_url = None
        self.eval_step = None
        self.step0_floor = STEP0_FLOOR  # node lgs: x logit_mult^2 (the init logits' excess loss scales with c^2)
        self.run_id = None  # the W&B run id this arm logs to: only that run's URL is taken (a disabled run's is not)
        self.first_step = None  # this process's first train step (0: trained from scratch; k: restored at step k)

    def start_at(self, step: int) -> None:
        """This attempt's first train step. Earlier attempts' records at or after it are dropped: they belong to a
        trajectory this attempt does not continue. From step 0 (no checkpoint restored) every earlier record goes, so a
        run is never glued from two GPU trajectories (r14007: attempt 1's steps 0-2250 + a from-scratch rerun's 2251-3030;
        operator 2026-12-06 19:45). Restored at step k, records below k are this run's own and stay."""
        if self.first_step is not None:
            return
        self.first_step = step
        dropped = [s for s in self.prior_loss if s >= step]
        if dropped or any(s >= step for s in self.prior_duration):
            self.prior_loss = {s: v for s, v in self.prior_loss.items() if s < step}
            self.prior_duration = {s: v for s, v in self.prior_duration.items() if s < step}
            log(f"this attempt starts at step {step}: dropped {len(dropped)} earlier-attempt loss records at or after it"
                f"{' (trained from scratch: none kept)' if step == 0 else ''}")

    def all_loss(self):
        return {**self.prior_loss, **self.loss}

    def all_duration(self):
        return {**self.prior_duration, **self.duration}

    def save_records(self):
        if not self.records_url:
            return
        try:
            write_json(self.records_url, {"loss": {str(k): v for k, v in self.all_loss().items() if k is not None},
                                          "duration": {str(k): v for k, v in self.all_duration().items() if k is not None}})  # fmt: skip
        except Exception as exc:  # noqa: BLE001
            log(f"could not save the step records: {exc!r}")

    def speed_gate(self, step: int) -> None:
        if self.max_step_s is None or step != STEP_GATE_AT:
            return
        window = [d for s, d in self.duration.items() if s is not None and STEP_GATE_FROM <= s <= STEP_GATE_AT]
        if not window:
            return
        median = statistics.median(window)
        if median <= self.max_step_s:
            log(f"speed gate passed: median {median:.3f} s/step over steps {STEP_GATE_FROM}-{STEP_GATE_AT}")
            return
        message = (
            f"SPEED GATE FAILED: median {median:.3f} s/step over steps {STEP_GATE_FROM}-{STEP_GATE_AT} is above "
            f"{self.max_step_s} s/step; this copy stops (node l16: a slower layout is not used)"
        )
        log(message)
        (run_dir() / "speed_gate_failed.txt").write_text(message + "\n")
        progress(0.0, speed_gate="failed", step=step, step_time_s=median)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(SLOW_EXIT)

    def gate(self, step: int, loss: float) -> None:
        bad = not math.isfinite(loss)
        if step == 0 and self.step0_reference is not None and abs(loss - self.step0_reference) > self.step0_floor:
            bad = True
        if bad:
            message = (
                f"SMOKE GATE FAILED: step {step} train loss {loss!r} vs reference {self.step0_reference} "
                f"(floor {self.step0_floor}); stopping this arm as a harness defect"
            )
            log(message)
            (run_dir() / "smoke_gate_failed.txt").write_text(message + "\n")
            progress(0.0, smoke_gate="failed", step=step, train_loss=loss)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(GATE_EXIT)
        if step == 3:
            log(f"smoke gate passed: steps 0-3 train loss {self.early_loss} (reference {self.step0_reference})")

    def record(self, tracker, metrics, step):
        if self.url is None:
            try:
                url = tracker.run.url
                if url and (self.run_id is None or str(url).rstrip("/").endswith(f"/runs/{self.run_id}")):
                    self.url = url
            except Exception:  # noqa: BLE001
                pass
        norms = {}
        for key, value in metrics.items():
            if not isinstance(key, str) or not self.KEEP.match(key):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if key == "train/loss":
                if step is not None:
                    self.start_at(int(step))
                self.loss[step] = number
                if step is not None and step <= 3:
                    self.early_loss[int(step)] = number
                    self.gate(int(step), number)
            elif key == "throughput/duration":
                self.duration[step] = number
                if step is not None:
                    self.speed_gate(int(step))
            elif key.startswith("params/norm/"):
                norms[key] = number
                # Node lgs: the head's Frobenius norm and the final RMSNorm gain's L2 norm (tdg's logit-scale factors).
                family = ".".join(t for t in re.sub(r"[./](\d+)(?=[./]|$)", "", key.removeprefix("params/norm/").replace("/", ".")).split(".")
                                  if t and t != "stacked")  # fmt: skip
                if step is not None and family in LGS_NORM_KEYS:
                    self.series.setdefault(LGS_NORM_KEYS[family], {})[int(step)] = number
            elif key == "train/aux/logit_log_temp":
                # Node lgt: the learned log-temperature s (signed; params/norm/ would give |s| only).
                if step is not None:
                    self.series.setdefault(LGT_LOG_TEMP_KEY, {})[int(step)] = number
            elif key.startswith(("hidden/", "lawball/", "muonstep/", "cbar/", "geometry/", "angle/")):
                if step is not None:
                    self.series.setdefault(key, {})[int(step)] = number
            else:
                self.eval[key] = number
                if step is not None and key.startswith("eval/"):
                    self.eval_step = max(int(step), self.eval_step if self.eval_step is not None else -1)
        if norms:
            if self.norms_first is None:
                self.norms_first = (step, norms)
                if self.norms_first_url and step is not None:
                    try:  # kept in the store so a resumed run's radii stay relative to step 0
                        write_json(self.norms_first_url, {"step": step, "norms": norms})
                    except Exception as exc:  # noqa: BLE001
                        log(f"could not save the first weight norms: {exc!r}")
            self.norms_last = (step, norms)
            self.norm_steps.append(step)


def install_recorder(recorder: Recorder, num_steps: int, fraction_base: float, fraction_span: float, label: str):
    from levanter.tracker import wandb as levanter_wandb

    original = levanter_wandb.WandbTracker.log

    def log_and_record(self, metrics, *, step, commit=None):
        try:
            recorder.record(self, metrics, step)
            if step is not None and (("train/loss" in metrics and step % 250 == 0) or any(str(k).startswith("eval/") for k in metrics)):
                recorder.save_records()
            if "train/loss" in metrics and step is not None and step % 250 == 0:
                progress(
                    fraction_base + fraction_span * step / max(num_steps, 1),
                    run=label,
                    step=int(step),
                    train_loss=recorder.loss.get(step),
                )
        except Exception as exc:  # noqa: BLE001
            log(f"recorder error (ignored): {exc!r}")
        return original(self, metrics, step=step, commit=commit)

    levanter_wandb.WandbTracker.log = log_and_record


TPU_GANG_SHUTDOWN_S = 150


def leave_tpu_gang(sub: str) -> None:
    """A whole TPU slice's processes leave JAX together, after task 0 has written the arm's records. One process that exits
    while the others still run makes the coordination service fail every other one: in wsl-check r13744 JAX process 0
    (it hosts the service and the W&B run) was still finishing W&B when the other hosts exited, aborted with SIGABRT, and
    failed the whole job though task 0 had written its result. So every process waits at a barrier until task 0 is done,
    then all shut JAX's distributed runtime down together (bounded, then exit regardless: r0645's hang was on GPUs)."""
    import threading

    from jax.experimental import multihost_utils

    multihost_utils.sync_global_devices(f"speedrun-arm-done-{sub}")
    log(f"{sub}: task {task_index()}: every process is done; leaving JAX together")
    sys.stdout.flush()

    def shutdown():
        import jax

        try:
            jax.distributed.shutdown()
        except Exception as exc:  # noqa: BLE001  the run and its records are complete
            log(f"{sub}: jax.distributed.shutdown failed (ignored, the records are written): {exc!r}")

    worker = threading.Thread(target=shutdown, daemon=True)
    worker.start()
    worker.join(TPU_GANG_SHUTDOWN_S)
    if worker.is_alive():
        log(f"{sub}: jax.distributed.shutdown still running after {TPU_GANG_SHUTDOWN_S}s; exiting anyway")


def train_loss_blocks(loss: dict, width: int) -> dict:
    """Node elrw: the logged train loss as means over blocks of ``width`` steps, keyed by the block's first step
    (the mid-run gap and the ELR-law fit's curves; small enough for the index entry)."""
    blocks: dict = {}
    for step, value in loss.items():
        if step is None:
            continue
        blocks.setdefault(int(step) // width * width, []).append(value)
    return {str(k): statistics.fmean(v) for k, v in sorted(blocks.items())}


def family_radii(recorder: Recorder) -> dict:
    """Per parameter family (layer indices folded): final weight norm over the first logged one (a log-radius
    exp(s) for a radial MuonH family, 1 for a plain MuonH family)."""
    if recorder.norms_first is None or recorder.norms_last is None:
        return {}
    first, last = recorder.norms_first[1], recorder.norms_last[1]
    fam_first, fam_last = {}, {}
    for key, value in last.items():
        if key not in first:
            continue
        family = re.sub(r"[./](\d+)(?=[./]|$)", "", key.removeprefix("params/norm/"))
        fam_first[family] = fam_first.get(family, 0.0) + first[key] ** 2
        fam_last[family] = fam_last.get(family, 0.0) + value**2
    return {
        family: math.sqrt(fam_last[family]) / math.sqrt(fam_first[family])
        for family in sorted(fam_first)
        if fam_first[family] > 0
    }


HIDDEN_NORM_EVERY = 100
ANGLE_EVERY = 10  # q0277: per-slice angle and |W| every 10 steps (angle_log.py)
HIDDEN_MARKS = (0.1, 0.3, 0.5, TLD_START_FRACTION, 1.0)


def hidden_series_summary(recorder: Recorder, num_steps: int) -> dict:
    """Node lbt: the hidden/ and lawball/ rows at the reads nearest 10/30/50/79.37/100% of the run (scalar totals),
    each per-family row at its last read, and the peak of the hidden-norm total."""
    if not recorder.series:
        return {}
    out: dict = {"marks": {}, "final": {}, "reads": max(len(v) for v in recorder.series.values())}
    totals = [k for k in recorder.series if k.count("/") == 1]
    for key, rows in recorder.series.items():
        last = max(rows)
        out["final"][key] = rows[last]
    for frac in HIDDEN_MARKS:
        target = frac * num_steps
        row = {}
        for key in totals:
            rows = recorder.series[key]
            step = min(rows, key=lambda s: abs(s - target))
            row[key] = rows[step]
            row["read_step"] = step
        out["marks"][f"{frac:.4f}"] = row
    total = recorder.series.get("hidden/norm_total") or {}
    if total:
        out["hidden_norm_total_peak"] = max(total.values())
    # Node mci: every read of the hidden-norm total and of each family's norm (every LOOP_HIDDEN_NORM_EVERY steps),
    # so a read can time the norm path (e.g. the step at which it reaches 90% of its end value).
    out["paths"] = {key: [[int(step), float(rows[step])] for step in sorted(rows)]
                    for key, rows in recorder.series.items() if key == "hidden/norm_total"
                    or key.startswith(("hidden/norm/", "hidden/alloc_"))}  # fmt: skip
    return out


FAMILY_NORM_MARK_STEPS = (0, 500)


def family_norm_marks(recorder: Recorder) -> dict:
    """Node bnr: each Muon-group family's absolute Frobenius norm (``hidden/norm/<family>``, layers summed in
    quadrature) at the reads nearest steps 0 and 500 and at the last read, so a read can see whether the final size
    follows the initial radius or forgets it. Empty when the hidden-norm hook did not log."""
    out: dict = {}
    for key, rows in recorder.series.items():
        if not key.startswith("hidden/norm/") or not rows:
            continue
        fam = key.removeprefix("hidden/norm/")
        marks = {}
        for target in FAMILY_NORM_MARK_STEPS:
            step = min(rows, key=lambda s: abs(s - target))
            marks[f"step{target}"] = {"step": step, "norm": rows[step]}
        last = max(rows)
        marks["end"] = {"step": last, "norm": rows[last]}
        out[fam] = marks
    return out


def hidden_state(summary: dict) -> dict:
    """The run's internal state variables from ``hidden_series`` (hidden-norm totals, cap occupancy)."""
    series = summary.get("hidden_series") or {}
    final, marks = series.get("final") or {}, series.get("marks") or {}
    state = {}
    if "hidden/norm_total" in final:
        state["hidden_norm_total_final"] = final["hidden/norm_total"]
        state["hidden_norm_total_peak"] = series.get("hidden_norm_total_peak")
    for key in ("lawball/occupancy_mean", "lawball/w_over_cap_mean", "lawball/w_over_cap_min", "lawball/frac_slices_on_cap",
                "lawball/cap_total"):  # fmt: skip
        if key in final:
            state[key.replace("/", "_") + "_final"] = final[key]
        for frac, row in marks.items():
            if key in row:
                state[f"{key.replace('/', '_')}_at_{frac}"] = row[key]
    for frac, row in marks.items():
        if "hidden/norm_total" in row:
            state[f"hidden_norm_total_at_{frac}"] = row["hidden/norm_total"]
    for key, value in final.items():
        if key.startswith(("lawball/occupancy/", "lawball/w_over_cap/", "hidden/norm/", "hidden/alloc_")):
            state[key] = value
    for metric in ("weight_row_norm", "update_tangent_norm", "radial_update"):
        measured = {
            key.removeprefix(f"geometry/{metric}/"): value
            for key, value in final.items()
            if key.startswith(f"geometry/{metric}/")
        }
        state[metric] = statistics.median(measured.values()) if measured else None
        state.update({f"{metric}/{family}": value for family, value in measured.items()})
    state["weight_matrix_norm"] = final.get("hidden/norm_total")
    state["effective_angular_step"] = final.get("angle/hidden_median")
    state["gradient_alignment"] = None
    state["gradient_alignment_status"] = "not measured: parameter hook has no raw gradients"
    for fam, marks in (summary.get("family_norm_marks") or {}).items():
        for mark, row in marks.items():
            state[f"weight_matrix_norm/{fam}/{mark}"] = row["norm"]
    return state


# Planner q0160: one TPU host (4 chips of v4, v5p, v6e or v5e-4; 8 of v5e-8) runs the speedrun as one JAX process
# with the experts sharded over its chips (the GB200 tray's layout on 4 chips, the H100 node's on 8). Its kind is
# ``TPU-<generation>``, from the loop's pool name (LOOP_POOL) or the VM's TPU_ACCELERATOR_TYPE, and its chip count from
# TPU_VISIBLE_CHIPS or the host's accelerator device files, so no JAX backend is touched before the trainer's.
TPU_GENERATIONS = (("v5litepod", "v5e"), ("v5e", "v5e"), ("v5p", "v5p"), ("v6e", "v6e"), ("v4", "v4"))
TPU_VARIANTS = {("v4", 4): "v4-8", ("v5p", 4): "v5p-8", ("v6e", 4): "v6e-4", ("v5e", 4): "v5litepod-4",
                ("v5e", 8): "v5litepod-8"}  # fmt: skip
# A whole multi-host slice's name prefix and its count per chip (v4 and v5p name TensorCores, two per chip).
TPU_SLICE_NAMES = {"v4": ("v4", 2), "v5p": ("v5p", 2), "v5e": ("v5litepod", 1), "v6e": ("v6e", 1)}
# The eval batch per TPU chip: off-GPU, attention with the Inkling bias is the dense reference (B x H x 4096^2 f32
# logits), so the GPU's 64 sequences per device would not fit; the eval covers the whole eval set at any batch size.
TPU_EVAL_PER_DEVICE = int(os.environ.get("LOOP_TPU_EVAL_PER_DEVICE", "4"))


def tpu_generation() -> str | None:
    """This host's TPU generation, or None on a host without TPUs."""
    for source in (os.environ.get("LOOP_POOL", ""), os.environ.get("TPU_ACCELERATOR_TYPE", "")):
        for prefix, gen in TPU_GENERATIONS:
            if source.startswith(prefix):
                return gen
    if Path("/dev/accel0").exists():
        return "unknown"
    return None


def tpu_chip_count() -> int:
    visible = os.environ.get("TPU_VISIBLE_CHIPS")
    if visible:
        return len([c for c in visible.split(",") if c.strip()])
    accel = list(Path("/dev").glob("accel[0-9]*"))
    if accel:
        return len(accel)
    vfio = list(Path("/dev/vfio").glob("[0-9]*")) if Path("/dev/vfio").exists() else []
    if vfio:
        return len(vfio)
    return int(os.environ.get("LOOP_CHIPS") or 4)


def is_tpu(kind: str) -> bool:
    return kind.startswith("TPU-")


def hardware_suffix() -> str:
    """The smoke-index tag suffix of this host's hardware: none on GPUs (the tags l16's smokes wrote), -tpu-<gen>."""
    gen = tpu_generation()
    return "" if gen is None else f"-tpu-{gen}"


def cgroup_memory() -> dict:
    """This container's host-memory use (cgroup v2, else v1) in GiB, for the TPU host-OOM watch (r0376's -9)."""
    out = {}
    for name, path in (("current", "/sys/fs/cgroup/memory.current"), ("peak", "/sys/fs/cgroup/memory.peak"),
                       ("max", "/sys/fs/cgroup/memory.max"),
                       ("current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
                       ("peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes")):  # fmt: skip
        if name in out:
            continue
        try:
            text = Path(path).read_text().strip()
            out[name] = round(int(text) / 2**30, 2) if text.isdigit() else text
        except OSError:
            pass
    return out


def detect_hardware() -> tuple[str, list[str]]:
    """The accelerator kind of this host, by nvidia-smi (no JAX backend use before the trainer's
    jax.distributed.initialize, smoke r0579), or a TPU host's ``TPU-<generation>`` (q0160)."""
    gen = tpu_generation()
    if gen is not None:
        kind, count = f"TPU-{gen}", tpu_chip_count()
        HARDWARE[kind] = count
        return kind, [f"TPU {gen}"] * count
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    names = [line.strip() for line in smi.stdout.splitlines() if line.strip()]
    for kind, count in HARDWARE.items():
        if len(names) == count and all(kind in name for name in names):
            return kind, names
    raise RuntimeError(f"the speedrun needs one 8xH100 node or one 4xGB200 tray, got {names}")


def fit_hardware(config, kind: str, tasks: int = 1):
    """On a 4xGB200 tray, shard the experts over its 4 GPUs (the recipe's default is every device of an 8xH100
    node) and record GB200 resources. The global batch, model, schedule and data are unchanged.

    Node l16: ``tasks`` > 1 trays of one gang job are data-parallel replicas (replica axis = trays), experts still
    sharded within each tray, and the eval batch is rounded up to a multiple of all devices (the eval covers the
    whole eval set at any batch size; only padding changes). ``tasks`` = 1 is the single-tray layout exactly.

    Operator (2026-11-27): ``tasks`` > 1 8xH100 nodes take the same gang layout (experts over each node's 8 GPUs, nodes
    as data-parallel replicas), as Belay's own d1280 runs on 4 x 8 H100; one H100 node keeps the recipe's layout."""
    if kind == "H100" and tasks == 1:
        return config  # the recipe's own layout: experts over every device of one 8xH100 node
    if is_tpu(kind):
        return fit_tpu(config, kind, tasks)
    from fray.types import GpuConfig

    count = HARDWARE[kind]
    devices = count * tasks
    trainer_cfg = dataclasses.replace(config.trainer, expert_axis_size=count, replica_axis_size=tasks)
    resources = dataclasses.replace(config.resources, device=GpuConfig(variant=kind, count=count))
    if tasks == 1:
        return dataclasses.replace(config, trainer=trainer_cfg, resources=resources)
    resources = dataclasses.replace(resources, replicas=tasks)
    batch, accum = config.trainer.trainer.train_batch_size, config.trainer.grad_accum_microbatches
    if batch % (accum * devices) != 0:
        raise RuntimeError(f"batch {batch} does not split into {accum} microbatches over {devices} devices")
    out = dataclasses.replace(config, trainer=trainer_cfg, resources=resources)
    if config.eval is not None and config.eval.eval_batch_size % devices != 0:
        eval_batch = devices * -(-config.eval.eval_batch_size // devices)
        out = dataclasses.replace(out, eval=dataclasses.replace(config.eval, eval_batch_size=eval_batch))
    return out


def tpu_slice_variant(gen: str, chips: int) -> str:
    """The Cloud TPU name of a slice of ``chips`` chips of ``gen``: v4 and v5p count TensorCores (two per chip), v5e and
    v6e count chips (v4-128 is 64 chips on 16 hosts)."""
    prefix, per_chip = TPU_SLICE_NAMES[gen]
    return f"{prefix}-{per_chip * chips}"


def fit_tpu(config, kind: str, tasks: int = 1):
    """Planner q0160: one TPU host. Experts sharded over its chips; the model's GPU-only kernels replaced by the same
    math off-GPU: SConv's reference (the recipe pins ``triton_gpu``, which refuses a TPU), while attention and KDA
    already select their XLA paths off-GPU; the dropless eval's local MoE is ``scatter`` (``sonic`` is Hopper
    Triton), and the eval batch is ``TPU_EVAL_PER_DEVICE`` per chip. Model, global batch, schedule, data and
    optimizer are unchanged; ``--grad-accum`` splits the batch into microbatches (the QB bias update is then their mean).

    A whole multi-host slice (the loop's ``whole_slice`` pools: ``tasks`` hosts, one JAX process per host, every chip on
    the slice's ICI) has the GB200 gang's layout (node l16): the hosts are data-parallel replicas (replica axis =
    hosts) and the experts stay sharded within each host's chips, so each host holds what one host holds alone. The
    global batch splits into ``--grad-accum`` microbatches over every chip of the slice (``--grad-accum 1`` is the
    recipe's own single-batch update, which one host approximates with microbatches); the eval batch is
    ``TPU_EVAL_PER_DEVICE`` per chip of the slice (the eval covers the whole eval set at any batch size). ``tasks`` = 1
    is the one-host layout exactly."""
    from fray.types import TpuConfig

    gen, count = kind.removeprefix("TPU-"), HARDWARE[kind]
    if tasks != num_tasks():
        raise RuntimeError(f"a layout for {tasks} TPU hosts in a job of {num_tasks()} tasks")
    if tasks == 1:
        variant = TPU_VARIANTS.get((gen, count))
    else:
        variant = tpu_slice_variant(gen, count * tasks) if gen in TPU_SLICE_NAMES else None
    if variant is None:
        raise RuntimeError(f"no TPU variant for {tasks} hosts of {count} chips of {gen}")
    devices = count * tasks
    batch, accum = config.trainer.trainer.train_batch_size, config.trainer.grad_accum_microbatches
    if batch % (accum * devices) != 0:
        raise RuntimeError(f"batch {batch} does not split into {accum} microbatches over {devices} chips")
    trainer_cfg = dataclasses.replace(config.trainer, expert_axis_size=count, replica_axis_size=tasks)
    resources = dataclasses.replace(config.resources, device=TpuConfig(variant=variant))
    model = dataclasses.replace(config.model, sconv_impl="reference")
    out = dataclasses.replace(config, trainer=trainer_cfg, resources=resources, model=model)
    if config.eval is not None:
        out = dataclasses.replace(out, eval=dataclasses.replace(
            config.eval, eval_batch_size=TPU_EVAL_PER_DEVICE * devices, dropless_eval_moe_implementation="scatter"))
    return out


def check_end(recorder: "Recorder", sub: str, last_needed: int, timing_from: int, stop_after):
    """The arm's end checks over every attempt's records: the final Paloma eval was logged, training reached the last step, and
    the step time. Returns (durations, durations_skip5, s_step, resumed); s_step is None only for a resumed run with no step
    durations kept from any attempt. Replaces the whole run's loss record on the recorder for the summary (infra j7267)."""
    loss_all, duration_all = recorder.all_loss(), recorder.all_duration()
    resumed = 0 not in recorder.loss
    durations = [d for s, d in sorted(duration_all.items()) if s is not None and s >= timing_from]
    if not durations:  # short smoke runs
        durations = [d for s, d in sorted(duration_all.items()) if s is not None and s >= SKIP_STEPS]
    durations_skip5 = [d for s, d in sorted(duration_all.items()) if s is not None and s >= SKIP_STEPS]
    if stop_after is None and PALOMA_MACRO not in recorder.eval:
        raise RuntimeError(f"{sub}: no {PALOMA_MACRO} was logged (eval keys: {sorted(recorder.eval)[:20]})")
    if not durations and not resumed:
        raise RuntimeError(f"{sub}: no {SKIP_STEPS}+ step durations were logged")
    reached = max((s for s in loss_all if s is not None), default=-1)
    if resumed and stop_after is None and recorder.eval_step is not None:
        reached = max(reached, recorder.eval_step)  # restored at or near the end: the final eval ran on the step it reached
    if reached < last_needed:
        raise RuntimeError(f"{sub}: training stopped early (last logged step {reached if reached >= 0 else None})")
    s_step = statistics.median(durations) if durations else None
    if s_step is None:
        log(f"{sub}: resumed with no step durations from any attempt (earlier attempts kept none); step time not measured")
    recorder.loss = loss_all  # the summary reports the whole run's training record
    return durations, durations_skip5, s_step, resumed


def run_one(args) -> None:
    """One training process: the recipe run, then its summary in the store (read by ``pair``/``single``)."""
    from experiments.grug.fast_track import launch

    sub = args.tag
    summary_url = f"{store()}/{sub}/summary.json"
    done = read_json(summary_url)
    if done is not None:
        log(f"{sub}: already finished ({summary_url}); not retraining")
        (run_dir() / f"{sub}.json").write_text(json.dumps(done, indent=1, sort_keys=True))
        return
    tasks = num_tasks()
    gang = tasks > 1
    # A gang's trays must agree on the run id and the checkpoint path, so a gang uses fixed ones. Its saves use
    # LEVANTER_TS_COPY_SOURCE=1 (arm.sh, the pool's env), shown exact on GB200 (infra j1159), so a preempted gang
    # resumes from its own checkpoints, as the pool's resume_with_env says.
    stop_after = getattr(args, "stop_after", None)
    records_url = f"{store()}/{sub}/step_records.json"
    prior = (read_json(records_url) or {}) if stop_after is None else {}
    prior_loss = {int(k): v for k, v in (prior.get("loss") or {}).items()}
    attempt = gang_attempt(prior_loss) if gang else time.strftime("%m%d%H%M%S")
    run_id = os.environ.get("LOOP_RUN_ID", "local")
    wandb_id = wandb_run_id(run_id, sub, attempt)
    wandb_name = f"{os.environ.get('WANDB_NAME') or 'belay-wn-bs-' + run_id}-{sub}"
    out = f"{store()}/{sub}/run"
    os.environ.setdefault("MARIN_PREFIX", DATA_PREFIX)
    os.environ.setdefault("MARIN_TEMP_PREFIX", f"{store()}/tmp")
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax-compilation-cache")
    os.environ.setdefault("LOOP_HIDDEN_NORM_EVERY", str(HIDDEN_NORM_EVERY))  # node lbt (logging only)
    os.environ.setdefault("LOOP_ANGLE_EVERY", str(ANGLE_EVERY))  # q0277 (logging only)
    # the run's keep/ copy (elrf) and a mirror beside LAD_INDEX, so a CoreWeave CPU read reaches TPU arms' angles too
    os.environ.setdefault("LOOP_ANGLE_URL", f"{store()}/keep/angles-{sub}.jsonl,{LAD_INDEX}-angles/angles-{sub}.jsonl")
    # node clg: the closed-loop ELR history (keep/ copy and a mirror beside LAD_INDEX, which a replay cell reads)
    os.environ.setdefault("LOOP_CLG_URL", f"{store()}/keep/clg-{sub}.json,{LAD_INDEX}-clg/clg-{sub}.json")
    # node htx: the per-slice angle path history (keep/ copy and a mirror beside LAD_INDEX, which a replay cell reads)
    os.environ.setdefault("LOOP_APATH_URL", f"{store()}/keep/apath-{sub}.npz,{LAD_INDEX}-apath/apath-{sub}.npz")

    extra_opt = tuple(args.opt_extra or ())
    grad_accum = getattr(args, "grad_accum", None)
    config, kwargs = build_config(
        args.variant, args.seed, args.num_steps, wandb_id, out, args.rung, extra_opt, grad_accum
    )
    if stop_after is not None and getattr(args, "smoke_eval", False):
        # q0160's TPU smoke: stopped after ``stop_after`` steps with the end-of-run eval and checkpoint kept, so the
        # eval and the store's checkpoint path are exercised too.
        config = dataclasses.replace(config, stop_after_steps=stop_after)
        if os.environ.get("SMOKE_NO_CKPT") == "1":
            # Node sto: a short probe keeps its end eval but saves no checkpoints, so a preempted attempt retrains
            # from step 0 and every per-step series (train loss, c-bar) stays whole.
            config = dataclasses.replace(config, trainer=dataclasses.replace(config.trainer, save_checkpoints=False))
    elif stop_after is not None:
        # Node l16's smoke: the full run's schedule, stopped after ``stop_after`` steps, no eval, no checkpoints.
        trainer_cfg = dataclasses.replace(config.trainer, save_checkpoints=False)
        config = dataclasses.replace(config, stop_after_steps=stop_after, eval=None, trainer=trainer_cfg)
    if stop_after is None:
        every = temporary_save_every(args.num_steps)
        config = dataclasses.replace(config, trainer=dataclasses.replace(config.trainer, temporary_save_every=every))
    facts = check_recipe_assumptions(config)
    kind, gpu_names = detect_hardware()
    log(f"GPUs: {gpu_names} -> {kind}; task {task_index()} of {tasks}")
    config = fit_hardware(config, kind, tasks)
    checkpoint_dir = "checkpoints-gang" if gang else "checkpoints"
    config = localize(config, sub=sub, wandb_name=wandb_name, wandb_id=wandb_id, checkpoint_dir=checkpoint_dir)
    opt = config.optimizer
    log(
        f"{sub}: variant={args.variant} seed={args.seed} steps={config.trainer.trainer.num_train_steps} "
        f"batch={config.trainer.trainer.train_batch_size} lr={opt.learning_rate} adam_lr={opt.adam_lr} "
        f"radial_muonh={opt.radial_muonh} cap={opt.radial_muonh_cap} decay_power={opt.muonh_decay_power} "
        f"radial_lr_mult={opt.radial_lr_mult} radial_rho_lr_mult={opt.radial_rho_lr_mult} "
        f"radial_r0_mult={opt.radial_r0_mult} radial_r0_table={opt.radial_r0_table!r} "
        f"radial_radius_frozen={opt.radial_radius_frozen} "
        f"muonw={opt.muonw} muonw_lr_mult={opt.muonw_lr_mult} muonw_wd={opt.muonw_matrix_weight_decay} "
        f"muonw_aux_wd={opt.muonw_aux_weight_decay} muonc={opt.muonc} muonw_head_lr_mult={opt.muonw_head_lr_mult} "
        f"muonw_init_mult={opt.muonw_init_mult} muonw_init_law={opt.muonw_init_law} "
        f"rung={args.rung} "
        f"head_anneal_power={opt.head_anneal_power} matrix_anneal_power={opt.matrix_anneal_power} "
        f"matrix_anneal_start={opt.matrix_anneal_start} matrix_anneal_continuous={opt.matrix_anneal_continuous} "
        f"anneal_on={opt.anneal_on} muonw_uh={opt.muonw_uh} muon_step_stats={opt.muon_step_stats} ball_kappa_mult={opt.ball_kappa_mult} law_ball_kappa={opt.law_ball_kappa} "
        f"grad_accum={config.trainer.grad_accum_microbatches} "
        f"schedule={opt.lr_schedule} model={facts} expert_axis={config.trainer.expert_axis_size} "
        f"replica_axis={config.trainer.replica_axis_size} tasks={tasks} stop_after={config.stop_after_steps} "
        f"eval_batch={config.eval.eval_batch_size if config.eval is not None else None} "
        f"checkpoints={config.trainer.trainer.checkpointer.base_path} "
        f"temporary_save_every={config.trainer.temporary_save_every} "
        f"LEVANTER_TS_COPY_SOURCE={os.environ.get('LEVANTER_TS_COPY_SOURCE')}"
    )

    # summary.json (checked above) is this arm's completion record. A train.py completion marker without it means an
    # earlier attempt finished its final eval but was preempted before the summary was written (r1967); the marker
    # would make _run_grug_local return at once with no eval logged. Remove it so this attempt trains and evaluates
    # from its latest checkpoint. Not for a gang,
    # whose trays would race on the marker.
    marker = config.trainer.completion_marker_path
    if marker is not None and not gang and stop_after is None:
        import fsspec

        fs, path = fsspec.core.url_to_fs(marker)
        if fs.exists(path):
            log(f"{sub}: stale completion marker {marker} without {summary_url}; removing it and training")
            fs.rm(path)

    from experiments.grug.fast_track import train as fast_train
    from marin.training.training import resolve_training_env

    ragged = config.model.moe_implementation == fast_train.RAGGED_MOE_IMPLEMENTATION
    if is_tpu(kind):
        # q0160: the runtime defaults are CUDA's (allocator, jemalloc preload, --xla_gpu_* flags); only PGLE's applies.
        os.environ.setdefault("JAX_ENABLE_PGLE", "false")
    else:
        fast_train._apply_runtime_defaults(
            inline_watch_enabled=config.trainer.trainer.watch.is_enabled,
            ragged_transport=config.ragged_transport if ragged else None,
            processes_per_task=config.processes_per_task,
        )
    for name, value in resolve_training_env(base_env=dict(os.environ), resources=config.resources).items():
        os.environ.setdefault(name, value)
    log(f"XLA_FLAGS={os.environ.get('XLA_FLAGS')}")

    recorder = Recorder()
    recorder.run_id = wandb_id
    recorder.step0_reference = math.log(config.model.vocab_size)
    recorder.step0_floor = STEP0_FLOOR * max(1.0, config.model.logit_mult) ** 2
    norms_first_url = f"{store()}/{sub}/norms_first.json"
    saved = read_json(norms_first_url) if stop_after is None else None
    if saved:
        recorder.norms_first = (saved["step"], saved["norms"])
        log(f"{sub}: first weight norms from step {saved['step']} restored from {norms_first_url}")
    elif primary():
        recorder.norms_first_url = norms_first_url
    recorder.max_step_s = getattr(args, "max_step_s", None)
    if stop_after is None:
        recorder.prior_loss = prior_loss
        recorder.prior_duration = {int(k): v for k, v in (prior.get("duration") or {}).items()}
        if recorder.prior_loss:
            log(f"{sub}: earlier attempts' records restored: {len(recorder.prior_loss)} steps, last {max(recorder.prior_loss)}")
        if primary():
            recorder.records_url = records_url
    install_recorder(recorder, args.num_steps, args.fraction_base, args.fraction_span, sub)
    begin = time.time()
    fast_train._run_grug_local(config)
    wall = time.time() - begin
    tpu_gang = gang and is_tpu(kind)
    if not primary():
        # Task 0 logs to W&B and writes the summary; the other trays only train. Leave without JAX teardown (r0645).
        log(f"{sub}: task {task_index()} of {tasks} finished training after {wall:.0f}s")
        if tpu_gang:
            leave_tpu_gang(sub)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    if not recorder.url and tpu_gang:
        # A whole TPU slice: JAX numbers TPU processes by the slice's own layout, so the process that runs the online W&B run
        # (JAX process 0) need not be the loop's task 0, which writes the records (wsl-check r13738: task 0 was process 9).
        # Every process logs the same values; the URL is that run's, by its fixed gang id.
        import jax

        if jax.process_index() != 0:
            tracker_cfg = config.trainer.trainer.tracker
            recorder.url = f"https://wandb.ai/{tracker_cfg.entity}/{tracker_cfg.project}/runs/{wandb_id}"
            log(f"{sub}: W&B runs on JAX process 0, not on this task (JAX process {jax.process_index()}); its run is {recorder.url}")

    last_needed = (args.num_steps if stop_after is None else min(stop_after, args.num_steps)) - 1
    timing_from = TIMING_FROM_STEP if stop_after is None else STEP_GATE_FROM
    durations, durations_skip5, s_step, resumed = check_end(recorder, sub, last_needed, timing_from, stop_after)
    tokens_per_step = config.trainer.trainer.train_batch_size * launch.SEQ_LEN
    last_steps = sorted(recorder.loss)[-50:]
    summary = {
        "tag": sub,
        "variant": args.variant,
        "seed": args.seed,
        "num_steps": args.num_steps,
        "steps_logged": len(recorder.loss),
        "last_step": max(recorder.loss) if recorder.loss else None,
        "paloma_macro_loss": recorder.eval.get(PALOMA_MACRO),
        "paloma_macro_bpb": recorder.eval.get(PALOMA_MACRO_BPB),
        "eval": {k: v for k, v in recorder.eval.items() if k.count("/") <= 2},
        "step_time_s": s_step,
        "step_time_mean_s": statistics.fmean(durations) if durations else None,
        "step_time_unmeasured": s_step is None,
        "step_time_from_step": timing_from if len(recorder.duration) > timing_from else SKIP_STEPS,
        "step_time_median_skip5_s": statistics.median(durations_skip5) if durations_skip5 else None,
        "train_wall_s": wall,
        "tokens_per_second": tokens_per_step / s_step if s_step else None,
        "train_loss_final": recorder.loss[max(recorder.loss)] if recorder.loss else None,
        "train_loss_last50": statistics.fmean(recorder.loss[s] for s in last_steps) if last_steps else None,
        "train_loss_every10": train_loss_blocks(recorder.loss, 10),
        "angle_url": (os.environ.get("LOOP_ANGLE_URL") or "").split(",")[-1] or None
        if int(os.environ.get("LOOP_ANGLE_EVERY") or 0) > 0 else None,
        "family_radius_ratio": family_radii(recorder),
        "hidden_series": hidden_series_summary(recorder, args.num_steps),
        "family_norm_marks": family_norm_marks(recorder),
        "norm_steps": [recorder.norm_steps[0], recorder.norm_steps[-1]] if recorder.norm_steps else [],
        "tracking_url": recorder.url,
        "wandb_id": wandb_id,
        "optimizer": {
            "learning_rate": opt.learning_rate,
            "adam_lr": opt.adam_lr,
            "adam_lr_mult": opt.adam_lr_mult,
            "radial_muonh": opt.radial_muonh,
            "radial_muonh_cap": opt.radial_muonh_cap,
            "radial_lr_mult": opt.radial_lr_mult,
            "radial_rho_lr_mult": opt.radial_rho_lr_mult,
            "radial_r0_mult": opt.radial_r0_mult,
            "radial_r0_table": opt.radial_r0_table,
            "radial_radius_frozen": opt.radial_radius_frozen,
            "muonh_decay_power": opt.muonh_decay_power,
            "lr_schedule": opt.lr_schedule,
            "muonw": opt.muonw,
            "muonw_lr_mult": opt.muonw_lr_mult,
            "muonw_matrix_weight_decay": opt.muonw_matrix_weight_decay,
            "muonw_aux_weight_decay": opt.muonw_aux_weight_decay,
            "muonc": opt.muonc,
            "head_anneal_power": opt.head_anneal_power,
            "matrix_anneal_power": opt.matrix_anneal_power,
            "matrix_anneal_start": opt.matrix_anneal_start,
            "matrix_anneal_continuous": opt.matrix_anneal_continuous,
            "anneal_on": opt.anneal_on,
            "muonw_head_lr_mult": opt.muonw_head_lr_mult,
            "muonw_init_mult": opt.muonw_init_mult,
            "muonw_init_law": opt.muonw_init_law,
            "muonw_law_kappa": opt.muonw_law_kappa if opt.muonw_init_law else None,
            "muonw_uh": opt.muonw_uh,
            "muon_step_stats": opt.muon_step_stats,
            "matrix_elr_shape": getattr(opt, "matrix_elr_shape", None),
            "head_elr_shape": getattr(opt, "head_elr_shape", False),
            "head_elr_power": getattr(opt, "head_elr_power", None),
            "angle_alloc": getattr(opt, "angle_alloc", None),
            "ball_kappa_mult": opt.ball_kappa_mult,
            "ball_lr_mult": opt.ball_lr_mult,
            "law_ball_kappa": opt.law_ball_kappa,
            "law_ball_kappa_star": opt.law_ball_kappa_star,
            "beta2": opt.beta2,
            "warmup": opt.warmup,
            "min_lr_ratio": opt.min_lr_ratio,
        },
        "rung": args.rung,
        "opt_extra": list(extra_opt),
        "train_batch_size": config.trainer.trainer.train_batch_size,
        "model": facts,
        "train_cache": kwargs.get("train_cache_dir"),
        "hardware": kind,
        "gpus": gpu_names,
        "expert_axis_size": config.trainer.expert_axis_size,
        "grad_accum_microbatches": config.trainer.grad_accum_microbatches,
        "replica_axis_size": config.trainer.replica_axis_size,
        "num_tasks": tasks,
        "gpus_total": HARDWARE[kind] * tasks,
        "layout": f"{tasks}x{HARDWARE[kind]} {kind}, grad_accum {config.trainer.grad_accum_microbatches}",
        "per_device_microbatch": config.trainer.trainer.train_batch_size
        // (config.trainer.grad_accum_microbatches * HARDWARE[kind] * tasks),
        "eval_batch_size": config.eval.eval_batch_size if config.eval is not None else None,
        "stop_after_steps": stop_after,
        # node tr0: KEEP_TRAIN_LOSS=1 keeps every step's train loss in a full run's summary too (paired loss paths)
        "train_loss_by_step": {str(s): v for s, v in sorted(recorder.loss.items())
                               if stop_after is not None or os.environ.get("KEEP_TRAIN_LOSS") == "1"},
        "step_durations": {str(s): v for s, v in sorted(recorder.duration.items()) if stop_after is not None},
        "early_train_loss": recorder.early_loss,
        "step0_reference": recorder.step0_reference,
        "resumed": resumed,
        "source_commit": os.environ.get("SOURCE_COMMIT") or os.environ.get("GIT_COMMIT"),
        "logit_mult": config.model.logit_mult,
    }
    # Node lgs: head norm and final-norm gain at every watch read (every 10 steps), for the effective logit scale.
    summary["lgs_series"] = {k: {str(s): v for s, v in sorted(rows.items())} for k, rows in recorder.series.items()
                             if k.startswith("lgs/")}
    # Node uhs2: the per-read step statistics (scalar medians over slices, and per group), every run that logs them;
    # a smoke keeps every hidden/ and muonstep/ row (per family too), for the drift and step-size checks.
    summary["muonstep_series"] = {k: {str(s): v for s, v in sorted(rows.items())} for k, rows in recorder.series.items()
                                  if k.startswith("muonstep/") and (k.count("/") == 1 or "_median/" in k
                                                                    or k.startswith(("muonstep/eta/", "muonstep/decay/")))}
    if stop_after is not None:
        summary["series_full"] = {k: {str(s): v for s, v in sorted(rows.items())} for k, rows in recorder.series.items()}
    if opt.radial_r0_table or os.environ.get("PSN_SLICE_NORMS") == "1":
        # Node psn: every logged per-slice norm at the first and last watch reads (compared with the r0 table).
        summary["param_norms_first"] = recorder.norms_first[1] if recorder.norms_first else {}
        summary["param_norms_last"] = recorder.norms_last[1] if recorder.norms_last else {}
        summary["param_norm_steps"] = [recorder.norms_first[0] if recorder.norms_first else None,
                                       recorder.norms_last[0] if recorder.norms_last else None]  # fmt: skip
    if not recorder.url:
        raise RuntimeError(f"{sub}: no online W&B run URL was captured")
    write_json(summary_url, summary)
    (run_dir() / f"{sub}.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    log(f"{sub}: paloma macro {summary['paloma_macro_loss']}, {s_step if s_step is None else round(s_step, 4)} s/step, {recorder.url}")
    if gang and is_tpu(kind):
        leave_tpu_gang(sub)
    # The run, its W&B finish and its summary are complete. Leave without interpreter teardown: in bs's smoke
    # r0645 the process hung for an hour in JAX's distributed shutdown after this point until it was killed.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


TWIN_POLL_S = 300
SUPERSEDED_EXIT = 3


def twin_finished(tag: str) -> dict | None:
    """node ltd: each tl-d rung is sent twice (H100 and GB200) with the same tag; the first copy to finish writes
    ``LAD_INDEX/<tag>.json``. Returns that entry when another loop run wrote it, else None."""
    try:
        entry = read_json(f"{LAD_INDEX}/{tag}.json")
    except Exception as exc:  # noqa: BLE001
        log(f"twin check of {tag} failed (training continues): {exc!r}")
        return None
    if not entry or entry.get("loop_run_id") == os.environ.get("LOOP_RUN_ID"):
        return None
    if entry.get("num_steps") != entry.get("rung_steps") or entry.get("last_step") is None:
        return None
    return entry


def superseded(tag: str, entry: dict) -> None:
    message = (
        f"SUPERSEDED: the other copy of {tag} (loop run {entry.get('loop_run_id')}, {entry.get('hardware')}) finished "
        f"first with Paloma macro {entry.get('paloma_macro_loss')}; this copy stops and reports no result of its own"
    )
    log(message)
    (run_dir() / "superseded.json").write_text(json.dumps({"tag": tag, "twin": entry}, indent=1, sort_keys=True))
    raise SystemExit(SUPERSEDED_EXIT)


def train_child(
    variant, seed, num_steps, tag, fraction_base, fraction_span, rung="d512", extra_opt=(), watch_twin=False,
    grad_accum=None, stop_after=None, max_step_s=None, smoke_eval=False,
) -> dict:
    command = [
        sys.executable, "-m", "experiments.belay_loop.speedrun_arm", "run-one",
        "--variant", variant, "--seed", str(seed), "--num-steps", str(num_steps), "--tag", tag,
        "--fraction-base", repr(fraction_base), "--fraction-span", repr(fraction_span), "--rung", rung,
    ]  # fmt: skip
    for setting in extra_opt:
        command += ["--opt-extra", setting]
    for flag, value in (("--grad-accum", grad_accum), ("--stop-after", stop_after), ("--max-step-s", max_step_s)):
        if value is not None:
            command += [flag, str(value)]
    if smoke_eval:
        command += ["--smoke-eval"]
    log(f"launch {tag}: {' '.join(command)}")
    begin = time.time()
    path = run_dir() / f"{tag}.json"
    if watch_twin and (entry := twin_finished(tag)):
        superseded(tag, entry)
    child = subprocess.Popen(command)
    summary_seen = None
    last_twin_check = time.time()
    watch_memory = tpu_generation() is not None
    last_memory_log, memory_peak = 0.0, 0.0
    while (code := child.poll()) is None:
        time.sleep(5)
        if watch_memory and time.time() - last_memory_log > 60:
            # q0160: r0376's TPU child was OOM-killed at the cgroup's 120 GiB limit; log host memory each minute.
            last_memory_log = time.time()
            mem = cgroup_memory()
            if isinstance(mem.get("current"), float):
                memory_peak = max(memory_peak, mem["current"])
            log(f"{tag}: host memory {mem}")
        if watch_twin and summary_seen is None and time.time() - last_twin_check > TWIN_POLL_S:
            last_twin_check = time.time()
            if entry := twin_finished(tag):
                child.kill()
                child.wait()
                superseded(tag, entry)
        if path.exists() and summary_seen is None:
            summary_seen = time.time()
        if summary_seen is not None and time.time() - summary_seen > CHILD_EXIT_GRACE_S:
            log(f"{tag}: summary written but the process has not exited after {CHILD_EXIT_GRACE_S}s; killing it")
            child.kill()
            child.wait()
            code = 0
            break
    log(f"{tag} exited {code} after {time.time() - begin:.0f}s" + (f" (host memory peak seen {memory_peak} GiB, {cgroup_memory()})" if watch_memory else ""))
    if not primary():
        # Node l16: a gang's other trays write nothing; each exits with its training process's code.
        raise SystemExit(code)
    if code == SLOW_EXIT:
        raise SystemExit(f"{tag}: speed gate failed (steps {STEP_GATE_FROM}-{STEP_GATE_AT} slower than {max_step_s} s/step)")
    if code == GATE_EXIT:
        raise SystemExit(f"{tag}: smoke gate failed (step 0-3 loss); every arm of this node stops as a harness defect")
    if code != 0 or not path.exists():
        raise RuntimeError(f"{tag} failed (exit {code})")
    return json.loads(path.read_text())


# ---------------------------------------------------------------- arm commands


def accelerator_hours() -> float:
    try:
        count = HARDWARE[detect_hardware()[0]]
    except Exception:  # noqa: BLE001
        count = 8
    return count * num_tasks() * (time.time() - STARTED) / 3600


def write_result(metrics: dict, state: dict, tracking_url: str, extra: dict) -> None:
    result = {"metrics": metrics, "state": state, "cost": accelerator_hours(), "tracking_url": tracking_url, **extra}
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(result, indent=1, sort_keys=True))


def radius_state(summary: dict, prefix: str = "") -> dict:
    radii = summary.get("family_radius_ratio") or {}
    state = {f"{prefix}radius_ratio/{family}": value for family, value in radii.items()}
    if radii:
        state[f"{prefix}weight_matrix_norm"] = statistics.median(radii.values())
        state[f"{prefix}weight_matrix_norm_max"] = max(radii.values())
    state[f"{prefix}tokens_per_second"] = summary["tokens_per_second"]
    state[f"{prefix}validation_loss"] = summary["paloma_macro_loss"]
    return state


def pair(args) -> None:
    variant, seed = args.variant, args.seed
    order = ["control", variant] if seed % 2 == 0 else [variant, "control"]
    runs = {}
    for i, name in enumerate(order):
        runs[name] = train_child(name, seed, BASELINE_STEPS, f"{name}-s{seed}", 0.45 * i, 0.45)
    control, cand = runs["control"], runs[variant]
    step_change = cand["step_time_s"] / control["step_time_s"] - 1
    metrics = {
        "paloma_macro_loss": cand["paloma_macro_loss"],
        "validation_loss": cand["paloma_macro_loss"],
        "control_paloma_macro_loss": control["paloma_macro_loss"],
        "paloma_macro_loss_diff_vs_control": cand["paloma_macro_loss"] - control["paloma_macro_loss"],
        "paloma_macro_bpb": cand["paloma_macro_bpb"],
        "control_paloma_macro_bpb": control["paloma_macro_bpb"],
        "step_time_s": cand["step_time_s"],
        "control_step_time_s": control["step_time_s"],
        "step_time_change": step_change,
        "tokens_per_second": cand["tokens_per_second"],
        "train_loss_final": cand["train_loss_final"],
        "control_train_loss_final": control["train_loss_final"],
        "train_loss_last50_diff_vs_control": cand["train_loss_last50"] - control["train_loss_last50"],
        "steps": BASELINE_STEPS,
        "seed": seed,
    }
    if abs(step_change) > STEP_TIME_TOLERANCE:
        steps = round(BASELINE_STEPS * control["step_time_s"] / cand["step_time_s"])
        log(f"stage B: {variant} s/step differs by {step_change:+.2%}; equal time at {steps} steps")
        eq = train_child(variant, seed, steps, f"{variant}-s{seed}-eqtime{steps}", 0.9, 0.1)
        runs["equal_time"] = eq
        metrics.update(
            equal_time_steps=steps,
            equal_time_paloma_macro_loss=eq["paloma_macro_loss"],
            equal_time_diff_vs_control=eq["paloma_macro_loss"] - control["paloma_macro_loss"],
            equal_time_train_wall_s=eq["train_wall_s"],
        )
    state = {**radius_state(cand), **radius_state(control, "control_")}
    urls = {name: summary["tracking_url"] for name, summary in runs.items()}
    write_result(metrics, state, cand["tracking_url"], {"tracking_urls": urls, "runs": runs, "order": order})


def single(args) -> None:
    summary = train_child(args.variant, args.seed, args.num_steps, f"{args.variant}-s{args.seed}-n{args.num_steps}", 0, 1)
    metrics = {
        "paloma_macro_loss": summary["paloma_macro_loss"],
        "validation_loss": summary["paloma_macro_loss"],
        "paloma_macro_bpb": summary["paloma_macro_bpb"],
        "diff_vs_belay_baseline": summary["paloma_macro_loss"] - BASELINE_PALOMA_MACRO,
        "step_time_s": summary["step_time_s"],
        "tokens_per_second": summary["tokens_per_second"],
        "train_loss_final": summary["train_loss_final"],
        "steps": args.num_steps,
        "seed": args.seed,
    }
    write_result(metrics, radius_state(summary), summary["tracking_url"], {"runs": {args.variant: summary}})


def paired_metrics(name: str, cand: dict, control: dict) -> dict:
    return {
        f"{name}/paloma_macro_loss": cand["paloma_macro_loss"],
        f"{name}/paloma_macro_loss_diff_vs_control": cand["paloma_macro_loss"] - control["paloma_macro_loss"],
        f"{name}/paloma_macro_bpb": cand["paloma_macro_bpb"],
        f"{name}/step_time_s": cand["step_time_s"],
        f"{name}/step_time_change": cand["step_time_s"] / control["step_time_s"] - 1,
        f"{name}/train_loss_last50_diff_vs_control": cand["train_loss_last50"] - control["train_loss_last50"],
    }


def seedset(args) -> None:
    """Node bs2: every variant at one seed on this host; the control is in the same arm, so the pairs share hardware.
    Top-level metrics are softcap's (the node's prediction bs2p1); every variant's are under ``<variant>/``."""
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    if "control" not in variants or any(v not in VARIANTS for v in variants):
        raise SystemExit(f"--variants must name known variants including control, got {variants}")
    order = ["control", *[v for v in variants if v != "control"]]
    if args.seed % 2 == 1:
        order = order[::-1]  # alternate the position of the control between seeds
    kind, _ = detect_hardware()
    if args.stage_b and kind != "H100":
        raise SystemExit("stage B (equal time) needs H100 timing")
    span = (0.85 if args.stage_b else 1.0) / len(order)
    runs = {}
    for i, name in enumerate(order):
        runs[name] = train_child(name, args.seed, BASELINE_STEPS, f"{name}-s{args.seed}", span * i, span)
    control = runs["control"]
    head = "softcap" if "softcap" in runs else next(v for v in order if v != "control")
    metrics = {
        "paloma_macro_loss": runs[head]["paloma_macro_loss"],
        "validation_loss": runs[head]["paloma_macro_loss"],
        "paloma_macro_loss_diff_vs_control": runs[head]["paloma_macro_loss"] - control["paloma_macro_loss"],
        "control_paloma_macro_loss": control["paloma_macro_loss"],
        "control_paloma_macro_bpb": control["paloma_macro_bpb"],
        "control_step_time_s": control["step_time_s"],
        "control_diff_vs_belay_baseline": control["paloma_macro_loss"] - BASELINE_PALOMA_MACRO,
        "step_time_s": runs[head]["step_time_s"],
        "step_time_change": runs[head]["step_time_s"] / control["step_time_s"] - 1,
        "tokens_per_second": runs[head]["tokens_per_second"],
        "steps": BASELINE_STEPS,
        "seed": args.seed,
        "hardware_h100": float(kind == "H100"),
    }
    for name in order:
        if name != "control":
            metrics.update(paired_metrics(name, runs[name], control))
    if args.stage_b:
        for name in [v for v in order if v != "control"]:
            change = runs[name]["step_time_s"] / control["step_time_s"] - 1
            if abs(change) <= STEP_TIME_TOLERANCE:
                continue
            steps = round(BASELINE_STEPS * control["step_time_s"] / runs[name]["step_time_s"])
            log(f"stage B: {name} s/step differs by {change:+.2%}; equal time at {steps} steps")
            eq = train_child(name, args.seed, steps, f"{name}-s{args.seed}-eqtime{steps}", 0.85, 0.15)
            runs[f"{name}-equal-time"] = eq
            metrics[f"{name}/equal_time_steps"] = steps
            metrics[f"{name}/equal_time_diff_vs_control"] = eq["paloma_macro_loss"] - control["paloma_macro_loss"]
    state = {}
    for name in order:
        state.update(radius_state(runs[name], "" if name == head else f"{name}/"))
    for name in order:
        state[f"{name}/early_train_loss"] = runs[name].get("early_train_loss")
    urls = {name: summary["tracking_url"] for name, summary in runs.items()}
    write_result(
        metrics, state, runs[head]["tracking_url"], {"tracking_urls": urls, "runs": runs, "order": order, "hardware": kind}
    )


LAD_INDEX = os.environ.get("LAD_INDEX", "s3://marin-us-east-04a/kaiyuew/research-loop/index-lad")
"""Where every ``ladder`` arm also leaves its summary, so the node's read can pair arms without knowing run ids."""


def ladder_label(
    variant: str, lr_mult: float, matrix_wd: float, aux_wd: float, steps: int | None = None, head_lr_mult: float = 1.0,
    ball_kappa_mult: float | None = None, radial_lr_mult: float = 1.0, rho_lr_mult: float = 1.0, r0_mult: float = 1.0,
    psn: str | None = None, mc_init_mult: float = 1.0, mc_init_law: bool = False,
) -> tuple[str, tuple[str, ...]]:
    """Index label and --opt-set extras. Node lwh: a head LR multiplier other than 1 adds ``-h<mult>`` and
    ``muonw_head_lr_mult`` (muonw/muonc only); at 1 the label and extras are lad4's / ltd's / lmca's exactly.
    Node bnt: nonsi + tl-d's matrix LR (``radial_lr_mult``, the radius rate scaling with it, as KMA ns) and radius
    rate (``rho_lr_mult``) multipliers; either other than 1 adds ``-m<lr>-r<rho>`` and the two settings, and at (1, 1)
    the label and extras are lna's / bsn's exactly. Node bnr: an initial-radius multiplier (``r0_mult``) other than 1
    adds ``-m<lr>-r<rho>-i<r0>`` and ``radial_r0_mult`` (with the bnt settings, so the label names all three)."""
    if variant in HYB_VARIANTS:
        return hyb_label(variant, lr_mult, matrix_wd, aux_wd, steps, head_lr_mult, ball_kappa_mult, radial_lr_mult,
                         rho_lr_mult, r0_mult, psn, mc_init_mult, mc_init_law)  # fmt: skip
    if head_lr_mult != 1.0 and variant not in ("muonw", "muonc"):
        raise ValueError("--head-lr-mult is MuonW's AdamW head LR multiplier; only for muonw/muonc")
    if (mc_init_mult != 1.0 or mc_init_law) and variant not in ("muonw", "muonc", *LMCA_VARIANTS):
        raise ValueError("--mc-init-mult / --mc-init-law are MuonW/MuonC's starting size (node mci); muonw/muonc only")
    if mc_init_mult != 1.0 and mc_init_law:
        raise ValueError("--mc-init-mult and --mc-init-law exclude each other")
    tuned = radial_lr_mult != 1.0 or rho_lr_mult != 1.0
    if psn is not None:
        # Node psn: nonsi + tl-d at LR x1, radius rate x1, every learned slice's r0 from PSN_TABLE; ``learned`` keeps
        # the log-radius, ``frozen`` pins it (plain sphere step on those slices).
        if variant != "nonsi-tld" or tuned or r0_mult != 1.0 or psn not in PSN_CELLS:
            raise ValueError(f"--psn {psn!r} is node psn's nonsi-tld cell at LR x1, rho x1, r0 from the table")
        if steps is None:
            raise ValueError("psn cells need the run's step count for matrix_anneal_start")
        extra = (f"matrix_anneal_start={tld_start(steps)}", f"radial_r0_table={PSN_TABLE}")
        if psn == "frozen":
            extra += ("radial_radius_frozen=true",)
        return f"{variant}-psn-{psn}", extra
    if tuned and variant not in NONSI_TLD_VARIANTS:
        raise ValueError("--radial-lr-mult / --rho-lr-mult are nonsi + tl-d's step sizes (node bnt); only for nonsi-tld")
    if r0_mult != 1.0 and variant not in NONSI_TLD_VARIANTS and variant != "tld":
        # node scr: softcap + tl-d (``tld``) takes the same x r0 start as the nonsi-tld carriers.
        raise ValueError("--r0-mult is nonsi + tl-d's initial radius multiplier (node bnr); only for nonsi-tld / tld")
    if variant in TLD_VARIANTS or variant in NONSI_TLD_VARIANTS:
        if steps is None:
            raise ValueError("tl-d variants need the run's step count for matrix_anneal_start")
        if r0_mult != 1.0:
            return f"{variant}-m{radial_lr_mult:g}-r{rho_lr_mult:g}-i{r0_mult:g}", (
                f"matrix_anneal_start={tld_start(steps)}", f"radial_lr_mult={radial_lr_mult!r}",
                f"radial_rho_lr_mult={rho_lr_mult!r}", f"radial_r0_mult={r0_mult!r}")  # fmt: skip
        if tuned:
            return f"{variant}-m{radial_lr_mult:g}-r{rho_lr_mult:g}", (
                f"matrix_anneal_start={tld_start(steps)}", f"radial_lr_mult={radial_lr_mult!r}",
                f"radial_rho_lr_mult={rho_lr_mult!r}")  # fmt: skip
        return variant, (f"matrix_anneal_start={tld_start(steps)}",)
    if ball_kappa_mult is not None and variant not in LAWBALL_VARIANTS:
        raise ValueError("--ball-kappa-mult is the law-cap ball's cap multiplier; only for lawball")
    if variant in LAWBALL_VARIANTS:
        if steps is None:
            raise ValueError("lawball needs the run's step count for matrix_anneal_start")
        mult = LAWBALL_KAPPA_MULT if ball_kappa_mult is None else float(ball_kappa_mult)
        label = variant if abs(mult - LAWBALL_KAPPA_MULT) < 1e-9 else f"{variant}-k{mult:g}"
        return label, (f"matrix_anneal_start={tld_start(steps)}", f"ball_kappa_mult={mult!r}")
    if variant == "muonh-tld":
        if steps is None:
            raise ValueError("muonh-tld needs the run's step count for matrix_anneal_start")
        return variant, (f"matrix_anneal_start={tld_start(steps)}",)
    if variant not in ("muonw", "muonc", *LMCA_VARIANTS, *UH_VARIANTS):
        return variant, ()
    extra = (f"muonw_lr_mult={lr_mult}", f"muonw_matrix_weight_decay={matrix_wd}", f"muonw_aux_weight_decay={aux_wd}")
    label = f"{variant}-m{lr_mult:g}-w{matrix_wd:g}-a{aux_wd:g}"
    if variant in LMCA_VARIANTS or variant in UH_TLD_VARIANTS:
        if steps is None:
            raise ValueError("lmca variants need the run's step count for matrix_anneal_start")
        extra += (f"matrix_anneal_start={tld_start(steps)}",)
    if head_lr_mult != 1.0:
        extra += (f"muonw_head_lr_mult={head_lr_mult}",)
        label += f"-h{head_lr_mult:g}"
    # Node mci: the Muon matrices' starting size; at the defaults the label and extras are unchanged.
    if mc_init_law:
        extra += ("muonw_init_law=true",)
        label += "-xlaw"
    elif mc_init_mult != 1.0:
        extra += (f"muonw_init_mult={mc_init_mult!r}",)
        label += f"-x{mc_init_mult:.3g}"
    return label, extra


def hyb_label(
    variant: str, lr_mult: float, matrix_wd: float, aux_wd: float, steps: int | None, head_lr_mult: float,
    ball_kappa_mult, radial_lr_mult: float, rho_lr_mult: float, r0_mult: float, psn, mc_init_mult: float,
    mc_init_law: bool,
) -> tuple[str, tuple[str, ...]]:
    """Node hyb: index label and --opt-set extras of the two crossover cells. hyb-a takes ``r0_mult`` (WN's start) and
    ``aux_wd`` (the bar's AdamW decay); hyb-b takes ``lr_mult``, ``matrix_wd``, ``aux_wd`` and ``mc_init_mult`` (the
    bar's MuonC settings). Every other ladder knob is refused, so a cell names everything it changes."""
    if steps is None:
        raise ValueError("hyb cells need the run's step count for matrix_anneal_start")
    if head_lr_mult != 1.0 or ball_kappa_mult is not None or psn is not None or mc_init_law:
        raise ValueError("hyb cells take no --head-lr-mult, --ball-kappa-mult, --psn or --mc-init-law")
    if radial_lr_mult != 1.0 or rho_lr_mult != 1.0:
        raise ValueError("hyb cells keep nonsi-tld's matrix LR and radius rate at x1")
    start = (f"matrix_anneal_start={tld_start(steps)}",)
    if variant in HYB_WN_VARIANTS:
        if mc_init_mult != 1.0:
            raise ValueError("hyb-a's matrices are WN's: --r0-mult sets their start, not --mc-init-mult")
        extra = (*start, f"radial_r0_mult={r0_mult!r}", f"muonw_aux_weight_decay={aux_wd}")
        return f"{variant}-i{r0_mult:.3g}-a{aux_wd:g}", extra
    if r0_mult != 1.0:
        raise ValueError("hyb-b's matrices are MuonC's: --mc-init-mult sets their start, not --r0-mult")
    # the bar's own three MuonW settings (its aux decay is unused here, but keeps the config the bar's but hyb_group2)
    extra = (f"muonw_lr_mult={lr_mult}", f"muonw_matrix_weight_decay={matrix_wd}", f"muonw_aux_weight_decay={aux_wd}",
             *start)  # fmt: skip
    if mc_init_mult != 1.0:
        extra += (f"muonw_init_mult={mc_init_mult!r}",)
    return f"{variant}-m{lr_mult:g}-w{matrix_wd:g}-a{aux_wd:g}-x{mc_init_mult:.3g}", extra


ADAM_LR_MULT_ENV = "ADAM_LR_MULT"
"""Node alr (the person's 2026-11-26 ruling): the Adam group's peak LR (token_embed, routers, gates, norm gains, the
other Adam leaves) as a multiple of the recipe's MoeHeuristic adam_lr, applied the same way to WN and MuonC. Unset or 1
adds nothing (the run, label and tag are exactly the recipe's)."""


def adam_lr_mult_from_env(env=None) -> float:
    raw = (os.environ if env is None else env).get(ADAM_LR_MULT_ENV)
    if raw is None or raw == "":
        return 1.0
    mult = float(raw)
    if not (math.isfinite(mult) and 0.0 < mult <= 16.0):
        raise ValueError(f"{ADAM_LR_MULT_ENV} is a positive multiplier of adam_lr up to 16, got {raw!r}")
    return mult


def adam_lr_mult_extras(extra: tuple[str, ...], mult: float) -> tuple[tuple[str, ...], str]:
    """The optimizer override and label suffix for an Adam LR multiplier other than 1."""
    return (*extra, f"adam_lr_mult={mult!r}"), f"-al{mult:g}"


EMBED_LR_MULT_ENV = "EMBED_LR_MULT"
"""Proposer j13431: ``token_embed``'s LR alone as a multiple of the Adam-group LR (on top of ADAM_LR_MULT). Moves the
table to its own group with the Adam group's moments and no decay (embed_optimizer=ademamix), so 1.0 is the recipe's
update. Unset adds nothing (run, label and tag exactly as before)."""


def embed_lr_mult_from_env(env=None) -> float | None:
    raw = (os.environ if env is None else env).get(EMBED_LR_MULT_ENV)
    if raw is None or raw == "":
        return None
    mult = float(raw)
    if not (math.isfinite(mult) and 0.0 < mult <= 64.0):
        raise ValueError(f"{EMBED_LR_MULT_ENV} is a positive multiplier up to 64, got {raw!r}")
    return mult


def embed_lr_mult_extras(
    extra: tuple[str, ...], mult: float, *, adam_align: bool = False
) -> tuple[tuple[str, ...], str]:
    """The optimizer overrides and label suffix for a separate token_embed LR multiplier. With ADAM_ALIGN set (node
    aae) the table keeps X0281's AdamC rule at ``mult`` x the Adam LR, so no ``embed_optimizer`` is set."""
    if adam_align:
        return (*extra, f"embed_lr_mult={mult!r}"), f"-el{mult:g}"
    return (*extra, "embed_optimizer=ademamix", f"embed_lr_mult={mult!r}"), f"-el{mult:g}"


RADIAL_PIN_ENV = "RADIAL_PIN"
RADIAL_RHO_PATH_ENV = "RADIAL_RHO_PATH"
RADIAL_RHO_MULT_ENV = "RADIAL_RHO_MULT"
RADIAL_PIN_RHO_ENV = "RADIAL_PIN_RHO"
"""Operator node pin (2026-12-01): learned radii with a pinned total (``radial_pin``: writers / family / global), the
log-radius rate on the angular (AIR) path (``radial_rho_path=angle``) and its multiplier (``radial_rho_lr_mult``),
for the softcap carrier. Unset adds nothing (run, label and tag exactly as before)."""


def radial_pin_extras(extra: tuple[str, ...], env=None) -> tuple[tuple[str, ...], str]:
    """The optimizer overrides and label suffix of the node-pin knobs."""
    from experiments.grug.fast_track.radial_muonh import RADIAL_PIN_MODES

    env = os.environ if env is None else env
    suffix = ""
    pin = env.get(RADIAL_PIN_ENV) or ""
    if pin:
        if pin not in RADIAL_PIN_MODES:
            raise ValueError(f"{RADIAL_PIN_ENV} must be one of {RADIAL_PIN_MODES}, got {pin!r}")
        extra, suffix = (*extra, f"radial_pin={pin}"), suffix + f"-pin{pin}"
    rho_bound = env.get(RADIAL_PIN_RHO_ENV) or ""
    if rho_bound:
        value = float(rho_bound)
        if not pin or not (math.isfinite(value) and value > 1.0):
            raise ValueError(f"{RADIAL_PIN_RHO_ENV} needs {RADIAL_PIN_ENV} and a value > 1, got {rho_bound!r}")
        extra, suffix = (*extra, f"radial_pin_rho={value!r}"), suffix + f"-pr{value:g}"
    path = env.get(RADIAL_RHO_PATH_ENV) or "base"
    if path not in ("base", "angle"):
        raise ValueError(f"{RADIAL_RHO_PATH_ENV} must be base or angle, got {path!r}")
    if path == "angle":
        extra, suffix = (*extra, "radial_rho_path=angle"), suffix + "-rpa"
    raw = env.get(RADIAL_RHO_MULT_ENV) or ""
    if raw:
        mult = float(raw)
        if not (math.isfinite(mult) and 0.0 < mult <= 16.0):
            raise ValueError(f"{RADIAL_RHO_MULT_ENV} is a positive multiplier up to 16, got {raw!r}")
        # The r0 / bnt label path writes radial_rho_lr_mult=1.0 for every --r0-mult run; replace only that default.
        own = [s for s in extra if s.startswith("radial_rho_lr_mult=")]
        if any(float(s.partition("=")[2]) != 1.0 for s in own):
            raise ValueError(f"{RADIAL_RHO_MULT_ENV} would override the variant's own radial_rho_lr_mult {own}")
        extra = tuple(s for s in extra if not s.startswith("radial_rho_lr_mult="))
        extra, suffix = (*extra, f"radial_rho_lr_mult={mult!r}"), suffix + f"-rr{mult:g}"
    return extra, suffix


ADAM_ALIGN_ENV = "ADAM_ALIGN"
"""Operator node aam (2026-12-04): ``muonc`` gives the MuonH recipe the Adam side of Belay's X0281 (``adam_align``:
AdamW 0.05 on the rank >= 2 leaves of every Adam group, router weights and token_embed on AdamC 0.3). Unset adds
nothing (run, label and tag exactly as before)."""


def adam_align_extras(extra: tuple[str, ...], env=None) -> tuple[tuple[str, ...], str]:
    """The optimizer override and label suffix of the node-aam knob."""
    from experiments.grug.fast_track.optimizer import ADAM_ALIGN_MODES

    mode = (os.environ if env is None else env).get(ADAM_ALIGN_ENV) or ""
    if not mode:
        return extra, ""
    if mode not in ADAM_ALIGN_MODES:
        raise ValueError(f"{ADAM_ALIGN_ENV} must be one of {ADAM_ALIGN_MODES}, got {mode!r}")
    return (*extra, f"adam_align={mode}"), f"-aa{mode}"


KLS_ENV = "KLS"
"""Operator node kls (2026-12-06): ``KLS=1`` replaces MuonH's Newton-Schulz direction with online KL-Shampoo
(``matrix_direction=kl_shampoo``); ``KLS_BETA``, ``KLS_DAMPING``, ``KLS_FREQ`` and ``KLS_NORM`` set its knobs (unset:
the config defaults). Unset KLS adds nothing (run, label and tag exactly as before)."""


def kls_extras(extra: tuple[str, ...], env=None) -> tuple[tuple[str, ...], str]:
    """The optimizer overrides and label suffix of the node-kls knobs."""
    env = os.environ if env is None else env
    if not env.get(KLS_ENV):
        if any(env.get(k) for k in ("KLS_BETA", "KLS_DAMPING", "KLS_FREQ", "KLS_NORM")):
            raise ValueError("KLS_* knobs need KLS=1")
        return extra, ""
    if env[KLS_ENV] != "1":
        raise ValueError(f"{KLS_ENV} must be 1, got {env[KLS_ENV]!r}")
    out, suffix = (*extra, "matrix_direction=kl_shampoo"), "-kls"
    for key, field, cast in (("KLS_BETA", "kls_beta", float), ("KLS_DAMPING", "kls_damping", float),
                             ("KLS_FREQ", "kls_freq", int), ("KLS_NORM", "kls_norm", str)):
        raw = env.get(key)
        if raw:
            value = cast(raw)
            out += (f"{field}={value!r}" if cast is not str else f"{field}={value}",)
            suffix += f"-{key[4:].lower()[0]}{value:g}" if cast is not str else f"-{value}"
    return out, suffix


OKLS_ENV = "OKLS"
"""Operator node okls (2026-12-06): ``OKLS=1`` replaces MuonH's Newton-Schulz direction with Tilde's Online
KL-Shampoo (``matrix_direction=okls``); ``OKLS_BETA1``, ``OKLS_BETA2``, ``OKLS_EPS`` and ``OKLS_NORM`` set its knobs
(unset: the release defaults). Unset OKLS adds nothing."""


def okls_extras(extra: tuple[str, ...], env=None) -> tuple[tuple[str, ...], str]:
    """The optimizer overrides and label suffix of the node-okls knobs."""
    env = os.environ if env is None else env
    knobs = (("OKLS_BETA1", "okls_beta1", float, "b"), ("OKLS_BETA2", "okls_beta2", float, "s"),
             ("OKLS_EPS", "okls_eps", float, "e"), ("OKLS_NORM", "okls_norm", str, ""))
    if not env.get(OKLS_ENV):
        if any(env.get(k) for k, *_ in knobs):
            raise ValueError("OKLS_* knobs need OKLS=1")
        return extra, ""
    if env[OKLS_ENV] != "1" or env.get(KLS_ENV):
        raise ValueError(f"{OKLS_ENV} must be 1 and excludes {KLS_ENV}, got {env[OKLS_ENV]!r}")
    out, suffix = (*extra, "matrix_direction=okls"), "-okls"
    for key, field, cast, tag in knobs:
        raw = env.get(key)
        if raw:
            value = cast(raw)
            out += (f"{field}={value!r}" if cast is not str else f"{field}={value}",)
            suffix += f"-{tag}{value:g}" if cast is not str else f"-{value}"
    return out, suffix


RADIAL_NORM_REPLAY_ENV = "RADIAL_NORM_REPLAY"
"""Operator node nrp (2026-12-04): a ``norm_replay`` table (file name in experiments/grug/fast_track) that sets every
learned-radius slice's norm per update (``radial_norm_replay``) on the radial carrier. Unset adds nothing."""


def norm_replay_extras(extra: tuple[str, ...], env=None) -> tuple[tuple[str, ...], str]:
    """The optimizer override and label suffix of the node-nrp knob."""
    from experiments.grug.fast_track.norm_replay import table_path

    name = (os.environ if env is None else env).get(RADIAL_NORM_REPLAY_ENV) or ""
    if not name:
        return extra, ""
    if "/" in name or not table_path(name).is_file():
        raise ValueError(f"{RADIAL_NORM_REPLAY_ENV} names a table file in experiments/grug/fast_track, got {name!r}")
    stem = name.removesuffix(".json").removeprefix("norm_replay_")
    return (*extra, f"radial_norm_replay={name}"), f"-nrp{stem}"


SPARROW_SCOPE_ENV = "MUON_SPARROW_SCOPE"


def sparrow_scope_extras(extra: tuple[str, ...], sparrow_on: bool, env=None) -> tuple[tuple[str, ...], str]:
    """Node sparrow: MUON_SPARROW_SCOPE picks the Sparrow matrices (``up``, ``up_g`` default, ``up_g_attn``); it needs
    MUON_SPARROW=1. The default adds nothing, so default-scope labels match r14008's."""
    from experiments.grug.fast_track.grugmuon_stacked import SPARROW_SCOPES

    scope = (os.environ if env is None else env).get(SPARROW_SCOPE_ENV) or ""
    if not scope:
        return extra, ""
    if scope not in SPARROW_SCOPES:
        raise ValueError(f"{SPARROW_SCOPE_ENV} must be one of {SPARROW_SCOPES}, got {scope!r}")
    if not sparrow_on:
        raise ValueError(f"{SPARROW_SCOPE_ENV}={scope} needs MUON_SPARROW=1")
    if scope == "up_g":
        return extra, ""
    return (*extra, f"muon_sparrow_scope={scope}"), f"-sps{scope.replace('_', '')}"


DIRECTION_ENVS = ("MUON_PRE_NORM", "MUON_COEF", "MUON_NORMUON", "ORCA_GAMMA", "ORCA_FRAC")
"""Operator-optimizer directions (amendment 1 item 2), on the MuonH groups; unset adds nothing (run, label and tag
exactly as before):
- ``MUON_PRE_NORM`` ``in`` / ``out``: MuonEq row / column pre-normalization (``muon_pre_norm``; with ``MUON_SPARROW``
  the Muon matrices only);
- ``MUON_COEF`` ``polar_express``: Polar Express's Newton-Schulz quintics (``coefficient_type``; ``quintic`` default);
- ``MUON_NORMUON`` beta2 (paper 0.95): NorMuon's per-output-unit normalization (``muon_normuon_beta2``);
- ``ORCA_GAMMA`` (paper 1) with ``ORCA_FRAC`` (default 0.25): ORCA's early shaping (``orca_gamma``, ``orca_fraction``)."""


def direction_extras(extra: tuple[str, ...], env=None) -> tuple[tuple[str, ...], str, dict]:
    """The optimizer overrides, label suffix and arm-result metrics of the directions knobs (``DIRECTION_ENVS``)."""
    env = os.environ if env is None else env
    label, metrics = "", {}
    pre = env.get("MUON_PRE_NORM") or ""
    if pre:
        if pre not in ("in", "out"):
            raise ValueError(f"MUON_PRE_NORM must be in or out, got {pre!r}")
        extra, label = (*extra, f"muon_pre_norm={pre}"), label + f"-pn{pre}"
        metrics["muon_pre_norm_in"], metrics["muon_pre_norm_out"] = float(pre == "in"), float(pre == "out")
    coef = env.get("MUON_COEF") or ""
    if coef and coef != "quintic":
        if coef != "polar_express":
            raise ValueError(f"MUON_COEF must be quintic or polar_express, got {coef!r}")
        extra, label = (*extra, f"coefficient_type={coef}"), label + "-pe"
        metrics["polar_express"] = 1.0
    normuon = env.get("MUON_NORMUON") or ""
    if normuon:
        beta2 = float(normuon)
        if not 0.0 < beta2 < 1.0:
            raise ValueError(f"MUON_NORMUON is NorMuon's beta2 in (0, 1), got {normuon!r}")
        extra, label = (*extra, f"muon_normuon_beta2={beta2!r}"), label + f"-nm{beta2:g}"
        metrics["normuon_beta2"] = beta2
    gamma, frac = env.get("ORCA_GAMMA") or "", env.get("ORCA_FRAC") or ""
    if frac and not gamma:
        raise ValueError("ORCA_FRAC is ORCA's window; it needs ORCA_GAMMA")
    if gamma:
        g, f = float(gamma), float(frac or 0.25)
        if not g > 0 or not 0.0 < f <= 1.0:
            raise ValueError(f"ORCA_GAMMA must be > 0 and ORCA_FRAC in (0, 1], got {gamma!r}, {frac!r}")
        extra, label = (*extra, f"orca_gamma={g!r}", f"orca_fraction={f!r}"), label + f"-orca{g:g}f{f:g}"
        metrics.update(orca_gamma=g, orca_fraction=f)
    return extra, label, metrics


ACT_GRAD_CLIP_ENVS = ("ACT_GRAD_CLIP", "ACT_GRAD_CLIP_SITES", "ACT_GRAD_CLIP_MODE", "ACT_GRAD_CLIP_BETA")
"""Operator-optimizer direction (2026-12-06): activation-gradient clipping (``model.act_grad_clip_k``). Unset adds
nothing (run, label and tag exactly as before):
- ``ACT_GRAD_CLIP`` k > 0: each token's activation gradient at a site is clipped to k x the batch's RMS token norm;
- ``ACT_GRAD_CLIP_SITES`` ``blocks`` (default: every AttnRes block boundary and the embedding output) or
  ``branches`` (also every attention / MLP sublayer input, ``act_grad_clip_branches``);
- ``ACT_GRAD_CLIP_MODE`` (operator 2026-12-07) ``batch`` (default, as above), ``ema_token`` (each token against
  k x an EMA across steps of the site's RMS) or ``ema_batch`` (the whole site scaled when its batch RMS exceeds
  k x that EMA); ``act_grad_clip_mode``, label ``e`` / ``eb``;
- ``ACT_GRAD_CLIP_BETA`` the EMA decay (default 0.99, ``act_grad_clip_ema_beta``; label ``b<beta>`` otherwise)."""

_AGC_MODE_LABELS = {"batch": "", "ema_token": "e", "ema_batch": "eb"}


def act_grad_clip_env(env=None) -> tuple[tuple[str, ...], str, dict]:
    """The model overrides, label suffix and arm-result metrics of ``ACT_GRAD_CLIP_ENVS``."""
    env = os.environ if env is None else env
    k_text, sites = env.get("ACT_GRAD_CLIP") or "", env.get("ACT_GRAD_CLIP_SITES") or ""
    mode, beta_text = env.get("ACT_GRAD_CLIP_MODE") or "batch", env.get("ACT_GRAD_CLIP_BETA") or ""
    if (sites or mode != "batch" or beta_text) and not k_text:
        raise ValueError("ACT_GRAD_CLIP_SITES / _MODE / _BETA shape act_grad_clip; they need ACT_GRAD_CLIP")
    if not k_text:
        return (), "", {}
    k = float(k_text)
    if not k > 0 or sites not in ("", "blocks", "branches"):
        raise ValueError(f"ACT_GRAD_CLIP must be > 0, ACT_GRAD_CLIP_SITES blocks or branches: {k_text!r}, {sites!r}")
    if mode not in _AGC_MODE_LABELS:
        raise ValueError(f"ACT_GRAD_CLIP_MODE must be one of {tuple(_AGC_MODE_LABELS)}, got {mode!r}")
    beta = float(beta_text) if beta_text else 0.99
    if beta_text and (mode == "batch" or not 0.0 < beta < 1.0):
        raise ValueError(f"ACT_GRAD_CLIP_BETA is the ema modes' decay in (0, 1), got {beta_text!r} with mode {mode}")
    branches = sites == "branches"
    model_sets = (
        f"act_grad_clip_k={k!r}",
        *(("act_grad_clip_branches=true",) if branches else ()),
        *((f"act_grad_clip_mode={mode}",) if mode != "batch" else ()),
        *((f"act_grad_clip_ema_beta={beta!r}",) if beta_text else ()),
    )
    label = f"-agc{k:g}" + _AGC_MODE_LABELS[mode] + (f"b{beta:g}" if beta_text else "") + ("br" if branches else "")
    metrics = {"act_grad_clip_k": k, "act_grad_clip_branches": float(branches)}
    if mode != "batch":
        metrics.update(act_grad_clip_ema_batch=float(mode == "ema_batch"), act_grad_clip_ema_beta=beta)
    return model_sets, label, metrics


def ladder(args) -> None:
    """Node lad: one full ladder run (the rung's own step count unless --num-steps) of MuonH (``control``, the recipe
    unchanged), softcap radial MuonH (c = 2) or the MuonW port at (--lr-mult x the recipe's MuonH LR, --matrix-wd,
    --aux-wd). The summary goes to this arm's store, its run dir and ``LAD_INDEX`` for the node's read."""
    from experiments.grug.fast_track import belay_s7

    rung_steps = belay_s7.RUNGS[args.rung][1]
    steps = args.num_steps or rung_steps
    head_lr_mult = getattr(args, "head_lr_mult", 1.0)
    if args.variant in HLW_RUNG_VARIANTS and HLW_RUNG_VARIANTS[args.variant] != args.rung:
        raise SystemExit(f"{args.variant} carries the law c of {HLW_RUNG_VARIANTS[args.variant]}; got rung {args.rung}")
    # Another step count (an equal-wall-clock arm): the head constant follows the horizon (hlw_model_sets).
    radial_lr_mult, rho_lr_mult = getattr(args, "radial_lr_mult", 1.0), getattr(args, "rho_lr_mult", 1.0)
    r0_mult = getattr(args, "r0_mult", 1.0)
    label, extra = ladder_label(
        args.variant, args.lr_mult, args.matrix_wd, args.aux_wd, steps, head_lr_mult, getattr(args, "ball_kappa_mult", None),
        radial_lr_mult, rho_lr_mult, r0_mult, getattr(args, "psn", None),
        mc_init_mult=getattr(args, "mc_init_mult", 1.0), mc_init_law=bool(getattr(args, "mc_init_law", False)),
    )
    elr_shape, elr_head = os.environ.get("ELR_SHAPE") or None, os.environ.get("ELR_HEAD", "0")
    if elr_head not in ELR_HEAD_MODES:
        raise ValueError(f"ELR_HEAD must be one of {ELR_HEAD_MODES}, got {elr_head!r}")
    if elr_shape is not None:
        # ELR-shape ruling (2026-11-24/25): every Muon matrix's angular step follows peak * g(u) after the recipe's
        # warmup (tl-d's late matrix anneal replaced); ELR_HEAD=1 also puts the head on g(u)**head_anneal_power,
        # ELR_HEAD=g (node elrs) on g(u) itself (the shape replaces the head's whole post-warmup path too).
        if elr_shape not in ELR_SHAPE_NAMES:
            raise ValueError(f"ELR_SHAPE must be one of {ELR_SHAPE_NAMES}, got {elr_shape!r}")
        extra += (f"matrix_elr_shape={elr_shape}",) + {
            "0": (), "1": ("head_elr_shape=true",), "g": ("head_elr_shape=true", "head_elr_power=1.0")}[elr_head]
        label += f"-e{elr_shape}" + {"0": "", "1": "h", "g": "hg"}[elr_head]
    elif elr_head != "0":
        raise ValueError("ELR_HEAD needs ELR_SHAPE")
    knobs = elr_knobs_from_env()
    if any(v is not None for v in knobs.values()):
        # Node d5s: fixed-peak ELR axes on the nonsi-tld carrier (warmup %, tl-d anneal start fraction, floor).
        # Node d5t's side cell: MuonC + tl-d (muonc-tld) takes ELR_AS alone (its matrix LR's anneal start).
        side_c = args.variant in FH_SIDE_C_VARIANTS and knobs.get("wu") is None and knobs.get("fl") is None
        if (args.variant not in NONSI_TLD_VARIANTS and not side_c) or elr_shape is not None:
            raise ValueError("ELR_WU / ELR_AS / ELR_FL are node d5s's nonsi-tld knobs (ELR_AS also on muonc-tld); "
                             "not with ELR_SHAPE")
        extra, suffix = elr_knob_extras(extra, knobs, steps)
        label += suffix
    fh = fh_from_env()
    fh_match = fh_match_from_env()
    fh_q, fh_fm = fh_q_from_env()  # node fhq: a direct exponent q (ELR_FH_Q), floor re-solved (ELR_FH_FM=1)
    if fh_match and fh is None:
        raise ValueError(f"{FH_MATCH_ENV} needs ELR_FH")
    if fh_q is not None and (fh is None or fh_match):
        raise ValueError(f"{FH_Q_ENV} sets fh's exponent directly: it needs ELR_FH and not {FH_MATCH_ENV}")
    if fh is not None:
        # Node fh: front-heavy area-matched angle path (hold the peak to u_h, then a faster power decay, tl-d on top).
        # Node d5f: also with d5s's anneal start (ELR_AS) alone; ELR_FH_MATCH=own re-solves q under that start.
        extra, suffix = fh_cell_extras(args.variant, elr_shape, knobs, fh, fh_match, extra, steps, fh_q, fh_fm)
        label += suffix
    table = elt_table_from_env()
    air = air_table_from_env(steps)
    if air is not None:
        # Node air: AIR's matrix path, built for this step count, through elt's table (MuonC: the labelled side cell).
        if table is not None:
            raise ValueError(f"{AIR_ENV} builds its own table; not with {ELT_TABLE_ENV}")
        table = air
    if table is not None:
        # Node elt: an arbitrary per-update angle (and head) sequence from a table; no other ELR knob with it.
        # Node air: also MuonC + tl-d (muonc-tld, cmbc's hlwc forms) on its matrix LR path, as d5t's ELR_FH side cell.
        table_ok = args.variant in NONSI_TLD_VARIANTS or args.variant in HYB_WN_VARIANTS \
            or args.variant in FH_SIDE_C_VARIANTS
        if not table_ok or elr_shape is not None or fh is not None or any(v is not None for v in knobs.values()):
            raise ValueError(f"{ELT_TABLE_ENV} / {AIR_ENV} are the WN (nonsi-tld / hyb WN-carrier) or MuonC + tl-d "
                             "angle table; not with ELR_SHAPE, ELR_FH or d5s knobs")
        extra, suffix = elt_table_extras(extra, table, steps)
        label += suffix
    elr_alloc = os.environ.get("ELR_ALLOC") or None
    if elr_alloc is not None:
        # Node elra: each step's angle reallocated across the Muon matrices at fixed parameter-weighted mean
        # (angle_alloc.py): sig = by each matrix's signal fraction, perm = the same weights permuted (control).
        if elr_alloc not in ELR_ALLOC_MODES:
            raise ValueError(f"ELR_ALLOC must be one of {ELR_ALLOC_MODES}, got {elr_alloc!r}")
        if args.variant in ("muonw", "muonc", *LMCA_VARIANTS):
            raise ValueError("ELR_ALLOC rotates MuonH sphere steps; it is not for the MuonW/MuonC variants")
        extra += (f"angle_alloc={elr_alloc}",)
        if elr_alloc in ELR_DITHER_MODES:
            # proposer j12274: the dither stops at tl-d's anneal start, so the anneal itself is the control's.
            extra += (f"angle_alloc_stop_step={tld_start(steps)}",)
        label += f"-a{elr_alloc}"
    elr_clg, clg_source = os.environ.get("ELR_CLG") or None, None
    nsuffix = "" if steps == rung_steps else f"-n{steps}"
    if elr_clg is not None:
        # Node clg (elr_clg.py): log = hypergradient statistics only (bitwise the control); clg = the closed-loop
        # global angle multiplier; replay = another seed's clg z path (CLG_SOURCE_SEED), the information-free control.
        from experiments.belay_loop.clg import CLG_ENV_MODES, clg_label_suffix

        if elr_clg not in CLG_ENV_MODES:
            raise ValueError(f"ELR_CLG must be one of {CLG_ENV_MODES}, got {elr_clg!r}")
        if args.variant not in (*NONSI_TLD_VARIANTS, *LMCA_VARIANTS):
            raise ValueError("ELR_CLG is for the nonsi-tld WN carrier and the MuonC + tl-d bar")
        extra += (f"elr_clg={elr_clg}",)
        source_seed = os.environ.get("CLG_SOURCE_SEED")
        if elr_clg == "replay":
            if source_seed is None or int(source_seed) == args.seed:
                raise ValueError("ELR_CLG=replay needs CLG_SOURCE_SEED, a different seed's clg run")
            clg_source = f"{LAD_INDEX}-clg/clg-{args.rung}-{label}{clg_label_suffix('clg')}-s{int(source_seed)}{nsuffix}.json"
            data = read_json(clg_source)
            if data is None or data.get("mode") != "clg" or int(data.get("count", 0)) < steps:
                raise RuntimeError(f"replay source {clg_source} is missing or incomplete "
                                   f"({None if data is None else (data.get('mode'), data.get('count'))})")
            extra += (f"elr_clg_replay={clg_source}",)
        elif source_seed is not None:
            raise ValueError("CLG_SOURCE_SEED is for ELR_CLG=replay")
        label += clg_label_suffix(elr_clg, None if source_seed is None else int(source_seed))
    angle_path, apath_source = os.environ.get("ANGLE_PATH") or None, None
    if angle_path is not None:
        # Node htx (angle_path.py): log = every Muon slice's exact per-update angle (bitwise the run); replay = the
        # sphere carrier's every slice rotated to the same-seed source run's logged angle (htx.source_url).
        from experiments.belay_loop.htx import APATH_ENV_MODES, check_replay_source, source_url

        if angle_path not in APATH_ENV_MODES:
            raise ValueError(f"ANGLE_PATH must be one of {APATH_ENV_MODES}, got {angle_path!r}")
        if elr_alloc is not None or elr_clg is not None or args.variant in TREPLAY_VARIANTS:
            raise ValueError("ANGLE_PATH excludes ELR_ALLOC, ELR_CLG and the tr0 variants")
        extra += (f"angle_path={angle_path}",)
        if angle_path == "replay":
            if args.variant not in NONSI_TLD_VARIANTS:
                raise ValueError("ANGLE_PATH=replay rotates sphere steps: the nonsi-tld WN carrier only")
            apath_source = os.environ.get("APATH_SOURCE_URL") or source_url(args.seed, args.rung, steps)
            check_replay_source(apath_source, steps)
            extra += (f"angle_path_source={apath_source}",)
        label += {"log": "-aplog", "replay": "-aprep"}[angle_path]
    treplay_info = None
    if args.variant in TREPLAY_VARIANTS:
        # Node tr0: the prescribed log-temperature path from the same seed's clg control and bar (TREPLAY_SOURCE).
        from experiments.belay_loop.tr0 import build_path

        path_url = f"{LAD_INDEX}-treplay/{args.rung}-{label}-s{args.seed}{nsuffix}.json"
        treplay_info = build_path(TREPLAY_VARIANTS[args.variant], args.rung, args.seed, steps, path_url)
        extra += (f"logit_treplay_path={path_url}",)
    if getattr(args, "step_stats", False):
        # Node uhs2: the MuonC bars log the same per-slice step statistics as UH (the update is unchanged).
        if args.variant not in ("muonw", "muonc", *LMCA_VARIANTS):
            raise ValueError("--step-stats is for the MuonW/MuonC bars (UH logs them always)")
        extra += UH_STATS
    radial_cap = radial_cap_from_env(args.variant)
    if radial_cap is not None:
        # Node scr: softcap's log-radius bound c (the variant's 2.0 replaced; later --opt-set settings win).
        extra += (f"radial_muonh_cap={radial_cap!r}",)
        label += f"-c{radial_cap:g}"
    adam_mult = adam_lr_mult_from_env()
    if adam_mult != 1.0:
        # Node alr (the 2026-11-26 Adam LR fairness ruling): the Adam group's peak LR x ADAM_LR_MULT, any variant.
        extra, suffix = adam_lr_mult_extras(extra, adam_mult)
        label += suffix
    embed_mult = embed_lr_mult_from_env()
    if embed_mult is not None:
        extra, suffix = embed_lr_mult_extras(extra, embed_mult, adam_align=bool(os.environ.get(ADAM_ALIGN_ENV)))
        label += suffix
    extra, suffix = radial_pin_extras(extra)
    label += suffix
    sparrow = os.environ.get("MUON_SPARROW") or "0"
    if sparrow not in ("0", "1"):
        raise ValueError(f"MUON_SPARROW must be 0 or 1, got {sparrow!r}")
    if sparrow == "1":
        # Operator node sparrow (arXiv 2611.31513): the Sparrow direction on the MuonH groups (optimizer.muon_sparrow).
        extra, label = (*extra, "muon_sparrow=true"), label + "-sparrow"
    extra, suffix = sparrow_scope_extras(extra, sparrow == "1")
    label += suffix
    extra, suffix, direction_metrics = direction_extras(extra)
    label += suffix
    _, suffix, agc_metrics = act_grad_clip_env()  # the model sets themselves go in recipe_args
    label += suffix
    direction_metrics = {**direction_metrics, **agc_metrics}
    extra, suffix = adam_align_extras(extra)
    label += suffix
    extra, suffix = norm_replay_extras(extra)
    label += suffix
    extra, suffix = kls_extras(extra)
    label += suffix
    extra, suffix = okls_extras(extra)
    label += suffix
    tag = f"{args.rung}-{label}-s{args.seed}" + nsuffix
    grad_accum = getattr(args, "grad_accum", None)
    if getattr(args, "stop_after", None) is not None:
        return ladder_smoke(args, label, extra, steps, rung_steps, tag)
    # Node l16: a copy on another layout (--grad-accum 1 over a 4-tray GB200 gang) keeps the tag, so the first copy
    # to finish takes the index entry; --twin stops it when another copy got there first.
    summary = train_child(
        args.variant, args.seed, steps, tag, 0.0, 1.0, rung=args.rung, extra_opt=extra, watch_twin=args.twin,
        grad_accum=grad_accum, max_step_s=getattr(args, "max_step_s", None),
    )  # fmt: skip
    summary = {**summary, "label": label, "loop_run_id": os.environ.get("LOOP_RUN_ID"), "rung_steps": rung_steps,
               "store_dir": f"{store()}/{tag}"}  # node lbx: where the read finds this run's checkpoints
    if treplay_info is not None:
        summary["treplay"] = treplay_info
    if angle_path is not None:
        summary["angle_path"] = angle_path
        summary["angle_path_source"] = apath_source
    index_url = f"{LAD_INDEX}/{tag}.json"
    try:
        # Node lwh: the first copy (H100 or GB200) to finish counts; a later copy goes beside the index, not over it.
        first = read_json(index_url)
        if first is not None and first.get("loop_run_id") != summary["loop_run_id"]:
            index_url = f"{LAD_INDEX}-later-copies/{tag}-{summary['loop_run_id']}.json"
            log(f"index entry already written by {first.get('loop_run_id')} (first copy counts)")
        write_json(index_url, summary)
        log(f"index: {index_url}")
    except Exception as exc:  # noqa: BLE001
        log(f"could not write the lad index entry: {exc!r}")
    metrics = {
        "paloma_macro_loss": summary["paloma_macro_loss"],
        "validation_loss": summary["paloma_macro_loss"],
        "paloma_macro_bpb": summary["paloma_macro_bpb"],
        "step_time_s": summary["step_time_s"],
        "tokens_per_second": summary["tokens_per_second"],
        "train_loss_final": summary["train_loss_final"],
        "train_loss_last50": summary["train_loss_last50"],
        "steps": steps,
        "seed": args.seed,
        "hardware_h100": float(summary["hardware"] == "H100"),
        "resumed": float(bool(summary.get("resumed"))),
    }
    if steps == BASELINE_STEPS and args.rung == "d512":
        metrics["diff_vs_belay_baseline"] = summary["paloma_macro_loss"] - BASELINE_PALOMA_MACRO
    if args.variant in ("muonw", "muonc", *LMCA_VARIANTS, *UH_VARIANTS):
        metrics.update(lr_mult=args.lr_mult, matrix_wd=args.matrix_wd, aux_wd=args.aux_wd, head_lr_mult=head_lr_mult)
        # Node mci: the Muon matrices' starting size (1 / 0 at the defaults).
        metrics.update(mc_init_mult=float(getattr(args, "mc_init_mult", 1.0)),
                       mc_init_law=float(bool(getattr(args, "mc_init_law", False))))
    metrics["adam_lr_mult"] = adam_mult  # node alr
    metrics["radial_muonh_cap"] = float(radial_cap if radial_cap is not None
                                        else 2.0 if "radial_muonh=softcap" in VARIANTS[args.variant][0] else 0.0)
    metrics["logit_mult"] = float(next((float(m.split("=", 1)[1]) for m in hlw_model_sets(args.variant, steps)
                                        if m.startswith("logit_mult=")), 1.0))  # node scr: hlw constant logged
    metrics.update(direction_metrics)  # operator-optimizer directions
    metrics["embed_lr_mult"] = 1.0 if embed_mult is None else embed_mult  # proposer j13431
    metrics["first_copy_in_index"] = float(index_url == f"{LAD_INDEX}/{tag}.json")
    metrics.update(elr_shape_metrics(elr_shape, elr_head, steps))
    side_c_path = args.variant in FH_SIDE_C_VARIANTS and (fh is not None or knobs.get("as") is not None)
    if (args.variant in NONSI_TLD_VARIANTS or side_c_path) and elr_shape is None and table is None:
        # node d5s: the realized angle and head path (control too); node d5f: fh with ELR_AS, q matched per ELR_FH_MATCH
        metrics.update(elr_knob_metrics(knobs, steps, fh, fh_match, fh_q, fh_fm))
    if table is not None:
        metrics.update(elt_table_metrics(table, steps))
    if head_lr_mult != 1.0:
        metrics.update(lwh_diffs(args.rung, args.seed, summary))
    metrics["grad_accum_microbatches"] = summary.get("grad_accum_microbatches") or 1
    if args.variant in TLD_VARIANTS:
        metrics["matrix_anneal_start"] = tld_start(steps)
        metrics["matrix_anneal_start_fraction"] = tld_start(steps) / steps
        # The same-rung, same-seed references other nodes' arms left in the index, when they have finished; the
        # node's read (``ltd-read``) waits for any that are missing and reports every rung.
        for ref, ref_label in (("softcap", "softcap"), ("muonh", "control"), ("muonw", "muonw-m1-w0.05-a0.05")):
            try:
                other = read_json(f"{LAD_INDEX}/{args.rung}-{ref_label}-s{args.seed}.json")
            except Exception as exc:  # noqa: BLE001
                log(f"reference {ref_label} unreadable now: {exc!r}")
                other = None
            if other and other.get("num_steps") == other.get("rung_steps") == steps:
                name = "tld" if args.variant == "tld" else "tldp1"
                metrics[f"paloma_macro_loss_diff_{name}_vs_{ref}"] = summary["paloma_macro_loss"] - other["paloma_macro_loss"]
                metrics[f"{ref}_reference_paloma_macro_loss"] = other["paloma_macro_loss"]
    if args.variant in LMCA_VARIANTS:
        metrics["matrix_anneal_start"] = tld_start(steps)
        metrics["matrix_anneal_start_fraction"] = tld_start(steps) / steps
        # Node lmca's references, when they have finished (the node's read, ``lmca-read``, waits for any missing):
        # tl-d (the prediction lmcap1: tl-d minus this run), lad4's default MuonC at the same lambda, MuonW, MuonH,
        # softcap.
        refs = (("tld", "tld"), ("muonc", f"muonc-m{args.lr_mult:g}-w{args.matrix_wd:g}-a{args.aux_wd:g}"),
                ("muonw", "muonw-m1-w0.05-a0.05"), ("muonh", "control"), ("softcap", "softcap"))  # fmt: skip
        mine = summary["paloma_macro_loss"]
        for ref, ref_label in refs:
            try:
                other = read_json(f"{LAD_INDEX}/{args.rung}-{ref_label}-s{args.seed}.json")
            except Exception as exc:  # noqa: BLE001
                log(f"reference {ref_label} unreadable now: {exc!r}")
                other = None
            if not (other and other.get("num_steps") == other.get("rung_steps") == steps):
                log(f"reference {ref_label} not finished yet; the node's read reports it")
                continue
            metrics[f"{ref}_reference_paloma_macro_loss"] = other["paloma_macro_loss"]
            if ref == "tld":
                metrics["paloma_macro_loss_diff_tld_minus_muonc_anneal"] = other["paloma_macro_loss"] - mine
            else:
                metrics[f"paloma_macro_loss_diff_muonc_anneal_vs_{ref}"] = mine - other["paloma_macro_loss"]
    if args.variant in LAWBALL_VARIANTS:
        opt = summary.get("optimizer") or {}
        metrics["matrix_anneal_start"] = tld_start(steps)
        metrics["matrix_anneal_start_fraction"] = tld_start(steps) / steps
        for key in ("ball_kappa_mult", "law_ball_kappa", "law_ball_kappa_star", "ball_lr_mult", "learning_rate"):
            if opt.get(key) is not None:
                metrics[f"lawball_{key}"] = opt[key]
        # Node lbt's references in this arm's LAD_INDEX, when finished (the node's read, ``lbt-read``, is complete):
        # the same-commit MuonC + tl-d's anneals (the pre-registered control) and tl-d.
        mine = summary["paloma_macro_loss"]
        for ref, ref_label in (("muonc_tld", f"muonc-tld-m1-w0.1-a0.05"), ("tld", "tld")):
            try:
                other = read_json(f"{LAD_INDEX}/{args.rung}-{ref_label}-s{args.seed}.json")
            except Exception as exc:  # noqa: BLE001
                log(f"reference {ref_label} unreadable now: {exc!r}")
                other = None
            if other and other.get("num_steps") == other.get("rung_steps") == steps:
                metrics[f"{ref}_reference_paloma_macro_loss"] = other["paloma_macro_loss"]
                metrics[f"paloma_macro_loss_diff_{label.replace('-', '_')}_vs_{ref}"] = mine - other["paloma_macro_loss"]
    if args.variant in NONSI_TLD_VARIANTS:
        metrics.update(radial_lr_mult=radial_lr_mult, rho_lr_mult=rho_lr_mult, r0_mult=r0_mult)
        start = knob_anneal_start(knobs, steps)  # node d5s's ELR_AS; tld_start(steps) when off
        metrics["matrix_anneal_start"] = start
        metrics["matrix_anneal_start_fraction"] = start / steps
        # Frozen-bar comparisons use the registered ledger pair in the node read.
    state = radius_state(summary)
    state.update(hidden_state(summary))
    if (summary.get("lgs_series") or args.variant in ("nonsi-tld-lgs", "nonsi-tld-lawhead", *LGT_VARIANTS)
            or args.variant in (*LGD_NONSI.values(), *LGD_MUONC.values())):  # fmt: skip
        # Node lgs: the logit multiplier and the effective logit scale (c x |W_head| x |g|), start, mid and end.
        from experiments.belay_loop.lgs import scale_report

        lgs_metrics = scale_report(summary)
        metrics.update(lgs_metrics)
        state.update({k: v for k, v in lgs_metrics.items() if k.startswith(("effective_logit", "log_effective"))})
        metrics["train_minus_paloma"] = summary["train_loss_last50"] - summary["paloma_macro_loss"]
    if summary.get("param_norms_last"):
        # Node psn: this run's per-slice norms against the r0 table (start and end), on the table's slices.
        from experiments.belay_loop.psn import table_comparison

        psn_metrics, psn_state = table_comparison(summary)
        metrics.update(psn_metrics)
        state.update(psn_state)
        metrics["psn_cell"] = {"learned": 1.0, "frozen": 2.0}.get(getattr(args, "psn", None) or "", 0.0)
    if args.variant in HYB_VARIANTS:
        metrics["matrix_anneal_start"] = tld_start(steps)
        metrics["matrix_anneal_start_fraction"] = tld_start(steps) / steps
        metrics.update(hyb_cell=HYB_CELL_IDS[args.variant], lr_mult=args.lr_mult,
                       matrix_wd=args.matrix_wd, aux_wd=args.aux_wd, r0_mult=r0_mult,
                       mc_init_mult=float(getattr(args, "mc_init_mult", 1.0)))  # fmt: skip
    if args.variant in UH_TLD_VARIANTS or args.variant == "muonh-tld":
        metrics["matrix_anneal_start"] = tld_start(steps)
        metrics["matrix_anneal_start_fraction"] = tld_start(steps) / steps
    if getattr(args, "step_stats", False) or args.variant in UH_VARIANTS:
        # Node uhs2: the logged per-slice step statistics (median over slices) at the 10/30/50/79/100% reads.
        for frac, row in ((summary.get("hidden_series") or {}).get("marks") or {}).items():
            for key, value in row.items():
                if key.startswith("muonstep/"):
                    state[f"{key.replace('/', '_')}_at_{frac}"] = value
    if (args.variant in TLD_VARIANTS or args.variant in LMCA_VARIANTS or args.variant in LAWBALL_VARIANTS
            or args.variant in NONSI_TLD_VARIANTS or args.variant in UH_TLD_VARIANTS
            or args.variant == "muonh-tld" or args.variant in HYB_VARIANTS):  # fmt: skip
        metrics.update(tld_schedule_report(args.rung, args.variant, args.seed, steps))
    if elr_clg is not None:
        # Node clg: the controller's history from this run's keep/ copy: gate statistic, z path, angle area.
        from experiments.belay_loop.clg import clg_metrics

        history = None
        try:
            history = read_json(f"{store()}/keep/clg-{tag}.json")
        except Exception as exc:  # noqa: BLE001
            log(f"clg history unreadable: {exc!r}")
        clg_m, clg_s = clg_metrics(history, steps)
        metrics.update(clg_m)
        state.update(clg_s)
        if clg_source is not None:
            metrics["clg_source_seed"] = float(os.environ["CLG_SOURCE_SEED"])
            summary["clg_source"] = clg_source
    if treplay_info is not None or os.environ.get("KEEP_TRAIN_LOSS") == "1":
        # Node tr0: the realized E path against the bar's, the path's own marks, train loss at the u marks.
        from experiments.belay_loop.tr0 import run_report

        tr_m, tr_s = run_report(summary)
        metrics.update(tr_m)
        state.update(tr_s)
    if angle_path is not None:
        # Node htx: the angle path's completeness, the replay's match to its source, and the logger against the
        # independent every-10-step measurement from the parameters (angle_log).
        from experiments.belay_loop.htx import run_report as htx_report

        ap_m, ap_s = htx_report(tag, angle_path, apath_source, steps)
        metrics.update(ap_m)
        state.update(ap_s)
    # node psn: the per-slice norm dicts stay in the store's summary and the index entry, not in result.json
    small = {k: v for k, v in summary.items() if not k.startswith(("param_norms", "lgs_series", "train_loss_by_step"))}
    write_result(metrics, state, summary["tracking_url"], {"runs": {label: small}, "rung": args.rung, "tag": tag})


def ladder_entry(args) -> None:
    """``ladder``, or node clg's chained pair: with ``--clg-then-replay-seed Y`` (and ELR_CLG=clg), the clg cell of
    ``--seed X`` and then the replay cell of seed Y on X's z path, one after the other on this host (the replay needs
    X's finished history, and the chain holds no accelerator idle). A rerun skips a finished cell (its store summary).
    result.json carries both cells' metrics (``clg_`` / ``perm_`` prefixes) and the clg cell's loss as the arm's."""
    if getattr(args, "htx_chain", False):
        from experiments.belay_loop.htx import chain

        return chain(args)
    then = getattr(args, "clg_then_replay_seed", None)
    if then is None:
        return ladder(args)
    if os.environ.get("ELR_CLG") != "clg" or then == args.seed:
        raise ValueError("--clg-then-replay-seed needs ELR_CLG=clg and a different seed")
    results = {}
    for cell, seed, env in (("clg", args.seed, {"ELR_CLG": "clg"}),
                            ("perm", then, {"ELR_CLG": "replay", "CLG_SOURCE_SEED": str(args.seed)})):  # fmt: skip
        os.environ.update(env)
        if cell == "clg":
            os.environ.pop("CLG_SOURCE_SEED", None)
        ladder(dataclasses.replace(args, seed=seed) if dataclasses.is_dataclass(args) else
               argparse.Namespace(**{**vars(args), "seed": seed}))  # fmt: skip
        results[cell] = json.loads((run_dir() / "result.json").read_text())
        (run_dir() / f"result-{cell}.json").write_text(json.dumps(results[cell], indent=1, sort_keys=True))
        progress(0.5 if cell == "clg" else 1.0, cell=cell, seed=seed,
                 validation_loss=results[cell]["metrics"].get("validation_loss"))
    metrics = {f"{cell}_{k}": v for cell, r in results.items() for k, v in r["metrics"].items()}
    state = {f"{cell}_{k}": v for cell, r in results.items() for k, v in r["state"].items()}
    metrics["validation_loss"] = results["clg"]["metrics"]["validation_loss"]
    metrics["perm_validation_loss"] = results["perm"]["metrics"]["validation_loss"]
    extra = {"cells": {cell: {"tag": r.get("tag"), "tracking_url": r.get("tracking_url")} for cell, r in results.items()},
             "rung": args.rung}
    write_result(metrics, state, results["clg"]["tracking_url"], extra)


SMOKE_INDEX = f"{LAD_INDEX}-l16-smoke"
SMOKE_REF_WAIT_S = 3 * 3600
SMOKE_COMPARE_STEPS = 50


def ladder_smoke(args, label: str, extra: tuple[str, ...], steps: int, rung_steps: int, tag: str) -> None:
    """Node l16's smoke: the ladder run's own config and schedule (``steps`` sizes it), stopped after
    ``--stop-after`` steps with no eval or checkpoints, on this arm's layout. Its per-step train loss and step times
    go to ``SMOKE_INDEX/<tag>-smoke<N>-a<accum>.json``. With ``--smoke-reference-accum``, it waits for the smoke of
    that layout (the same command on one tray) and reports the largest train-loss difference over steps
    0-``SMOKE_COMPARE_STEPS`` and the pass rule: loss within ``--smoke-max-diff`` and median s/step within
    ``--smoke-max-step-s``."""
    default_accum = 4 if args.rung == "d1280" else 1
    accum = args.grad_accum if args.grad_accum is not None else default_accum
    stag = f"{tag}-smoke{args.stop_after}-a{accum}{hardware_suffix()}"
    summary = train_child(
        args.variant, args.seed, steps, stag, 0.0, 1.0, rung=args.rung, extra_opt=extra,
        grad_accum=args.grad_accum, stop_after=args.stop_after, smoke_eval=getattr(args, "smoke_eval", False),
    )  # fmt: skip
    summary = {**summary, "label": label, "loop_run_id": os.environ.get("LOOP_RUN_ID"), "rung_steps": rung_steps}
    write_json(f"{SMOKE_INDEX}/{stag}.json", summary)
    log(f"smoke index: {SMOKE_INDEX}/{stag}.json")
    losses = {int(k): v for k, v in summary["train_loss_by_step"].items()}
    metrics = {
        "step_time_s": summary["step_time_s"],
        "step_time_mean_s": summary["step_time_mean_s"],
        "tokens_per_second": summary["tokens_per_second"],
        "grad_accum_microbatches": summary["grad_accum_microbatches"],
        "gpus_total": summary["gpus_total"],
        "num_tasks": summary["num_tasks"],
        "per_device_microbatch": summary["per_device_microbatch"],
        "steps_trained": max(losses) + 1 if losses else 0,
        f"train_loss_step{SMOKE_COMPARE_STEPS}": losses.get(SMOKE_COMPARE_STEPS),
        "seed": args.seed,
        "projected_full_run_h": summary["step_time_s"] * rung_steps / 3600,
        "projected_run_h_at_steps": summary["step_time_s"] * steps / 3600,
        "paloma_macro_loss_at_stop": summary.get("paloma_macro_loss"),
        "hardware_tpu": float(is_tpu(summary.get("hardware") or "")),
    }
    tr0_ok = True
    if args.variant in TREPLAY_VARIANTS:
        # Node tr0: the prescribed s / E followed at every logged step of the smoke.
        from experiments.belay_loop.tr0 import smoke_report

        tr0_m, tr0_ok = smoke_report(summary, extra, TREPLAY_VARIANTS[args.variant])
        metrics.update(tr0_m)
        log(f"tr0 smoke: {tr0_m}")
    if args.smoke_reference_accum is not None:
        ref_tag = f"{tag}-smoke{args.stop_after}-a{args.smoke_reference_accum}{args.smoke_reference_hw}"
        ref_url = f"{SMOKE_INDEX}/{ref_tag}.json"
        deadline = time.time() + SMOKE_REF_WAIT_S
        ref = None
        while ref is None:
            try:
                ref = read_json(ref_url)
            except Exception as exc:  # noqa: BLE001
                log(f"reference {ref_url} unreadable now: {exc!r}")
            if ref is None:
                if time.time() > deadline:
                    break
                log(f"waiting for the reference smoke {ref_url}")
                time.sleep(60)
        if ref is None:
            raise RuntimeError(f"the reference smoke {ref_url} did not finish within {SMOKE_REF_WAIT_S}s")
        ref_losses = {int(k): v for k, v in ref["train_loss_by_step"].items()}
        common = sorted(s for s in losses if s in ref_losses and s <= SMOKE_COMPARE_STEPS)
        if len(common) < SMOKE_COMPARE_STEPS // 2:
            raise RuntimeError(f"only {len(common)} common logged steps with the reference")
        diffs = [losses[s] - ref_losses[s] for s in common]
        max_diff = max(abs(d) for d in diffs)
        metrics.update(
            train_loss_max_abs_diff_vs_reference=max_diff,
            train_loss_mean_diff_vs_reference=statistics.fmean(diffs),
            train_loss_diff_step50=diffs[-1] if common[-1] == SMOKE_COMPARE_STEPS else None,
            compared_steps=len(common),
            reference_step_time_s=ref["step_time_s"],
            speedup_vs_reference=ref["step_time_s"] / summary["step_time_s"],
            smoke_pass=float(max_diff <= args.smoke_max_diff and summary["step_time_s"] <= args.smoke_max_step_s),
        )
        log(f"smoke vs {ref_tag}: max |dloss| {max_diff:.4f} over {len(common)} steps, "
            f"{summary['step_time_s']:.3f} vs {ref['step_time_s']:.3f} s/step, pass={metrics['smoke_pass']}")  # fmt: skip
    state = {"tokens_per_second": summary["tokens_per_second"], "validation_loss": None}
    if os.environ.get("STO") == "1":
        # Node sto: c-bar (update_cos.py) by schedule bin, the loss-spike count and the losses at the stop (sto.py).
        from experiments.belay_loop.sto import arm_report

        sto_m, sto_s = arm_report(summary, steps)
        metrics.update(sto_m)
        state.update(sto_s)
        log(f"sto: {sto_m}")
    if args.variant in LAWBALL_VARIANTS:
        # Node bsb: the ball's logged caps and occupancy at the smoke's hidden-norm reads (step 0 and every 100).
        final = (summary.get("hidden_series") or {}).get("final") or {}
        for key, value in final.items():
            if key.startswith("lawball/") and key.count("/") == 1:
                metrics[key.replace("/", "_")] = value
        state.update({k: v for k, v in final.items() if k.startswith(("lawball/", "hidden/"))})
        if not any(k.startswith("lawball/") for k in final):
            raise RuntimeError("lawball smoke: no lawball/ rows were logged (the cap check needs them)")
    write_result(metrics, state, summary["tracking_url"], {"runs": {label: summary}, "rung": args.rung, "tag": stag})
    if not tr0_ok:
        raise SystemExit("tr0 smoke: the run did not follow its prescribed path (tr0_smoke_max_abs_err)")


def tld_schedule_report(rung: str, variant: str, seed: int, steps: int) -> dict:
    """Node ltd2 (revision 241): the realized schedule numbers of this rung's tl-d run, from the optimizer's own
    schedules, computed after training in a CPU-only child so it cannot touch the GPUs or the result's training path.
    A failure here only drops these metrics."""
    out = run_dir() / "tld-schedule.json"
    command = [sys.executable, "-m", "experiments.belay_loop.speedrun_arm", "tld-stats", "--rung", rung,
               "--variant", variant, "--seed", str(seed), "--num-steps", str(steps)]  # fmt: skip
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""}
    try:
        subprocess.run(command, env=env, check=True, timeout=1800)
        report = json.loads(out.read_text())
        log(f"tl-d schedule report: {report}")
        return report
    except Exception as exc:  # noqa: BLE001
        log(f"tl-d schedule report failed (training result unaffected): {exc!r}")
        return {}


def tld_stats(args) -> None:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from experiments.grug.fast_track.optimizer import power_anneal_schedule

    os.environ.setdefault("MARIN_PREFIX", DATA_PREFIX)
    steps = args.num_steps
    label, extra = ladder_label(args.variant, 1, 0.1, 0.1, steps)
    if args.variant in LAWBALL_VARIANTS:  # the schedules do not depend on the cap
        extra = tuple(e for e in extra if not e.startswith("ball_kappa_mult="))
    config, _ = build_config(
        args.variant, args.seed, steps, f"stats-{args.rung}-{label}", f"{store()}/stats/{args.rung}/{label}", args.rung, extra
    )
    opt = config.optimizer
    lr = opt.muonh_schedule(steps)
    peak = float(opt.learning_rate)
    start = int(opt.matrix_anneal_start)
    head = power_anneal_schedule(lr, peak, opt.head_anneal_power)
    angle = power_anneal_schedule(lr, peak, opt.matrix_anneal_power, start, opt.matrix_anneal_continuous)
    ts = jnp.arange(steps)

    def evaluate(fn):
        try:
            return np.asarray(jax.jit(jax.vmap(fn))(ts), dtype=np.float64)
        except Exception as exc:  # noqa: BLE001
            log(f"vectorized schedule failed ({exc!r}); evaluating step by step")
            return np.array([float(fn(t)) for t in range(steps)], dtype=np.float64)

    lr_v, head_v, angle_v = evaluate(lr), evaluate(head), evaluate(angle)
    s = lr_v / peak
    factor = np.where(lr_v > 0, angle_v / np.where(lr_v > 0, lr_v, 1.0), 1.0)
    report = {
        "tld_mean_s": float(s.mean()),
        "tld_mean_head_multiplier": float((head_v / peak).mean()),
        "tld_mean_head_multiplier_vs_softcap": float((head_v / np.where(lr_v > 0, lr_v, 1.0))[lr_v > 0].mean()),
        "tld_s_at_anneal_start": float(s[start]),
        "tld_mean_matrix_factor": float(factor.mean()),
        "tld_matrix_factor_final": float(factor[-1]),
        "tld_s_final": float(s[-1]),
        "tld_kma_linear_mean_s_reference": 0.53,
        "tld_muonh_decay_power": float(opt.muonh_decay_power),
    }
    (run_dir() / "tld-schedule.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    print(json.dumps(report, indent=1, sort_keys=True))


# optimizer.ELR_SHAPES / AIR_TAU, kept here so the arm's parent imports no JAX before train_child (test_elr_shape).
ELR_SHAPE_NAMES = ("msqrt", "pow0.4", "air", "wsd0.2", "wsd0.5", "air8", "hold1t", "pwl", "fa1.3", "ld3.4", "flat0.03",
                   "flat0.3", "d2z")
FLAT_SHAPES = {"flat0.03": 0.03, "flat0.3": 0.3}  # optimizer.FLAT_SHAPES (j12414)
FLAT_AREA, FLAT_U2, FLAT_Q = 0.43357, 5500 / 6930, 2.0
MATCHED_AREA_SHAPES = {"fa1.3": (1.0, 1.3), "ld3.4": (2.0, 3.4)}  # optimizer.MATCHED_AREA_SHAPES (j12241)
PWL_U_B, PWL_V_B = 0.318, 0.008 / 0.030
HOLD1T_U0, HOLD1T_K = TLD_START_FRACTION, 19.0
D2Z_DECAY_POWER = 0.7  # the recipe's MuonH power decay (muonh_decay_power), floor 0 instead of min_lr_ratio
AIR_TAU = 1.41496
AIR8_TAU = 0.125
ELR_ALLOC_MODES = ("sig", "perm", "one", "dstep", "dblock", "dstep25", "dblock25", "sigb", "permb")
ELR_DITHER_MODES = ("dstep", "dblock", "dstep25", "dblock25")
"""Node elra: angle_alloc.ALLOC_MODES, kept here so the arm's parent imports no JAX (test_angle_alloc checks)."""
ELR_HEAD_MODES = ("0", "1", "g")
"""ELR_HEAD: 0 the head keeps tl-d's path; 1 the head on g(u)**2 (tl-d's head power on the shape); g on g(u)."""


def elr_shape_metrics(shape: str | None, head: str | bool, steps: int) -> dict:
    """ELR-shape cells: the matrix angular-step path relative to its peak (pure Python, no JAX in the parent).
    elr_shape_applied is 1 on a shape cell and 0 otherwise; the means are over every update of the run. ``head`` is
    ELR_HEAD ("0", "1" = g**2, "g" = g; a bool means "1"/"0"); on a head-shaped cell the head's path is reported too."""
    head = {True: "1", False: "0"}.get(head, head) if isinstance(head, bool) else head
    if shape is None:
        return {"elr_shape_applied": 0.0, "elr_head_shape": 0.0}
    warm = max(int(0.01 * steps), 1)  # the recipe's 1% linear warmup (levanter _convert_frac_or_steps: int)

    def g(u: float) -> float:
        if shape == "msqrt":
            return 1.0 - u**0.5
        if shape == "pow0.4":
            return 1.0 - u**0.4
        if shape.startswith("wsd"):
            r = float(shape.removeprefix("wsd"))
            return (1.0 - min(max((u - 1.0 + r) / r, 0.0), 1.0)) ** 1.5
        if shape == "hold1t":
            return 1.0 / (1.0 + HOLD1T_K * min(max((u - HOLD1T_U0) / (1.0 - HOLD1T_U0), 0.0), 1.0))
        if shape == "pwl":
            return 1.0 - (1.0 - PWL_V_B) * u / PWL_U_B if u <= PWL_U_B else PWL_V_B * (1.0 - u) / (1.0 - PWL_U_B)
        if shape in MATCHED_AREA_SHAPES:
            a, b = MATCHED_AREA_SHAPES[shape]
            return max(1.0 - u**a, 0.0) ** b
        if shape in FLAT_SHAPES:
            u1 = FLAT_SHAPES[shape]
            c = (FLAT_AREA - u1 / 2) / (u1 / 2 + (FLAT_U2 - u1) + (1 - FLAT_U2) / (FLAT_Q + 1))
            if u <= u1:
                return 1.0 - (1.0 - c) * u / u1
            return c if u <= FLAT_U2 else c * (1.0 - (u - FLAT_U2) / (1.0 - FLAT_U2)) ** FLAT_Q
        if shape == "d2z":
            return 1.0 - u**D2Z_DECAY_POWER  # the zero-floor base s0; tl-d's anneals act on it below
        tau = AIR8_TAU if shape == "air8" else AIR_TAU
        end = (1.0 + 1.0 / tau) ** -0.5
        return ((1.0 + u / tau) ** -0.5 - end) / (1.0 - end)

    def at(t: int) -> float:
        return t / warm if t < warm else max(g(min(max((t - warm) / max(steps - warm, 1), 0.0), 1.0)), 0.0)

    base = [at(t) for t in range(steps)]
    path = base
    if shape == "d2z":
        # Node elrw: tl-d's continuous s^2 matrix anneal from tld_start on the zero-floor base; the head is s0**2.
        start = tld_start(steps)
        path = [b if t < start else b * (b / base[start]) for t, b in enumerate(base)]
    out = {
        "elr_shape_applied": 1.0,
        "elr_head_shape": float(head != "0"),
        "elr_matrix_mean_factor": sum(path) / steps,
        "elr_matrix_factor_mid": at(steps // 2),
        "elr_matrix_factor_at_0.8": at(int(0.8 * steps)),
        "elr_matrix_factor_final": path[-1],
    }
    if head != "0":
        power = 2.0 if head == "1" else 1.0
        out["elr_head_power"] = power
        out["elr_head_mean_factor"] = sum(p**power for p in (base if shape == "d2z" else path)) / steps
    return out


ELR_KNOB_ENV = {"wu": "ELR_WU", "as": "ELR_AS", "fl": "ELR_FL"}
"""Node d5s (ruling 2026-11-25, step 1): fixed-peak ELR axes on nonsi-tld. ELR_WU = warmup in percent of the run
(recipe 1), ELR_AS = tl-d's late matrix anneal start as a fraction of the run (recipe TLD_START_FRACTION), ELR_FL =
the floor of the angle/head base path as a fraction of peak (recipe 0.05). Unset: the recipe, bitwise."""
RECIPE_WARMUP, RECIPE_FLOOR, RECIPE_DECAY_POWER = 0.01, 0.05, 0.7


def elr_knobs_from_env(env=None) -> dict:
    env = os.environ if env is None else env
    out = {}
    for key, name in ELR_KNOB_ENV.items():
        raw = env.get(name) or None
        out[key] = None if raw is None else float(raw)
    if out["wu"] is not None and not 0.0 < out["wu"] < 100.0:
        raise ValueError(f"ELR_WU is a warmup percentage in (0, 100), got {out['wu']}")
    if out["as"] is not None and not 0.0 < out["as"] < 1.0:
        raise ValueError(f"ELR_AS is an anneal-start fraction in (0, 1), got {out['as']}")
    if out["fl"] is not None and not 0.0 <= out["fl"] < 1.0:
        raise ValueError(f"ELR_FL is a floor fraction in [0, 1), got {out['fl']}")
    return out


def knob_anneal_start(knobs: dict, steps: int) -> int:
    """tl-d's matrix anneal start: round(ELR_AS x steps), or tld_start(steps) when ELR_AS is unset."""
    return tld_start(steps) if knobs.get("as") is None else int(round(knobs["as"] * steps))


def elr_knob_extras(extra: tuple[str, ...], knobs: dict, steps: int) -> tuple[tuple[str, ...], str]:
    """The --opt-set extras and label suffix of a d5s cell: matrix_anneal_start replaced for ELR_AS, elr_warmup /
    elr_floor added for ELR_WU / ELR_FL. Each axis adds its own suffix (-wu<pct>, -as<f>, -fl<f>)."""
    suffix = ""
    if knobs.get("wu") is not None:
        extra += (f"elr_warmup={knobs['wu'] / 100.0!r}",)
        suffix += f"-wu{knobs['wu']:g}"
    if knobs.get("as") is not None:
        starts = [x for x in extra if x.startswith("matrix_anneal_start=")]
        if len(starts) != 1:
            raise ValueError(f"ELR_AS needs exactly one matrix_anneal_start extra, got {starts}")
        extra = tuple(f"matrix_anneal_start={knob_anneal_start(knobs, steps)}" if x in starts else x for x in extra)
        suffix += f"-as{knobs['as']:g}"
    if knobs.get("fl") is not None:
        extra += (f"elr_floor={knobs['fl']!r}",)
        suffix += f"-fl{knobs['fl']:g}"
    return extra, suffix


FH_ENV = "ELR_FH"
"""Node fh: the hold fraction u_h of the front-heavy angle path (post-warmup progress). Unset: the recipe, bitwise."""
FH_AREA = 0.43357  # the recipe's mean post-warmup annealed angle (optimizer.AIR_TAU's docstring)


def fh_from_env(env=None) -> float | None:
    env = os.environ if env is None else env
    raw = env.get(FH_ENV) or None
    if raw is None:
        return None
    hold = float(raw)
    if not 0.0 < hold < 0.79:
        raise ValueError(f"ELR_FH is a hold fraction in (0, 0.79), got {hold}")
    return hold


def elr_knob_paths(knobs: dict, steps: int, fh: tuple[float, float] | None = None) -> dict:
    """Pure-Python mirror of ``annealed_schedules`` for nonsi-tld with d5s's knobs: per update t < steps, the matrix
    angle and the head step relative to peak, and the log-radius rate (the recipe's base, unchanged). ``fh`` =
    (u_h, q), node fh: the angle alone on the hold-then-power base (optimizer ``_hold_power_schedule``); node fhq:
    (u_h, q, floor) puts that base on its own floor (optimizer ``elr_hold_floor``)."""
    wu = RECIPE_WARMUP if knobs.get("wu") is None else knobs["wu"] / 100.0
    floor = RECIPE_FLOOR if knobs.get("fl") is None else knobs["fl"]

    def base_at(t: int, warm: int, fl: float, hold: float = 0.0, power: float = RECIPE_DECAY_POWER) -> float:
        if t < warm:
            return t / max(warm, 1)
        u = min(max((t - warm) / max(steps - warm, 1), 0.0), 1.0)
        x = min(max((u - hold) / (1.0 - hold), 0.0), 1.0)
        return fl + (1.0 - fl) * (1.0 - x**power)

    warm = int(wu * steps)  # levanter _convert_frac_or_steps: int(fraction x steps)
    start = knob_anneal_start(knobs, steps)
    base = [base_at(t, warm, floor) for t in range(steps)]
    head = [b * b for b in base]
    if fh is not None:
        fh_floor = floor if len(fh) == 2 else fh[2]
        base = [base_at(t, warm, fh_floor, fh[0], fh[1]) for t in range(steps)]
        b0 = base_at(start, warm, fh_floor, fh[0], fh[1])
    else:
        b0 = base_at(start, warm, floor)
    angle = [b if t < start else b * (b / b0) for t, b in enumerate(base)]
    radius = [base_at(t, int(RECIPE_WARMUP * steps), RECIPE_FLOOR) for t in range(steps)]
    return {"angle": angle, "head": head, "radius": radius, "warmup_steps": warm, "start": start, "floor": floor}


def post_warmup_mean(path: list[float], warm: int) -> float:
    return sum(path[warm:]) / max(len(path) - warm, 1)


def fh_power(hold: float, steps: int, knobs: dict | None = None) -> float:
    """Node fh: the exponent q of the front-heavy path with hold ``hold`` whose annealed angle has the recipe
    control's own area (post-warmup mean over this run's updates; equal warmups, so also the whole-run mean).
    Bisection on q (the area rises with q); |area - control area| < 1e-7. ``knobs`` (node d5f, ELR_FH_MATCH=own):
    the candidate path takes d5s's anneal start from them (ELR_AS) while the target stays the recipe control's area;
    None is node fh's own q (the recipe's anneal start), bitwise as before."""
    ctrl = elr_knob_paths({}, steps)
    target = post_warmup_mean(ctrl["angle"], ctrl["warmup_steps"])
    cand = {} if knobs is None else {"as": knobs.get("as")}

    def area(q: float) -> float:
        p = elr_knob_paths(cand, steps, (hold, q))
        return post_warmup_mean(p["angle"], p["warmup_steps"])

    lo, hi = 1e-3, 8.0
    if not area(lo) < target < area(hi):
        raise ValueError(f"no q in [{lo}, {hi}] matches the control area {target} at hold {hold}")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if area(mid) < target else (lo, mid)
    q = 0.5 * (lo + hi)
    if abs(area(q) - target) > 1e-7:
        raise ValueError(f"fh_power did not converge: area {area(q)} vs {target}")
    return q


def fh_extras(
    extra: tuple[str, ...], fh: float, steps: int, match_knobs: dict | None = None, q: float | None = None,
    fm: bool = False,
) -> tuple[tuple[str, ...], str]:
    """Node fh: the --opt-set extras (elr_hold, the solved elr_hold_power) and the label suffix -fh<u_h>. Node d5f:
    ``match_knobs`` (ELR_FH_MATCH=own) solves q under ELR_AS's anneal start and adds an ``m`` to the suffix. Node fhq:
    ``q`` (ELR_FH_Q) is used as given (suffix -q<q>); with ``fm`` (ELR_FH_FM=1) the angle's own floor is re-solved
    so the area is the control's again (extra elr_hold_floor, suffix -q<q>fm)."""
    if q is None:
        q = fh_power(fh, steps, match_knobs)
        return extra + (f"elr_hold={fh!r}", f"elr_hold_power={q!r}"), f"-fh{fh:g}" + ("" if match_knobs is None else "m")
    if match_knobs is not None:
        raise ValueError(f"{FH_Q_ENV} and {FH_MATCH_ENV}=own both set q")
    extra += (f"elr_hold={fh!r}", f"elr_hold_power={float(q)!r}")
    if fm:
        extra += (f"elr_hold_floor={fh_floor_match(fh, q, steps)!r}",)
    return extra, f"-fh{fh:g}-q{q:g}" + ("fm" if fm else "")


def fh_cell_extras(
    variant: str, elr_shape, knobs: dict, fh: float, fh_match: bool, extra: tuple[str, ...], steps: int,
    q: float | None = None, fm: bool = False,
) -> tuple[tuple[str, ...], str]:
    """The ladder's fh branch (after d5s's knobs have set their extras): checks, then ``fh_extras``. ELR_FH goes with
    ELR_AS only among d5s's knobs (node d5f); ELR_FH_MATCH=own needs ELR_AS."""
    if variant not in (*NONSI_TLD_VARIANTS, *FH_SIDE_C_VARIANTS) or elr_shape is not None or any(
            v is not None for k, v in knobs.items() if k != "as"):  # fmt: skip
        raise ValueError("ELR_FH is node fh's nonsi-tld angle path (node d5t: also muonc-tld's matrix LR path); "
                         "not with ELR_SHAPE, ELR_WU or ELR_FL")
    if fh_match and knobs.get("as") is None:
        raise ValueError(f"{FH_MATCH_ENV}=own re-matches the area under ELR_AS's anneal start; it needs ELR_AS")
    if q is not None and knobs.get("as") is not None:
        raise ValueError(f"{FH_Q_ENV} (node fhq) is defined on the recipe's anneal start; not with ELR_AS")
    return fh_extras(extra, fh, steps, knobs if fh_match else None, q, fm)


FH_SIDE_C_VARIANTS = ("muonc-tld", *HLWC_VARIANTS)  # node cmbc: also MuonC + tl-d with hlw's fixed head constant
"""Node d5t's side cell (side-c-<shape>, outside the goal): MuonC + tl-d with a WN schedule moved onto its matrix LR
path at its own peak. ELR_FH (the same q, solved on the shared power-decay base) and ELR_AS act on ``angle_lr``, which
MuonC's matrix LR (x muonw_lr_mult) and its decay ratio lambda_t = lambda angle_lr / peak both read; the AdamW head
keeps tl-d's s^2 rule on the recipe base, as in the WN cells. Unset: the bar, bitwise."""


FH_MATCH_ENV = "ELR_FH_MATCH"
"""Node d5f: with ELR_FH and ELR_AS together, which anneal start q's area match uses. Unset or 'recipe': fh's own q
(solved under the recipe's anneal start, as node fh defines the cell), so the earlier anneal then lowers the area as
d5s's as<f> cell does (fh0.2 + as0.6: 0.4192 vs 0.4336). 'own': q re-solved under the cell's own anneal start, so the
annealed angle keeps the control's area (label -fh<u_h>m)."""


def fh_match_from_env(env=None) -> bool:
    env = os.environ if env is None else env
    raw = (env.get(FH_MATCH_ENV) or "recipe").strip()
    if raw not in ("recipe", "own"):
        raise ValueError(f"{FH_MATCH_ENV} is 'recipe' or 'own', got {raw!r}")
    return raw == "own"


FH_Q_ENV, FH_FM_ENV = "ELR_FH_Q", "ELR_FH_FM"
"""Node fhq (ruling 2026-11-26, the q ablation): ELR_FH_Q sets fh's decay exponent q directly (the hold stays ELR_FH),
so the annealed angle's area moves with q (fh0.2 at d512: q 0.25 / 0.5 / 0.7 give ~0.89x / 1.12x / 1.25x the
control's). ELR_FH_FM=1 re-solves the angle base's floor (``elr_hold_floor``, recipe 0.05) at that q so the area is
the control's again: shape without the total-angle change. Unset: node fh's solved q, bitwise."""


def fh_q_from_env(env=None) -> tuple[float | None, bool]:
    env = os.environ if env is None else env
    raw, fm = env.get(FH_Q_ENV) or None, (env.get(FH_FM_ENV) or "0").strip()
    if fm not in ("0", "1"):
        raise ValueError(f"{FH_FM_ENV} is 0 or 1, got {fm!r}")
    q = None if raw is None else float(raw)
    if q is not None and not 0.0 < q <= 8.0:
        raise ValueError(f"{FH_Q_ENV} is a decay exponent in (0, 8], got {q}")
    if fm == "1" and q is None:
        raise ValueError(f"{FH_FM_ENV}=1 re-solves the floor at a direct q; it needs {FH_Q_ENV}")
    return q, fm == "1"


def fh_floor_match(hold: float, q: float, steps: int) -> float:
    """Node fhq: the floor f of fh's angle base (hold ``hold``, exponent ``q``) whose annealed angle has the recipe
    control's area (post-warmup mean). Bisection on f in [0, 0.95] (the area rises with f); |area - target| < 1e-7."""
    ctrl = elr_knob_paths({}, steps)
    target = post_warmup_mean(ctrl["angle"], ctrl["warmup_steps"])

    def area(f: float) -> float:
        p = elr_knob_paths({}, steps, (hold, q, f))
        return post_warmup_mean(p["angle"], p["warmup_steps"])

    lo, hi = 0.0, 0.95
    if not area(lo) <= target < area(hi):
        raise ValueError(f"no floor in [{lo}, {hi}] matches the control area {target} at hold {hold}, q {q}")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if area(mid) < target else (lo, mid)
    f = 0.5 * (lo + hi)
    if abs(area(f) - target) > 1e-7:
        raise ValueError(f"fh_floor_match did not converge: area {area(f)} vs {target}")
    return f


ELT_TABLE_ENV, ELT_SEQ_ENV = "ELR_TABLE", "ELR_TABLE_SEQ"
"""Node elt (ruling 2026-11-26, step (1)): ELR_TABLE is a JSON file (repository-relative, committed with the arm;
node elm's elm_sequences.json is read as is) and ELR_TABLE_SEQ a sequence name in it. The sequence replaces the whole
realized matrix angle path after the recipe's warmup (and the head's, when it gives one): optimizer ``elr_table``.
Label suffix -t<name>-<8 hex of the entry's content>, so a changed table never reuses another table's index entry.
Unset: the recipe, bitwise."""


def elt_table_from_env(env=None) -> dict | None:
    from experiments.grug.fast_track.elr_table import _resolve_table_path

    env = os.environ if env is None else env
    path, seq = env.get(ELT_TABLE_ENV) or None, env.get(ELT_SEQ_ENV) or None
    if path is None and seq is None:
        return None
    if path is None or seq is None:
        raise ValueError(f"{ELT_TABLE_ENV} and {ELT_SEQ_ENV} are set together")
    if not re.fullmatch(r"[A-Za-z0-9_.+-]+", seq):
        raise ValueError(f"{ELT_SEQ_ENV} must be a plain name, got {seq!r}")
    data = json.loads(_resolve_table_path(path).read_text())
    if seq not in data.get("sequences", {}):
        raise ValueError(f"{path}: no sequence {seq!r}")
    entry = data["sequences"][seq]
    return {"path": path, "seq": seq, "entry": entry, "file_n": data.get("N"), "digest": table_digest(entry)}


def table_digest(entry: dict) -> str:
    """8 hex of the entry's path content (node air: ``recipe_last`` too, when set; absent keys leave elt's digests)."""
    keys = ("matrix", "matrix_bins", "head", "head_bins", "recipe_last")
    return hashlib.sha256(json.dumps({k: entry[k] for k in sorted(entry) if k in keys}, sort_keys=True).encode()
                          ).hexdigest()[:8]  # fmt: skip


AIR_ENV = "ELR_AIR"
"""Node air (the person's AIR ruling, 2026-11-26): ELR_AIR=air | air-tld builds AIR's matrix angle path for this run's
step count on the host (air_paths.air_entry: alpha = K/8, the recipe's warmup, terminal and cumulative angle, p solved
from the sum) and runs it through node elt's table (optimizer ``elr_table``), with the recipe's own last value. Label
suffix -t<kind>-<8 hex of the path>. On muonc-tld it is the labelled side cell (MuonC's matrix LR path, the same
recipe path). Unset: nothing changes."""


def air_table(kind: str, steps: int, alpha_div: float = 8.0, cumulative_mult: float = 1.0) -> dict:
    """Node air: the elt-style table dict for AIR cell ``kind`` at ``steps`` updates, written into this checkout at a
    repository-relative path that depends only on the content (the optimizer resolves it against the repository root,
    so the config is the same on any host, and a preempted rerun writes the same file again)."""
    from experiments.belay_loop.air_paths import AIR_KINDS, air_entry

    if kind not in AIR_KINDS:
        raise ValueError(f"{AIR_ENV} must be one of {AIR_KINDS}, got {kind!r}")
    ctrl = elr_knob_paths({}, steps)
    entry = air_entry(kind, ctrl["angle"], ctrl["warmup_steps"], ctrl["start"], alpha_div, cumulative_mult)
    digest = table_digest(entry)
    rel = f"experiments/belay_loop/elt_tables/air-gen/{kind}-n{steps}-{digest}.json"
    path = Path(__file__).resolve().parents[2] / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"N": steps, "sequences": {kind: entry}}))
    os.replace(tmp, path)
    return {"path": rel, "seq": kind, "entry": entry, "file_n": steps, "digest": digest}


def air_env(env, name: str, alias: str, default: str) -> str:
    """One AIR shape setting read under either spelling: this line's ``AIR_*`` name or the operator-center line's
    ``ELR_AIR_*`` alias (operator-optimizer integration, 2026-12-06). An arm command written for either branch then
    sets the same recipe; both set to different values is an error, never a silent pick. Callers pass both names as
    literals so the recipe file's key check (test_wn_default_v1) finds them."""
    a, b = env.get(name), env.get(alias)
    if a is not None and b is not None and float(a) != float(b):
        raise ValueError(f"{name}={a!r} and {alias}={b!r} disagree; set one")
    return a if a is not None else b if b is not None else default


def air_table_from_env(steps: int, env=None) -> dict | None:
    env = os.environ if env is None else env
    kind = env.get(AIR_ENV) or None
    alpha_div = float(air_env(env, "AIR_ALPHA_DIV", "ELR_AIR_ALPHA_DIV", "8"))
    cumulative_mult = float(air_env(env, "AIR_CUM_MULT", "ELR_AIR_CUM_MULT", "1"))
    if kind is None and (alpha_div != 8.0 or cumulative_mult != 1.0):
        raise ValueError("AIR shape and cumulative-angle settings require ELR_AIR")
    return None if kind is None else air_table(kind, steps, alpha_div, cumulative_mult)


def elt_table_extras(extra: tuple[str, ...], table: dict, steps: int) -> tuple[tuple[str, ...], str]:
    elt_table_paths(table, steps)  # validate here (before training) with the optimizer's own rules
    return extra + (f"elr_table={table['path']}", f"elr_table_seq={table['seq']}"), f"-t{table['seq']}-{table['digest']}"


def elt_table_paths(table: dict, steps: int) -> dict:
    """Pure-Python/numpy mirror of the optimizer's table path: the recipe's (elr_knob_paths) warmup and any group the
    entry leaves as recipe or absent, the table's fractions elsewhere."""
    from experiments.grug.fast_track.elr_table import ELR_TABLE_RECIPE, table_fractions

    ctrl = elr_knob_paths({}, steps)
    warm = ctrl["warmup_steps"]
    out = {"warmup_steps": warm, "start": ctrl["start"], "floor": ctrl["floor"], "radius": ctrl["radius"]}
    for key, rec in (("matrix", ctrl["angle"]), ("head", ctrl["head"])):
        frac = table_fractions(table["entry"], key, steps, warm, table.get("file_n"))
        if frac is None or isinstance(frac, str) and frac == ELR_TABLE_RECIPE:
            path = list(rec)
        else:
            path = list(rec[:warm]) + [float(x) for x in frac[warm:]]
        from_table = frac is not None and not isinstance(frac, str)
        if key == "matrix" and from_table and table["entry"].get("recipe_last", False):
            path[-1] = rec[-1]  # node air: the recipe's own last value (optimizer table_schedule keep_last)
        out["angle" if key == "matrix" else "head"] = path
        out[f"{key}_from_table"] = from_table
    if not out["matrix_from_table"] and table["entry"].get("matrix") != ELR_TABLE_RECIPE:
        raise ValueError("elr_table entry gives no matrix path")
    return out


def elt_table_metrics(table: dict, steps: int) -> dict:
    """The realized table path's summaries (the same names as elr_knob_metrics where they mean the same), its area
    over the recipe control's, and its distance from the recipe path."""
    p = elt_table_paths(table, steps)
    ctrl = elr_knob_paths({}, steps)
    angle, head, warm = p["angle"], p["head"], p["warmup_steps"]
    ctrl_area = post_warmup_mean(ctrl["angle"], warm)
    out = {
        "elt_table_applied": 1.0,
        "elt_table_matrix_from_table": float(p["matrix_from_table"]),
        "elt_table_head_from_table": float(p["head_from_table"]),
        "elt_table_file_n": float(table.get("file_n") or 0),
        "elr_matrix_post_warmup_mean_factor": post_warmup_mean(angle, warm),
        "elt_area_ratio_vs_control": post_warmup_mean(angle, warm) / ctrl_area,
        "elt_head_area_ratio_vs_control": post_warmup_mean(head, warm) / post_warmup_mean(ctrl["head"], warm),
        "elt_matrix_max_abs_diff_vs_control": max(abs(a - b) for a, b in zip(angle, ctrl["angle"])),
        "elr_warmup_steps": float(warm),
        "elr_matrix_mean_factor": sum(angle) / steps,
        "elr_matrix_mean_sq_factor": sum(a * a for a in angle) / steps,
        "elr_head_mean_factor": sum(head) / steps,
        "elr_matrix_factor_final": angle[-1],
        "elr_head_factor_final": head[-1],
    }
    for f in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        out[f"elr_matrix_factor_at_{f:g}"] = angle[int(f * steps)]
        out[f"elr_head_factor_at_{f:g}"] = head[int(f * steps)]
    out["elt_table_recipe_last"] = float(bool(table["entry"].get("recipe_last", False)))
    out["elt_area_ratio_whole_run_vs_control"] = sum(angle) / sum(ctrl["angle"])
    out["elt_matrix_factor_final_minus_control"] = angle[-1] - ctrl["angle"][-1]
    out["elt_matrix_factor_peak"] = max(angle)
    for k, v in (table["entry"].get("air") or {}).items():  # node air: p/peak, alpha, K, eta_min, the solved floor
        out[f"elr_{k}"] = float(v) if not isinstance(v, str) else v
    return out


def elr_knob_metrics(
    knobs: dict, steps: int, fh: float | None = None, fh_match: bool = False, fh_q: float | None = None,
    fh_fm: bool = False,
) -> dict:
    """The realized nonsi-tld angle/head path summaries (a control reports the recipe's, elr_knob_applied 0).
    ``fh``: node fh's hold fraction (the q it solves is reported as elr_fh_power); ``fh_match`` (node d5f): q solved
    under the knobs' own anneal start (ELR_FH_MATCH=own). Node fhq: ``fh_q`` a direct q, ``fh_fm`` the floor re-solved
    (elr_fh_floor; elr_fh_area_ratio_vs_control is every fh cell's area over the recipe control's)."""
    if fh is None:
        fh_pair = None
    elif fh_q is None:
        fh_pair = (fh, fh_power(fh, steps, knobs if fh_match else None))
    else:
        fh_pair = (fh, float(fh_q)) + ((fh_floor_match(fh, fh_q, steps),) if fh_fm else ())
    p = elr_knob_paths(knobs, steps, fh_pair)
    angle, head = p["angle"], p["head"]
    out = {
        "elr_fh_applied": float(fh is not None),
        "elr_fh_hold": 0.0 if fh is None else fh,
        "elr_fh_power": RECIPE_DECAY_POWER if fh_pair is None else fh_pair[1],
        "elr_fh_match_own_anneal": float(bool(fh_match)),
        "elr_fh_q_direct": float(fh is not None and fh_q is not None),
        "elr_fh_floor_matched": float(fh is not None and bool(fh_fm)),
        "elr_fh_floor": RECIPE_FLOOR if fh_pair is None or len(fh_pair) == 2 else fh_pair[2],
        "elr_matrix_post_warmup_mean_factor": post_warmup_mean(angle, p["warmup_steps"]),
        "elr_knob_applied": float(any(v is not None for v in knobs.values())),
        "elr_warmup_steps": float(p["warmup_steps"]),
        "elr_warmup_fraction": p["warmup_steps"] / steps,
        "elr_floor": p["floor"],
        "elr_anneal_start": float(p["start"]),
        "elr_anneal_start_fraction": p["start"] / steps,
        "elr_matrix_mean_factor": sum(angle) / steps,
        "elr_matrix_mean_sq_factor": sum(a * a for a in angle) / steps,
        "elr_head_mean_factor": sum(head) / steps,
        "elr_matrix_factor_final": angle[-1],
        "elr_head_factor_final": head[-1],
    }
    for f in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        out[f"elr_matrix_factor_at_{f:g}"] = angle[int(f * steps)]
    if fh is not None:
        ctrl = elr_knob_paths({}, steps)
        out["elr_fh_area_ratio_vs_control"] = out["elr_matrix_post_warmup_mean_factor"] / post_warmup_mean(
            ctrl["angle"], ctrl["warmup_steps"])
    return out


def lwh_diffs(rung: str, seed: int, summary: dict) -> dict:
    """Node lwh: this head-tuned MuonW run minus each same-rung, same-seed, full-length summary already in
    ``LAD_INDEX`` (default-head MuonW at lad4's point, MuonH, softcap, nonsi, tl-d, ...), as far as they have finished.
    The node's read (``lwh-read``) is the complete version."""
    from experiments.belay_loop import ladder_read

    out = {}
    try:
        rows = ladder_read.load()
    except Exception as exc:  # noqa: BLE001
        log(f"lwh: could not list {LAD_INDEX}: {exc!r}")
        return out
    mine = summary["paloma_macro_loss"]
    # Node lmc: a head-scaled MuonC run names its diffs C<head> against its own default-head MuonC point (the label
    # without ``-h<mult>``); head-scaled MuonW keeps lwh's names (W035 vs lad4's default-head MuonW) exactly.
    label = summary["label"]
    default_label, _, head = label.rpartition("-h")
    family = "C" if label.startswith("muonc-") else "W"
    me = f"{family}{head.replace('.', '')}"
    for row in rows:
        if row.get("rung") != rung or int(row.get("seed", -1)) != seed or row.get("num_steps") != row.get("rung_steps"):
            continue
        if row.get("label") == label:
            continue
        other = row["paloma_macro_loss"]
        if row.get("label") == default_label:
            out[f"paloma_macro_loss_diff_{me}_minus_{family}default"] = mine - other
            out[f"paloma_macro_loss_diff_{me}_minus_{family}default_{rung}"] = mine - other
        else:
            out[f"paloma_macro_loss_diff_{row.get('label')}_minus_{me}_{rung}"] = other - mine
    log(f"lwh diffs at {rung} seed {seed}: {out}")
    return out


def unit_tests() -> dict:
    """The radial_muonh unit tests on CPU (routing, the numeric scale-invariance check of the frozen set, the rule)."""
    if subprocess.run([sys.executable, "-m", "pytest", "--version"], capture_output=True).returncode != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest"], check=False)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", "-rfE", "--tb=short", "-o", "addopts=", "-p", "no:cacheprovider",
         "experiments/grug/fast_track/test_radial_muonh.py", "experiments/grug/fast_track/test_muonw.py",
         "experiments/grug/fast_track/test_tld_anneal.py", "experiments/grug/fast_track/test_lmca_anneal.py",
         "experiments/grug/fast_track/test_law_ball.py", "experiments/grug/fast_track/test_nonsi_tld.py"],
        capture_output=True, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )  # fmt: skip
    output = proc.stdout + proc.stderr
    (run_dir() / "pytest.txt").write_text(output)
    for marker in ("radial_muonh routing", "relative output change", "MuonW groups checked", "muonw train steps",
                   "tl-d schedule", "tl-d updates", "lmca schedule", "lmca updates", "MuonW head LR mult checked",
                   "cap law:", "|U| (", "lawball recipe updates", "lawball log", "nonsi-tld updates", "bnt updates",
                   "bnr init"):
        at = output.find(marker)
        if at >= 0:
            print(output[at : at + 4000])
    for line in output.splitlines():
        if line.startswith(("FAILED", "ERROR", "E  ")) or " passed" in line or " failed" in line:
            print(line[:400])
    print(output[-6000:])
    passed = re.search(r"(\d+) passed", output)
    failed = re.search(r"(\d+) failed", output)
    return {
        "pytest_exit": proc.returncode,
        "passed": int(passed.group(1)) if passed else 0,
        "failed": int(failed.group(1)) if failed else 0,
    }


def lad_config_check() -> dict:
    """Node lad: each rung's MuonH, softcap and MuonW configs as the ladder arms build them; MuonW and softcap must
    differ from MuonH only in their own fields, and every run keeps the rung's steps, batch and model."""
    from experiments.grug.fast_track import belay_s7

    out = {}
    own = {"muonw", "muonw_lr_mult", "muonw_matrix_weight_decay", "muonw_aux_weight_decay", "radial_muonh", "radial_muonh_cap"}
    for rung in ("d512", "d768"):
        steps = belay_s7.RUNGS[rung][1]
        configs = {}
        for variant, mult, wd, aux in (("control", 1, 0.1, 0.1), ("softcap", 1, 0.1, 0.1), ("muonw", 1.41, 0.05, 0.1)):
            label, extra = ladder_label(variant, mult, wd, aux)
            config, kwargs = build_config(variant, 0, steps, f"check-{rung}-{label}", f"{store()}/check/{rung}/{label}", rung, extra)
            check_recipe_assumptions(config)
            configs[label] = config
        base = configs["control"]
        row = {"steps": steps, "batch": base.trainer.trainer.train_batch_size, "hidden": base.model.hidden_dim,
               "num_layers": base.model.num_layers, "muonh_lr": base.optimizer.learning_rate,
               "adam_lr": base.optimizer.adam_lr, "beta2": base.optimizer.beta2,
               "schedule": base.optimizer.lr_schedule, "decay_power": base.optimizer.muonh_decay_power}  # fmt: skip
        for label, config in configs.items():
            opt = config.optimizer
            diff = {f.name for f in dataclasses.fields(opt) if getattr(opt, f.name) != getattr(base.optimizer, f.name)}
            if diff - own:
                raise RuntimeError(f"{rung} {label} changes more than its own optimizer fields: {diff - own}")
            if config.model != base.model or config.trainer.trainer.num_train_steps != steps:
                raise RuntimeError(f"{rung} {label} changes the model or the step count")
            row[label] = {name: getattr(opt, name) for name in sorted(own)}
        if not (configs["muonw-m1.41-w0.05-a0.1"].optimizer.muonw and configs["softcap"].optimizer.radial_muonh == "softcap"):
            raise RuntimeError(f"{rung}: flags did not reach the optimizer")
        out[rung] = row
    return out


def lad4_config_check() -> dict:
    """Node lad4: every rung's MuonH, softcap, nonsi, MuonW (1x, 0.05, 0.05) and MuonC (matrix decay 0.05 and 0.1)
    configs as the ladder arms build them. Each differs from MuonH only in its own optimizer fields; every run keeps
    the rung's steps, batch and model; d1280 is one node with 4 microbatches of its batch 1024 (``SINGLE_NODE_D1280``)."""
    from experiments.grug.fast_track import belay_s7

    own = {"muonw", "muonw_lr_mult", "muonw_matrix_weight_decay", "muonw_aux_weight_decay", "muonc", "radial_muonh",
           "radial_muonh_cap"}  # fmt: skip
    points = (("control", 1, 0.1, 0.1), ("softcap", 1, 0.1, 0.1), ("nonsi", 1, 0.1, 0.1), ("muonw", 1.0, 0.05, 0.05),
              ("muonc", 1.0, 0.05, 0.05), ("muonc", 1.0, 0.1, 0.05))  # fmt: skip
    out = {}
    for rung in ("d512", "d768", "d1024", "d1280"):
        steps = belay_s7.RUNGS[rung][1]
        configs = {}
        for variant, mult, wd, aux in points:
            label, extra = ladder_label(variant, mult, wd, aux)
            config, _ = build_config(variant, 1, steps, f"check4-{rung}-{label}", f"{store()}/check4/{rung}/{label}", rung, extra)
            check_recipe_assumptions(config)
            configs[label] = config
        base = configs["control"]
        trainer = base.trainer.trainer
        row = {"steps": steps, "batch": trainer.train_batch_size, "grad_accum": base.trainer.grad_accum_microbatches,
               "expert_axis": base.trainer.expert_axis_size, "replica_axis": base.trainer.replica_axis_size,
               "replicas": getattr(base.resources, "replicas", None), "hidden": base.model.hidden_dim,
               "num_layers": base.model.num_layers, "muonh_lr": base.optimizer.learning_rate,
               "adam_lr": base.optimizer.adam_lr, "schedule": base.optimizer.lr_schedule,
               "decay_power": base.optimizer.muonh_decay_power, "warmup": base.optimizer.warmup}  # fmt: skip
        for label, config in configs.items():
            opt = config.optimizer
            diff = {f.name for f in dataclasses.fields(opt) if getattr(opt, f.name) != getattr(base.optimizer, f.name)}
            if diff - own:
                raise RuntimeError(f"{rung} {label} changes more than its own optimizer fields: {diff - own}")
            layout = ("grad_accum_microbatches", "expert_axis_size", "replica_axis_size")
            if config.model != base.model or any(getattr(config.trainer, k) != getattr(base.trainer, k) for k in layout):
                raise RuntimeError(f"{rung} {label} changes the model or the trainer layout")
            if config.trainer.trainer.train_batch_size != trainer.train_batch_size:
                raise RuntimeError(f"{rung} {label} changes the batch")
            if config.trainer.trainer.num_train_steps != steps:
                raise RuntimeError(f"{rung} {label} changes the step count")
            row[label] = {name: getattr(opt, name) for name in sorted(own)}
        flags_ok = (
            configs["nonsi"].optimizer.radial_muonh == "nonsi"
            and configs["softcap"].optimizer.radial_muonh == "softcap"
            and configs["muonw-m1-w0.05-a0.05"].optimizer.muonw
            and not configs["muonw-m1-w0.05-a0.05"].optimizer.muonc
            and all(configs[f"muonc-m1-w{wd:g}-a0.05"].optimizer.muonc for wd in (0.05, 0.1))
            and configs["muonc-m1-w0.1-a0.05"].optimizer.muonw_matrix_weight_decay == 0.1
        )
        if not flags_ok:
            raise RuntimeError(f"{rung}: flags did not reach the optimizer")
        if rung == "d1280":
            replicas = getattr(base.resources, "replicas", 1)
            if not (trainer.train_batch_size == 1024 and base.trainer.grad_accum_microbatches == 4
                    and base.trainer.expert_axis_size == 8 and base.trainer.replica_axis_size == 1
                    and replicas in (None, 1) and base.model.num_layers == 16):  # fmt: skip
                raise RuntimeError(f"d1280 single-node layout is wrong: {row}")
        elif base.trainer.grad_accum_microbatches != 1:
            raise RuntimeError(f"{rung} should not accumulate gradients: {row}")
        out[rung] = row
    return out


LTD_EXPECTED_START = {"d512": (8545, 10767), "d768": (24118, 30389), "d1024": (31119, 39210), "d1280": (15891, 20023)}


def ltd_config_check() -> dict:
    """Node ltd: every rung's tl-d (and its power-1 control) as the ladder arms build them. tl-d differs from lad4's
    softcap only in the anneal fields; its matrix-anneal start is the node's table (round(0.7937 x steps)); the built
    schedules give head = peak s^2 and matrix factor 1 before the start, (s/s_start) after; the power-1 control is
    softcap with ``anneal_on`` False; steps, batch, model and layout are the rung's."""
    import jax.numpy as jnp

    from experiments.grug.fast_track import belay_s7

    anneal = {"head_anneal_power", "matrix_anneal_power", "matrix_anneal_start", "matrix_anneal_continuous"}
    out = {}
    for rung in ("d512", "d768", "d1024", "d1280"):
        steps = belay_s7.RUNGS[rung][1]
        if (tld_start(steps), steps) != LTD_EXPECTED_START[rung]:
            raise RuntimeError(f"{rung}: start {tld_start(steps)} of {steps} is not the node's {LTD_EXPECTED_START[rung]}")
        configs = {}
        for variant in ("softcap", "tld", "tld-p1"):
            label, extra = ladder_label(variant, 1, 0.1, 0.1, steps)
            config, _ = build_config(variant, 1, steps, f"checkltd-{rung}-{label}", f"{store()}/checkltd/{rung}/{label}", rung, extra)
            configs[label] = config
        base = configs["softcap"]
        for label in ("tld", "tld-p1"):
            config = configs[label]
            opt = config.optimizer
            diff = {f.name for f in dataclasses.fields(opt) if getattr(opt, f.name) != getattr(base.optimizer, f.name)}
            if diff - anneal:
                raise RuntimeError(f"{rung} {label} changes more than the anneal fields: {diff - anneal}")
            layout = ("grad_accum_microbatches", "expert_axis_size", "replica_axis_size")
            if config.model != base.model or any(getattr(config.trainer, k) != getattr(base.trainer, k) for k in layout):
                raise RuntimeError(f"{rung} {label} changes the model or the trainer layout")
            if (config.trainer.trainer.train_batch_size != base.trainer.trainer.train_batch_size
                    or config.trainer.trainer.num_train_steps != steps):  # fmt: skip
                raise RuntimeError(f"{rung} {label} changes the batch or the step count")
        tld, p1 = configs["tld"].optimizer, configs["tld-p1"].optimizer
        if not (tld.anneal_on and tld.head_anneal_power == 2.0 and tld.matrix_anneal_power == 2.0
                and tld.matrix_anneal_continuous and tld.matrix_anneal_start == tld_start(steps)
                and tld.radial_muonh == "softcap" and tld.radial_muonh_cap == 2.0 and not p1.anneal_on):  # fmt: skip
            raise RuntimeError(f"{rung}: tl-d flags did not reach the optimizer: {tld}")
        # The schedules the optimizer injects, at the rung's real step count.
        from experiments.grug.fast_track.optimizer import power_anneal_schedule

        lr = tld.muonh_schedule(steps)  # the schedule build() anneals (the recipe's power decay, muonh_decay_power)
        peak = tld.learning_rate
        head = power_anneal_schedule(lr, peak, tld.head_anneal_power)
        angle = power_anneal_schedule(lr, peak, tld.matrix_anneal_power, tld.matrix_anneal_start, True)
        start = tld.matrix_anneal_start
        s_start = float(lr(start)) / peak
        row = {"steps": steps, "start": start, "start_fraction": start / steps, "muonh_lr": peak, "s_start": s_start,
               "muonh_decay_power": tld.muonh_decay_power, "min_lr_ratio": tld.min_lr_ratio, "warmup": tld.warmup,
               "batch": base.trainer.trainer.train_batch_size, "grad_accum": base.trainer.grad_accum_microbatches}  # fmt: skip
        worst = 0.0
        for t in sorted({0, 1, 10, start // 2, start - 1, start, start + 1, (start + steps) // 2, steps - 1}):
            s = float(lr(t)) / peak
            expect_head = peak * s * s
            factor = 1.0 if t < start else s / s_start
            got_head = float(head(t))
            got_factor = float(angle(t)) / float(lr(t)) if float(lr(t)) > 0 else 1.0  # lr 0 (step 0): both 0
            if float(lr(t)) == 0 and float(angle(t)) != 0:
                raise RuntimeError(f"{rung}: matrix angle {float(angle(t))} at step {t} where the schedule is 0")
            worst = max(worst, abs(got_head - expect_head) / max(expect_head, 1e-30), abs(got_factor - factor))
            row[f"t{t}"] = {"s": s, "head_over_peak": got_head / peak, "matrix_factor": got_factor}
        row["worst_rel_err"] = worst
        if worst > 1e-5:
            raise RuntimeError(f"{rung}: tl-d schedules do not match the stated rule (worst {worst}): {row}")
        if not jnp.isfinite(angle(steps - 1)) or float(angle(steps - 1)) <= 0:
            raise RuntimeError(f"{rung}: matrix angle at the end is not positive")
        out[rung] = row
    return out


def lmca_config_check() -> dict:
    """Node lmca: every rung's MuonC + tl-d anneals (``muonc-tld``) and its power-1 control as the ladder arms build
    them, against lad4's MuonC at lambda 0.1 (lr 1x, aux 0.05) and ltd2's tl-d. ``muonc-tld`` differs from lad4's
    MuonC only in the anneal fields, which equal tl-d's exactly (same powers, form and per-rung start); the power-1
    control is lad4's MuonC with ``anneal_on`` False; steps, batch, model and layout are the rung's."""
    from experiments.grug.fast_track import belay_s7

    anneal = {"head_anneal_power", "matrix_anneal_power", "matrix_anneal_start", "matrix_anneal_continuous"}
    out = {}
    for rung in ("d512", "d768", "d1024", "d1280"):
        steps = belay_s7.RUNGS[rung][1]
        if (tld_start(steps), steps) != LTD_EXPECTED_START[rung]:
            raise RuntimeError(f"{rung}: start {tld_start(steps)} of {steps} is not the node's {LTD_EXPECTED_START[rung]}")
        configs = {}
        for variant in ("muonc", "muonc-tld", "muonc-tld-p1", "tld"):
            label, extra = ladder_label(variant, 1.0, 0.1, 0.05, steps)
            config, _ = build_config(variant, 1, steps, f"checklmca-{rung}-{label}", f"{store()}/checklmca/{rung}/{label}", rung, extra)
            configs[variant] = config
        base = configs["muonc"]
        for variant in ("muonc-tld", "muonc-tld-p1"):
            config = configs[variant]
            opt = config.optimizer
            diff = {f.name for f in dataclasses.fields(opt) if getattr(opt, f.name) != getattr(base.optimizer, f.name)}
            if diff - anneal:
                raise RuntimeError(f"{rung} {variant} changes more than the anneal fields: {diff - anneal}")
            layout = ("grad_accum_microbatches", "expert_axis_size", "replica_axis_size")
            if config.model != base.model or any(getattr(config.trainer, k) != getattr(base.trainer, k) for k in layout):
                raise RuntimeError(f"{rung} {variant} changes the model or the trainer layout")
            if (config.trainer.trainer.train_batch_size != base.trainer.trainer.train_batch_size
                    or config.trainer.trainer.num_train_steps != steps):  # fmt: skip
                raise RuntimeError(f"{rung} {variant} changes the batch or the step count")
        mca, p1, tld = (configs[v].optimizer for v in ("muonc-tld", "muonc-tld-p1", "tld"))
        if not (mca.muonw and mca.muonc and mca.anneal_on and not p1.anneal_on and p1.muonc
                and mca.muonw_matrix_weight_decay == 0.1 and mca.muonw_aux_weight_decay == 0.05
                and mca.muonw_lr_mult == 1.0
                and all(getattr(mca, k) == getattr(tld, k) for k in anneal)
                and mca.muonh_schedule(steps)(steps - 1) == tld.muonh_schedule(steps)(steps - 1)):  # fmt: skip
            raise RuntimeError(f"{rung}: lmca flags did not reach the optimizer: {mca}")
        out[rung] = {"steps": steps, "start": mca.matrix_anneal_start, "start_fraction": mca.matrix_anneal_start / steps,
                     **{k: getattr(mca, k) for k in sorted(anneal)}, "muonc": mca.muonc,
                     "lambda": mca.muonw_matrix_weight_decay, "aux_wd": mca.muonw_aux_weight_decay,
                     "batch": base.trainer.trainer.train_batch_size, "grad_accum": base.trainer.grad_accum_microbatches}  # fmt: skip


def lwh_config_check(variant: str = "muonw", matrix_wd: float = 0.05) -> dict:
    """Node lwh: every rung's MuonW at lad4's point (1x, 0.05, 0.05) with head x0.35, built as the ladder arm builds
    it, differs from lad4's default-head MuonW config only in ``muonw_head_lr_mult``; model, batch, steps and layout
    unchanged; default-head label and extras are lad4's exactly. Node lmc: the same for MuonC at matrix decay 0.1
    (``variant="muonc", matrix_wd=0.1``: lad4's ``muonc-m1-w0.1-a0.05`` and its x0.35 head)."""
    from experiments.belay_loop.ladder_read import LAD4_MUONW, LMC_DEFAULT
    from experiments.grug.fast_track import belay_s7

    expected = {"muonw": LAD4_MUONW, "muonc": LMC_DEFAULT}[variant]
    out = {}
    for rung in ("d512", "d768", "d1024", "d1280"):
        steps = belay_s7.RUNGS[rung][1]
        configs = {}
        for head in (1.0, 0.35):
            label, extra = ladder_label(variant, 1.0, matrix_wd, 0.05, head_lr_mult=head)
            config, _ = build_config(variant, 1, steps, f"checkh-{rung}-{label}", f"{store()}/checkh/{rung}/{label}", rung, extra)
            check_recipe_assumptions(config)
            configs[head] = (label, config)
        (l1, c1), (l35, c35) = configs[1.0], configs[0.35]
        if l1 != expected or l35 != expected + "-h0.35":
            raise RuntimeError(f"{rung}: labels {l1}, {l35}")
        if variant == "muonc" and not (c35.optimizer.muonc and c35.optimizer.muonw
                                       and c35.optimizer.muonw_matrix_weight_decay == matrix_wd):  # fmt: skip
            raise RuntimeError(f"{rung}: MuonC flags did not reach the optimizer")
        diff = {f.name for f in dataclasses.fields(c1.optimizer)
                if getattr(c1.optimizer, f.name) != getattr(c35.optimizer, f.name)}  # fmt: skip
        if diff != {"muonw_head_lr_mult"} or c35.optimizer.muonw_head_lr_mult != 0.35 or c1.optimizer.muonw_head_lr_mult != 1.0:
            raise RuntimeError(f"{rung}: head-tuned MuonW differs in {diff}")
        # The trainer also holds each run's own W&B id and checkpoint path (r1184), so compare what training uses.
        layout = ("grad_accum_microbatches", "expert_axis_size", "replica_axis_size")
        t1, t35 = c1.trainer.trainer, c35.trainer.trainer
        if (c1.model != c35.model or any(getattr(c1.trainer, k) != getattr(c35.trainer, k) for k in layout)
                or t1.train_batch_size != t35.train_batch_size or t1.num_train_steps != t35.num_train_steps
                or t35.num_train_steps != steps or sorted(c1.data.components) != sorted(c35.data.components)):  # fmt: skip
            raise RuntimeError(f"{rung}: head-tuned MuonW changes the model, batch, steps, layout or eval sets")
        out[rung] = {"steps": steps, "batch": c35.trainer.trainer.train_batch_size, "label": l35,
                     "muonh_lr": c35.optimizer.learning_rate, "head_lr_peak": c35.optimizer.learning_rate * 0.35,
                     "grad_accum": c35.trainer.grad_accum_microbatches}  # fmt: skip
    return out


D5S0_ARMS = (
    # (variant, lr_mult, matrix_wd, aux_wd, head_lr_mult): node d5s0's seven d512 seed-0 settings (revision 274).
    ("control", 1.0, 0.1, 0.1, 1.0),
    ("softcap", 1.0, 0.1, 0.1, 1.0),
    ("nonsi", 1.0, 0.1, 0.1, 1.0),
    ("tld", 1.0, 0.1, 0.1, 1.0),
    ("muonw", 1.0, 0.05, 0.05, 0.35),
    ("muonc", 1.0, 0.1, 0.05, 0.35),
    ("muonc-tld", 1.0, 0.1, 0.05, 1.0),
)
D5S0_LABELS = (
    "control", "softcap", "nonsi", "tld", "muonw-m1-w0.05-a0.05-h0.35", "muonc-m1-w0.1-a0.05-h0.35",
    "muonc-tld-m1-w0.1-a0.05",
)  # fmt: skip


def d5s0_config_check() -> dict:
    """Node d5s0: the seven d512 seed-0 settings built as the arms build them, at this one commit. Each differs from
    its base only in its own flags: softcap/nonsi from MuonH in ``radial_muonh*``; tl-d from softcap in the anneal
    fields (start 8545 of 10767); head-x0.35 MuonW = lwh's (MuonW 1x, 0.05, 0.05, head 0.35); head-x0.35 MuonC =
    lmc's (MuonC 1x, 0.1, 0.05, head 0.35); MuonC + anneals = lmca's (MuonC 1x, 0.1, 0.05, default head, tl-d's
    anneal fields). Model, batch, steps, layout and eval sets are identical across all seven."""
    from experiments.grug.fast_track import belay_s7

    rung = "d512"
    steps = belay_s7.RUNGS[rung][1]
    if (tld_start(steps), steps) != LTD_EXPECTED_START[rung]:
        raise RuntimeError(f"d512 anneal start {tld_start(steps)} of {steps}")
    anneal = {"head_anneal_power", "matrix_anneal_power", "matrix_anneal_start", "matrix_anneal_continuous"}
    configs = {}
    for (variant, lr_mult, mwd, awd, head), want in zip(D5S0_ARMS, D5S0_LABELS, strict=True):
        label, extra = ladder_label(variant, lr_mult, mwd, awd, steps, head)
        if label != want:
            raise RuntimeError(f"{variant}: label {label}, expected {want}")
        config, _ = build_config(variant, 0, steps, f"checkd5s0-{label}", f"{store()}/checkd5s0/{label}", rung, extra)
        check_recipe_assumptions(config)
        configs[label] = config
    opts = {k: c.optimizer for k, c in configs.items()}

    def differs(a, b):
        return {f.name for f in dataclasses.fields(a) if getattr(a, f.name) != getattr(b, f.name)}

    base = configs["control"]
    layout = ("grad_accum_microbatches", "expert_axis_size", "replica_axis_size")
    for label, config in configs.items():
        t, tb = config.trainer.trainer, base.trainer.trainer
        if (config.model != base.model or any(getattr(config.trainer, k) != getattr(base.trainer, k) for k in layout)
                or t.train_batch_size != tb.train_batch_size or t.num_train_steps != steps
                or sorted(config.data.components) != sorted(base.data.components)):  # fmt: skip
            raise RuntimeError(f"{label} changes the model, batch, steps, layout or eval sets")
    c, sc, ns, tl = opts["control"], opts["softcap"], opts["nonsi"], opts["tld"]
    w, mc, mca = opts[D5S0_LABELS[4]], opts[D5S0_LABELS[5]], opts[D5S0_LABELS[6]]
    out = {"steps": steps, "anneal_start": tld_start(steps), "batch": base.trainer.trainer.train_batch_size}
    checks = {
        "control_is_recipe_muonh": c.radial_muonh is None and not c.muonw and not c.anneal_on,
        "softcap_only_radial": differs(sc, c) <= {"radial_muonh", "radial_muonh_cap"}
        and sc.radial_muonh == "softcap" and sc.radial_muonh_cap == 2.0,
        "nonsi_only_radial": differs(ns, c) <= {"radial_muonh", "radial_muonh_cap"} and ns.radial_muonh == "nonsi",
        "tld_softcap_plus_anneals": differs(tl, sc) <= anneal and tl.anneal_on and tl.head_anneal_power == 2.0
        and tl.matrix_anneal_power == 2.0 and tl.matrix_anneal_continuous and tl.matrix_anneal_start == tld_start(steps),
        "muonw_h035": w.muonw and not w.muonc and w.muonw_lr_mult == 1.0 and w.muonw_matrix_weight_decay == 0.05
        and w.muonw_aux_weight_decay == 0.05 and w.muonw_head_lr_mult == 0.35 and not w.anneal_on,
        "muonc_h035_differs_from_muonw_h035_in_muonc_and_lambda": differs(mc, w) == {"muonc", "muonw_matrix_weight_decay"}
        and mc.muonc and mc.muonw_matrix_weight_decay == 0.1,
        "muonc_tld_is_muonc_default_head_plus_tld_anneals": mca.muonc and mca.muonw_head_lr_mult == 1.0
        and differs(mca, mc) <= anneal | {"muonw_head_lr_mult"} and all(getattr(mca, k) == getattr(tl, k) for k in anneal),
    }  # fmt: skip
    out["checks"] = checks
    out["labels"] = list(D5S0_LABELS)
    if not all(checks.values()):
        raise RuntimeError(f"d5s0 config check failed: {checks}")
    return out


# Node l16: the nine unfinished d1280 arms (lad4's four, lwh, ltd2's tl-d, lmc's two, lmca) as (variant, lr_mult,
# matrix_wd, aux_wd, head_lr_mult), in their commands' settings.
L16_POINTS = (
    ("control", 1.0, 0.1, 0.1, 1.0),
    ("softcap", 1.0, 0.1, 0.1, 1.0),
    ("nonsi", 1.0, 0.1, 0.1, 1.0),
    ("muonw", 1.0, 0.05, 0.05, 1.0),
    ("muonw", 1.0, 0.05, 0.05, 0.35),
    ("tld", 1.0, 0.1, 0.1, 1.0),
    ("muonc", 1.0, 0.1, 0.05, 0.35),
    ("muonc", 1.0, 0.1, 0.05, 1.0),
    ("muonc-tld", 1.0, 0.1, 0.05, 1.0),
)
L16_TAGS = (
    "d1280-control-s1", "d1280-softcap-s1", "d1280-nonsi-s1", "d1280-muonw-m1-w0.05-a0.05-s1",
    "d1280-muonw-m1-w0.05-a0.05-h0.35-s1", "d1280-tld-s1", "d1280-muonc-m1-w0.1-a0.05-h0.35-s1",
    "d1280-muonc-m1-w0.1-a0.05-s1", "d1280-muonc-tld-m1-w0.1-a0.05-s1",
)  # fmt: skip


def l16_config_check() -> dict:
    """Node l16: each of the nine d1280 arms built for a 4-tray GB200 gang with no gradient accumulation against the
    same arm on one tray with 4 microbatches (the running copies' layout). They must agree in model, optimizer,
    data, batch, steps and seed, and differ only in the layout: microbatches 4 -> 1, replica axis 1 -> 4, the
    gang's replicas, and the eval batch rounded up to the 16 devices. Tags must equal the running copies' tags."""
    from experiments.grug.fast_track import belay_s7

    steps = belay_s7.RUNGS["d1280"][1]
    out = {}
    for (variant, mult, wd, aux, head), want_tag in zip(L16_POINTS, L16_TAGS, strict=True):
        label, extra = ladder_label(variant, mult, wd, aux, steps, head)
        tag = f"d1280-{label}-s1"
        if tag != want_tag:
            raise RuntimeError(f"tag {tag} is not the running copy's {want_tag}")
        one, _ = build_config(variant, 1, steps, "x", f"{store()}/checkl16/{label}", "d1280", extra)
        gang, _ = build_config(variant, 1, steps, "x", f"{store()}/checkl16/{label}", "d1280", extra, grad_accum=1)
        one, gang = fit_hardware(one, "GB200", 1), fit_hardware(gang, "GB200", 4)
        t1, tg = one.trainer, gang.trainer
        row = {
            "tag": tag, "batch": (t1.trainer.train_batch_size, tg.trainer.train_batch_size),
            "grad_accum": (t1.grad_accum_microbatches, tg.grad_accum_microbatches),
            "expert_axis": (t1.expert_axis_size, tg.expert_axis_size),
            "replica_axis": (t1.replica_axis_size, tg.replica_axis_size),
            "eval_batch": (one.eval.eval_batch_size, gang.eval.eval_batch_size),
            "replicas": (getattr(one.resources, "replicas", None), getattr(gang.resources, "replicas", None)),
            "per_device_microbatch": (1024 // (4 * 4), 1024 // (1 * 16)),
        }  # fmt: skip
        problems = []
        if gang.model != one.model:
            problems.append("model")
        if gang.optimizer != one.optimizer:
            problems.append("optimizer")
        if gang.data != one.data:
            problems.append("data")
        if t1.trainer.train_batch_size != tg.trainer.train_batch_size or tg.trainer.train_batch_size != 1024:
            problems.append("batch")
        if t1.trainer.num_train_steps != steps or tg.trainer.num_train_steps != steps:
            problems.append("steps")
        if t1.trainer.seed != tg.trainer.seed or gang.stop_after_steps != one.stop_after_steps:
            problems.append("seed or stop")
        if (t1.grad_accum_microbatches, tg.grad_accum_microbatches) != (4, 1):
            problems.append("grad_accum")
        if (t1.expert_axis_size, tg.expert_axis_size, t1.replica_axis_size, tg.replica_axis_size) != (4, 4, 1, 4):
            problems.append("axes")
        if gang.eval.eval_batch_size % 16 or dataclasses.replace(gang.eval, eval_batch_size=one.eval.eval_batch_size) != one.eval:
            problems.append("eval")
        layout = {"grad_accum_microbatches", "replica_axis_size"}
        other = {f.name for f in dataclasses.fields(t1) if f.name not in layout and getattr(t1, f.name) != getattr(tg, f.name)}
        if other:
            problems.append(f"trainer fields {sorted(other)}")
        if problems:
            raise RuntimeError(f"{tag}: the gang config changes {problems}: {row}")
        out[tag] = row
    return out


LBT_KMA_CAP = 1.154  # lcb's best cap in |U_l| at KMA d768 (kappa_mult 0.7071 x kappa* 1.632)


def lbt_config_check(rungs: tuple[str, ...] = ("d512", "d768")) -> dict:
    """Node lbt (node lbx: ``rungs`` d1024, d1280): at each rung, the law-cap ball (kappa_mult 0.5, 0.7071, 1) and the same-commit MuonC + tl-d's
    anneals as the arms build them. The ball must be tl-d minus softcap plus the ball flag (same anneals, start, head,
    fallbacks), its anneal fields MuonC + tl-d's; the cap law must read the rung's own peak LR and MuonC's lambda.
    Prints each rung's kappa*, the cap in |U_l| units and in absolute units per Muon-matrix family (abstract shapes
    under a one-device grug mesh), and the KMA-equivalent point (1.154)."""
    import jax
    import numpy as np
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track import belay_s7, law_ball
    from experiments.grug.fast_track.model import Transformer

    kma = LAWBALL_KAPPA_MULT * law_ball.law_kappa_star(law_ball.KMA_D768_MUONC_PEAK_LR, 0.1)
    if abs(kma - LBT_KMA_CAP) > 0.002:
        raise RuntimeError(f"the KMA-equivalent cap is {kma}, not {LBT_KMA_CAP}")
    out = {"kma_equivalent_cap_in_U": kma, "kma_muonc_peak_lr": law_ball.KMA_D768_MUONC_PEAK_LR}
    anneal = {"head_anneal_power", "matrix_anneal_power", "matrix_anneal_start", "matrix_anneal_continuous"}
    ball_fields = {"ball_kappa_mult"}
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    for rung in rungs:
        steps = belay_s7.RUNGS[rung][1]
        built = {}
        for name, (variant, mult) in {"lawball": ("lawball", None), "lawball-k0.5": ("lawball", 0.5),
                                      "lawball-k1": ("lawball", 1.0), "tld": ("tld", None),
                                      "muonc-tld": ("muonc-tld", None)}.items():  # fmt: skip
            if variant == "muonc-tld":
                label, extra = ladder_label(variant, 1.0, 0.1, 0.05, steps)
            else:
                label, extra = ladder_label(variant, 1.0, 0.1, 0.1, steps, 1.0, mult)
            if label != name and not (name == "muonc-tld" and label == "muonc-tld-m1-w0.1-a0.05"):
                raise RuntimeError(f"label {label} for {name}")
            config, _ = build_config(variant, 1, steps, f"checklbt-{rung}-{label}", f"{store()}/checklbt/{rung}/{label}",
                                     rung, extra)  # fmt: skip
            check_recipe_assumptions(config)
            built[name] = config
        base = built["muonc-tld"]
        for name, config in built.items():
            t, tb = config.trainer.trainer, base.trainer.trainer
            if (config.model != base.model or t.train_batch_size != tb.train_batch_size or t.num_train_steps != steps
                    or t.seed != tb.seed or sorted(config.data.components) != sorted(base.data.components)):  # fmt: skip
                raise RuntimeError(f"{rung} {name} changes the model, batch, steps, seed or eval sets")
        ball, tl, mca = built["lawball"].optimizer, built["tld"].optimizer, built["muonc-tld"].optimizer

        def differs(a, b):
            return {f.name for f in dataclasses.fields(a) if getattr(a, f.name) != getattr(b, f.name)}

        lr_max = float(ball.learning_rate)
        star = law_ball.law_kappa_star(lr_max * 1.0, 0.1)
        checks = {
            "ball_is_tld_minus_softcap_plus_ball": differs(ball, tl) == {"radial_muonh", "radial_muonh_cap"} | ball_fields
            and ball.radial_muonh is None and ball.ball_kappa_mult == LAWBALL_KAPPA_MULT,
            "ball_anneals_equal_muonc_tld": all(getattr(ball, k) == getattr(mca, k) for k in anneal)
            and ball.matrix_anneal_start == tld_start(steps) and ball.head_anneal_power == 2.0,
            "ball_lr_is_muonc_lr": ball.ball_lr_mult == mca.muonw_lr_mult == 1.0 and ball.learning_rate == mca.learning_rate,
            "law_reads_lr_max_and_muonc_lambda": abs(ball.law_ball_kappa_star - star) < 1e-12
            and ball.ball_law_weight_decay == mca.muonw_matrix_weight_decay == 0.1,
            "ball_no_muonw_no_decay": not ball.muonw and not ball.muonc,
            "k_points_differ_only_in_mult": differs(built["lawball-k0.5"].optimizer, ball) == ball_fields
            and differs(built["lawball-k1"].optimizer, ball) == ball_fields,
        }  # fmt: skip
        if not all(checks.values()):
            raise RuntimeError(f"lbt config check failed at {rung}: {checks}")
        with jax.set_mesh(mesh):
            shapes = jax.eval_shape(lambda: Transformer.init(built["lawball"].model, key=jax.random.key(0)))
        import equinox as eqx
        from levanter.utils.jax_utils import leaf_key_paths

        params = eqx.filter(shapes, lambda x: isinstance(x, jax.ShapeDtypeStruct))
        labels = jax.tree.leaves(ball.create_mask(params))
        names = jax.tree.leaves(leaf_key_paths(params))
        leaves = jax.tree.leaves(params)
        fams = {}
        for name, lab, leaf in zip(names, labels, leaves, strict=True):
            if lab not in ("muonh", "kda_beta"):
                continue
            u = law_ball.muon_update_norm(leaf.shape)
            fams[law_ball.family(name)] = {"group": lab, "shape": list(leaf.shape), "U_typ": round(u, 4),
                                           "cap_abs": round(ball.law_ball_kappa * u, 4),
                                           "cap_in_U": round(ball.law_ball_kappa, 6)}  # fmt: skip
        if not fams:
            raise RuntimeError(f"{rung}: no Muon-matrix leaves found")
        out[rung] = {
            "steps": steps, "anneal_start": tld_start(steps), "lr_max": lr_max, "muonc_lambda": mca.muonw_matrix_weight_decay,
            "kappa_star_in_U": ball.law_ball_kappa_star, "cap_in_U": ball.law_ball_kappa,
            "cap_in_U_k0.5": built["lawball-k0.5"].optimizer.law_ball_kappa,
            "cap_in_U_k1": built["lawball-k1"].optimizer.law_ball_kappa,
            "cap_in_U_at_kma_lr": kma, "cap_ratio_vs_kma": ball.law_ball_kappa / kma,
            "checks": checks, "families": fams,
        }  # fmt: skip
        log(f"lbt {rung}: lr_max {lr_max:.6g}, kappa* {ball.law_ball_kappa_star:.4f}, cap {ball.law_ball_kappa:.4f} |U_l| "
            f"(KMA-equivalent point {kma:.4f}); {len(fams)} Muon families")  # fmt: skip
    return out


def lna_config_check() -> dict:
    """Node lna: at every rung, nonsi + tl-d's schedule as the arms build it. Against nonsi it may differ only in the
    anneal fields (head and matrix powers 2, the rung's start); those fields must equal the same-commit MuonC + tl-d's;
    its group routing (which MuonH spheres learn a radius, which are frozen) must equal nonsi's leaf by leaf on the
    rung's abstract parameter tree; ``-p1`` must differ from nonsi only in the (inert) start, with the anneals off."""
    import equinox as eqx
    import jax
    import numpy as np
    from jax.sharding import AxisType, Mesh
    from levanter.utils.jax_utils import leaf_key_paths

    from experiments.grug.fast_track import belay_s7
    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.optimizer import RADIAL_FROZEN

    anneal = {"head_anneal_power", "matrix_anneal_power", "matrix_anneal_start", "matrix_anneal_continuous"}
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip

    def differs(a, b):
        return {f.name for f in dataclasses.fields(a) if getattr(a, f.name) != getattr(b, f.name)}

    out = {}
    for rung in LNA_CONTROL_INDEX:
        steps = belay_s7.RUNGS[rung][1]
        built = {}
        for variant in ("nonsi", "nonsi-tld", "nonsi-tld-p1", "muonc-tld"):
            label, extra = ladder_label(variant, 1.0, 0.1, 0.05, steps)
            expect = LNA_CONTROL_LABEL if variant == "muonc-tld" else variant
            if label != expect:
                raise RuntimeError(f"label {label} for {variant}")
            config, _ = build_config(variant, 1, steps, f"checklna-{rung}-{label}", f"{store()}/checklna/{rung}/{label}",
                                     rung, extra)  # fmt: skip
            check_recipe_assumptions(config)
            built[variant] = config
        base = built["muonc-tld"]
        for name, config in built.items():
            t, tb = config.trainer.trainer, base.trainer.trainer
            if (config.model != base.model or t.train_batch_size != tb.train_batch_size or t.num_train_steps != steps
                    or t.seed != tb.seed or sorted(config.data.components) != sorted(base.data.components)):  # fmt: skip
                raise RuntimeError(f"{rung} {name} changes the model, batch, steps, seed or eval sets")
        ns, nt, p1, mca = (built[v].optimizer for v in ("nonsi", "nonsi-tld", "nonsi-tld-p1", "muonc-tld"))
        with jax.set_mesh(mesh):
            shapes = jax.eval_shape(lambda: Transformer.init(built["nonsi"].model, key=jax.random.key(0)))
        params = eqx.filter(shapes, lambda x: isinstance(x, jax.ShapeDtypeStruct))
        names = [".".join(n) if isinstance(n, (list, tuple)) else str(n) for n in jax.tree.leaves(leaf_key_paths(params))]
        ns_labels, nt_labels = jax.tree.leaves(ns.create_mask(params)), jax.tree.leaves(nt.create_mask(params))
        radial = [n for n, lab in zip(names, nt_labels, strict=True) if lab == "muonh_radial"]
        frozen = [n for n, lab in zip(names, nt_labels, strict=True) if lab == "muonh"]
        kda_radial = [n for n, lab in zip(names, nt_labels, strict=True) if lab == "kda_beta_radial"]
        checks = {
            "differs_from_nonsi_only_in_anneals": differs(nt, ns) <= anneal and differs(nt, ns) >= {
                "head_anneal_power", "matrix_anneal_power", "matrix_anneal_start"},
            "nonsi_radius_rule_unchanged": nt.radial_muonh == ns.radial_muonh == "nonsi"
            and nt.radial_muonh_cap == ns.radial_muonh_cap == 0.0,
            "anneals_equal_muonc_tld": all(getattr(nt, k) == getattr(mca, k) for k in anneal)
            and nt.matrix_anneal_start == tld_start(steps) and nt.head_anneal_power == nt.matrix_anneal_power == 2.0
            and nt.matrix_anneal_continuous and nt.anneal_on,
            "peak_lr_equals_muonc_tld": nt.learning_rate == mca.learning_rate == ns.learning_rate,
            "routing_equals_nonsi": ns_labels == nt_labels,
            "frozen_set_is_radial_frozen": bool(frozen) and all(RADIAL_FROZEN.search(n.lower()) for n in frozen)
            and not any(RADIAL_FROZEN.search(n.lower()) for n in radial),
            "radial_and_kda_radial_present": bool(radial) and bool(kda_radial),
            "p1_is_nonsi_with_anneals_off": differs(p1, ns) <= {"matrix_anneal_start"} and not p1.anneal_on,
        }  # fmt: skip
        if not all(checks.values()):
            raise RuntimeError(f"lna config check failed at {rung}: {checks}; nonsi-tld vs nonsi {differs(nt, ns)}")
        out[rung] = {"steps": steps, "anneal_start": tld_start(steps), "lr_max": float(nt.learning_rate),
                     "radial_leaves": len(radial), "frozen_leaves": len(frozen), "kda_beta_radial_leaves": len(kda_radial),
                     "frozen": frozen, "checks": checks, "differs_from_nonsi": sorted(differs(nt, ns))}  # fmt: skip
        log(f"lna {rung}: {steps} steps, anneal start {tld_start(steps)}, {len(radial)} radial + {len(kda_radial)} "
            f"kda_beta radial leaves, frozen {frozen}")  # fmt: skip
    return out


# ---------------------------------------------------------------- node bsn (the person's speedrun test, L113)

# The five speedrun arms (plan revision 350): the recipe's MuonH control, nonsi + tl-d's schedule, plain nonsi, MuonC
# (lambda 0.1) + the same schedule, plain MuonC. MuonC's point is lna's same-commit control (lr mult 1, matrix decay
# 0.1, aux decay 0.05, default head). The schedule (head step x s(t) once more, Muon matrix angle falling as s^2 from
# round(0.79365 x steps)) is lna's / tl-d's code; at the speedrun's 3030 steps the anneal starts at update 2405, and
# at an equal-time count N it starts at round(0.79365 x N).
BSN_ARMS = ("control", "nonsi-tld", "nonsi", "muonc-tld", "muonc")
BSN_MUONC = (1.0, 0.1, 0.05)  # lr mult, matrix decay lambda, aux decay
SPEEDRUN_BUDGET_S = 480.0  # RUNBOOK.md stage 4: equal time = 480 s / the run's own s/step


def bsn_label(variant: str, steps: int) -> tuple[str, tuple[str, ...]]:
    """The arm's label and --opt-set extras, exactly as ``ladder`` builds them for this variant at ``steps``."""
    return ladder_label(variant, *BSN_MUONC, steps)


def bsn_config_check() -> dict:
    """Node bsn: the five speedrun arms as the arms build them, at the speedrun's 3030 steps and at two equal-time
    counts. nonsi + schedule may differ from plain nonsi only in the anneal fields, with the same group routing leaf by
    leaf (which MuonH spheres learn a radius, which stay frozen: nonsi's frozen set and radius rule unchanged); MuonC
    + schedule may differ from plain MuonC only in the same fields, with identical values; plain nonsi differs from
    the recipe's MuonH control only in radial_muonh*; model, batch, seed, steps and eval sets are the control's."""
    import equinox as eqx
    import jax
    import numpy as np
    from jax.sharding import AxisType, Mesh
    from levanter.utils.jax_utils import leaf_key_paths

    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.optimizer import RADIAL_FROZEN

    anneal = {"head_anneal_power", "matrix_anneal_power", "matrix_anneal_start", "matrix_anneal_continuous"}
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip

    def differs(a, b):
        return {f.name for f in dataclasses.fields(a) if getattr(a, f.name) != getattr(b, f.name)}

    out = {}
    for steps in (BASELINE_STEPS, 3010, 3050):
        built, labels = {}, {}
        for variant in BSN_ARMS:
            label, extra = bsn_label(variant, steps)
            config, _ = build_config(variant, 0, steps, f"checkbsn-{label}-n{steps}", f"{store()}/checkbsn/{label}-n{steps}",
                                     "d512", extra)  # fmt: skip
            check_recipe_assumptions(config)
            built[variant], labels[variant] = config, label
        base = built["control"]
        for name, config in built.items():
            t, tb = config.trainer.trainer, base.trainer.trainer
            if (config.model != base.model or t.train_batch_size != tb.train_batch_size or t.num_train_steps != steps
                    or t.seed != tb.seed or sorted(config.data.components) != sorted(base.data.components)):  # fmt: skip
                raise RuntimeError(f"bsn n{steps} {name} changes the model, batch, steps, seed or eval sets")
        ctrl, ns, nt, mc, mct = (built[v].optimizer for v in BSN_ARMS[:1] + ("nonsi", "nonsi-tld", "muonc", "muonc-tld"))
        with jax.set_mesh(mesh):
            shapes = jax.eval_shape(lambda: Transformer.init(built["nonsi"].model, key=jax.random.key(0)))
        params = eqx.filter(shapes, lambda x: isinstance(x, jax.ShapeDtypeStruct))
        names = [".".join(n) if isinstance(n, (list, tuple)) else str(n) for n in jax.tree.leaves(leaf_key_paths(params))]
        ns_labels, nt_labels = jax.tree.leaves(ns.create_mask(params)), jax.tree.leaves(nt.create_mask(params))
        radial = [n for n, lab in zip(names, nt_labels, strict=True) if lab == "muonh_radial"]
        frozen = [n for n, lab in zip(names, nt_labels, strict=True) if lab == "muonh"]
        kda_radial = [n for n, lab in zip(names, nt_labels, strict=True) if lab == "kda_beta_radial"]
        checks = {
            "control_is_recipe_muonh": not ctrl.muonw and not ctrl.muonc and not ctrl.anneal_on
            and not ctrl.radial_muonh,
            "nonsi_differs_from_control_only_in_radial": all(k.startswith("radial_muonh") for k in differs(ns, ctrl))
            and bool(differs(ns, ctrl)),
            "nonsi_tld_differs_from_nonsi_only_in_anneals": anneal >= differs(nt, ns) >= {
                "head_anneal_power", "matrix_anneal_power", "matrix_anneal_start"},
            "nonsi_radius_rule_unchanged": nt.radial_muonh == ns.radial_muonh == "nonsi"
            and nt.radial_muonh_cap == ns.radial_muonh_cap == 0.0,
            "routing_equals_nonsi": ns_labels == nt_labels,
            "frozen_set_is_radial_frozen": bool(frozen) and all(RADIAL_FROZEN.search(n.lower()) for n in frozen)
            and not any(RADIAL_FROZEN.search(n.lower()) for n in radial),
            "radial_and_kda_radial_present": bool(radial) and bool(kda_radial),
            "muonc_tld_differs_from_muonc_only_in_anneals": anneal >= differs(mct, mc) >= {
                "head_anneal_power", "matrix_anneal_power", "matrix_anneal_start"},
            "muonc_point_is_lna_control": mc.muonw and mc.muonc and mct.muonw and mct.muonc
            and mc.muonw_lr_mult == 1.0 and mc.muonw_matrix_weight_decay == 0.1 and mc.muonw_aux_weight_decay == 0.05
            and mc.muonw_head_lr_mult == 1.0 and labels["muonc-tld"] == LNA_CONTROL_LABEL,
            "anneals_identical_nonsi_vs_muonc": all(getattr(nt, k) == getattr(mct, k) for k in anneal)
            and nt.matrix_anneal_start == tld_start(steps) and nt.head_anneal_power == nt.matrix_anneal_power == 2.0
            and nt.matrix_anneal_continuous and nt.anneal_on and mct.anneal_on,
            "unscheduled_arms_have_anneals_off": not ns.anneal_on and not mc.anneal_on,
            "peak_lr_shared": nt.learning_rate == ns.learning_rate == ctrl.learning_rate == mct.learning_rate,
        }  # fmt: skip
        if not all(checks.values()):
            raise RuntimeError(f"bsn config check failed at {steps} steps: {checks}; nonsi-tld vs nonsi "
                               f"{differs(nt, ns)}; muonc-tld vs muonc {differs(mct, mc)}; nonsi vs control "
                               f"{differs(ns, ctrl)}")  # fmt: skip
        out[str(steps)] = {"anneal_start": tld_start(steps), "lr_max": float(nt.learning_rate), "labels": labels,
                           "radial_leaves": len(radial), "frozen_leaves": len(frozen),
                           "kda_beta_radial_leaves": len(kda_radial), "frozen": frozen, "checks": checks,
                           "nonsi_tld_vs_nonsi": sorted(differs(nt, ns)), "muonc_tld_vs_muonc": sorted(differs(mct, mc)),
                           "nonsi_vs_control": sorted(differs(ns, ctrl))}  # fmt: skip
        log(f"bsn n{steps}: anneal start {tld_start(steps)}, {len(radial)} radial + {len(kda_radial)} kda_beta radial "
            f"leaves, frozen {frozen}")  # fmt: skip
    return out


# Node bnt: nonsi + tl-d's speedrun step-size grid, (matrix LR mult, radius-rate mult). The centre (1, 1) is bsn's
# arm (index-bsn), reused; the plan's five cells, then the outward step on each axis (sent ahead, read separately).
SQRT2 = math.sqrt(2.0)
BNT_CENTRE = (1.0, 1.0)
BNT_PLAN_CELLS = ((math.sqrt(0.5), 1.0), (SQRT2, 1.0), (2.0, 1.0), (1.0, 0.5), (1.0, 2.0))
BNT_EXT_CELLS = ((0.5, 1.0), (2.0 * SQRT2, 1.0), (1.0, 0.25), (1.0, 4.0))


def bnt_label(cell: tuple[float, float], steps: int = BASELINE_STEPS) -> tuple[str, tuple[str, ...]]:
    """The ladder arm's label and extras for a bnt cell (the centre gives bsn's ``nonsi-tld`` exactly)."""
    return ladder_label("nonsi-tld", *BSN_MUONC, steps, radial_lr_mult=cell[0], rho_lr_mult=cell[1])


def bnt_config_check() -> dict:
    """Node bnt: every cell's config as its ladder arm builds it. Each differs from bsn's nonsi + schedule (the centre)
    only in radial_lr_mult / radial_rho_lr_mult, with the cell's values; the group routing leaf by leaf (nonsi's
    frozen set and radius rule), the anneals, model, batch, steps, seed and eval sets are the centre's."""
    import equinox as eqx
    import jax
    import numpy as np
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track.model import Transformer

    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip

    def differs(a, b):
        return {f.name for f in dataclasses.fields(a) if getattr(a, f.name) != getattr(b, f.name)}

    steps = BASELINE_STEPS
    centre_label, centre_extra = bnt_label(BNT_CENTRE)
    if (centre_label, centre_extra) != bsn_label("nonsi-tld", steps):
        raise RuntimeError(f"bnt centre {centre_label} {centre_extra} is not bsn's nonsi-tld {bsn_label('nonsi-tld', steps)}")
    centre, _ = build_config("nonsi-tld", 0, steps, f"checkbnt-{centre_label}", f"{store()}/checkbnt/{centre_label}",
                             "d512", centre_extra)  # fmt: skip
    with jax.set_mesh(mesh):
        shapes = jax.eval_shape(lambda: Transformer.init(centre.model, key=jax.random.key(0)))
    params = eqx.filter(shapes, lambda x: isinstance(x, jax.ShapeDtypeStruct))
    centre_mask = jax.tree.leaves(centre.optimizer.create_mask(params))
    out = {"centre": {"label": centre_label, "extra": list(centre_extra)}}
    for cell in (*BNT_PLAN_CELLS, *BNT_EXT_CELLS):
        label, extra = bnt_label(cell)
        config, _ = build_config("nonsi-tld", 0, steps, f"checkbnt-{label}", f"{store()}/checkbnt/{label}", "d512", extra)
        check_recipe_assumptions(config)
        opt, t, tc = config.optimizer, config.trainer.trainer, centre.trainer.trainer
        want = {k for k, v in (("radial_lr_mult", cell[0]), ("radial_rho_lr_mult", cell[1])) if v != 1.0}
        checks = {
            "same_model_batch_steps_seed_evals": config.model == centre.model
            and t.train_batch_size == tc.train_batch_size and t.num_train_steps == steps == tc.num_train_steps
            and t.seed == tc.seed and sorted(config.data.components) == sorted(centre.data.components),
            "differs_only_in_step_sizes": differs(opt, centre.optimizer) == want,
            "values": opt.radial_lr_mult == cell[0] and opt.radial_rho_lr_mult == cell[1],
            "routing_equals_centre": jax.tree.leaves(opt.create_mask(params)) == centre_mask,
            "nonsi_and_anneals": opt.radial_muonh == "nonsi" and opt.anneal_on
            and opt.matrix_anneal_start == tld_start(steps) and opt.head_anneal_power == opt.matrix_anneal_power == 2.0,
        }  # fmt: skip
        if not all(checks.values()):
            raise RuntimeError(f"bnt config check failed for {label}: {checks}; differs {differs(opt, centre.optimizer)}")
        out[label] = {"cell": cell, "extra": list(extra), "checks": checks,
                      "peak_matrix_lr": opt.learning_rate * cell[0],
                      "peak_radius_lr": opt.learning_rate * cell[0] * cell[1]}  # fmt: skip
        log(f"bnt {label}: differs from the centre in {sorted(want)}; peak matrix LR {opt.learning_rate * cell[0]:.5g}")
    return out


# Node bnr: nonsi + tl-d's initial radius r0 at the speedrun (LR x1, radius rate x1): every learned-radius sphere's
# init times r0_mult. The centre (r0 x1) is bsn's arm (index-bsn), reused; the plan's three cells, then the outward
# step on each side (sent ahead, read separately, as bnt's outward cells).
BNR_PLAN_R0 = (0.5, math.sqrt(0.5), SQRT2)
BNR_EXT_R0 = (0.25, 2.0)
# Node bn3: bnr's edge rule (x2 the best cell on seeds 0-2, at the r0 axis's edge): the next two outward points.
BN3_R0 = (2.0 * SQRT2, 4.0)


def bnr_label(r0: float, steps: int = BASELINE_STEPS) -> tuple[str, tuple[str, ...]]:
    """The ladder arm's label and extras for a bnr cell (r0 x1 gives bsn's ``nonsi-tld`` exactly)."""
    return ladder_label("nonsi-tld", *BSN_MUONC, steps, r0_mult=r0)


def bnr_config_check(r0s: tuple[float, ...] = (*BNR_PLAN_R0, *BNR_EXT_R0)) -> dict:
    """Node bnr: every r0 cell's config as its ladder arm builds it differs from bsn's nonsi + schedule (the centre)
    only in ``radial_r0_mult``, with the same group routing leaf by leaf (nonsi's frozen set, the head, the Adam
    groups), anneals, model, batch, steps, seed and eval sets. Then the real d512 init on CPU, through the same
    ``scale_initial_params`` train.py's ``initial_state`` calls: per family, the init norm over the centre's is r0 on
    every learned-radius family and exactly 1 on every frozen MuonH family, the head and the Adam groups."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import AxisType, Mesh
    from levanter.utils.jax_utils import leaf_key_paths

    from experiments.grug.fast_track.law_ball import family
    from experiments.grug.fast_track.model import Transformer

    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip

    def differs(a, b):
        return {f.name for f in dataclasses.fields(a) if getattr(a, f.name) != getattr(b, f.name)}

    steps = BASELINE_STEPS
    centre_label, centre_extra = bnr_label(1.0)
    if (centre_label, centre_extra) != bsn_label("nonsi-tld", steps):
        raise RuntimeError(f"bnr centre {centre_label} {centre_extra} is not bsn's nonsi-tld")
    centre, _ = build_config("nonsi-tld", 0, steps, f"checkbnr-{centre_label}", f"{store()}/checkbnr/{centre_label}",
                             "d512", centre_extra)  # fmt: skip
    with jax.set_mesh(mesh):
        shapes = jax.eval_shape(lambda: Transformer.init(centre.model, key=jax.random.key(0)))
    params = eqx.filter(shapes, lambda x: isinstance(x, jax.ShapeDtypeStruct))
    centre_mask = jax.tree.leaves(centre.optimizer.create_mask(params))
    names = [str(n) for n in jax.tree.leaves(leaf_key_paths(params))]
    if len(names) != len(centre_mask):
        raise RuntimeError(f"name/label counts differ: {len(names)} {len(centre_mask)}")

    def init_sq(opt):
        # per-leaf sum of squares of the scaled init (a small output; the init itself stays inside the jit)
        def f(key):
            model = Transformer.init(centre.model, key=key)
            model = opt.scale_initial_params(model)
            arrays = eqx.filter(model, eqx.is_array)
            return [jnp.sum(jnp.square(x.astype(jnp.float32))) for x in jax.tree.leaves(arrays)]

        with jax.set_mesh(mesh):
            return [float(v) for v in jax.device_get(jax.jit(f)(jax.random.key(0)))]

    centre_sq = init_sq(centre.optimizer)
    if len(centre_sq) != len(names):
        raise RuntimeError(f"init leaves {len(centre_sq)} != names {len(names)}")
    learned = ("muonh_radial", "kda_beta_radial")
    fam_label: dict = {}
    for name, lab in zip(names, centre_mask, strict=True):
        fam_label.setdefault(family(name), set()).add(lab)

    def by_family(sq):
        out: dict = {}
        for name, v in zip(names, sq, strict=True):
            out[family(name)] = out.get(family(name), 0.0) + v
        return {k: math.sqrt(v) for k, v in out.items()}

    centre_fam = by_family(centre_sq)
    out = {"centre": {"label": centre_label, "extra": list(centre_extra),
                      "init_norm_by_family": centre_fam,
                      "family_groups": {k: sorted(v) for k, v in fam_label.items()}}}  # fmt: skip
    for r0 in r0s:
        label, extra = bnr_label(r0)
        config, _ = build_config("nonsi-tld", 0, steps, f"checkbnr-{label}", f"{store()}/checkbnr/{label}", "d512", extra)
        check_recipe_assumptions(config)
        opt, t, tc = config.optimizer, config.trainer.trainer, centre.trainer.trainer
        sq = init_sq(opt)
        leaf_ratio_ok, scaled, kept = True, set(), set()
        for name, lab, a, b in zip(names, centre_mask, sq, centre_sq, strict=True):
            want = r0 if lab in learned else 1.0
            got = math.sqrt(a / b) if b > 0 else (1.0 if a == 0 else float("inf"))
            if abs(got - want) > 1e-5 * want or (lab not in learned and a != b):
                leaf_ratio_ok = False
                log(f"bnr {label}: leaf {name} ({lab}) init norm ratio {got} != {want}")
            (scaled if lab in learned else kept).add(lab)
        fam = by_family(sq)
        checks = {
            "same_model_batch_steps_seed_evals": config.model == centre.model
            and t.train_batch_size == tc.train_batch_size and t.num_train_steps == steps == tc.num_train_steps
            and t.seed == tc.seed and sorted(config.data.components) == sorted(centre.data.components),
            "differs_only_in_r0": differs(opt, centre.optimizer) == {"radial_r0_mult"},
            "value": opt.radial_r0_mult == r0 and opt.radial_lr_mult == 1.0 and opt.radial_rho_lr_mult == 1.0,
            "routing_equals_centre": jax.tree.leaves(opt.create_mask(params)) == centre_mask,
            "nonsi_and_anneals": opt.radial_muonh == "nonsi" and opt.anneal_on
            and opt.matrix_anneal_start == tld_start(steps) and opt.head_anneal_power == opt.matrix_anneal_power == 2.0,
            "init_learned_scaled_others_bitwise": leaf_ratio_ok,
            "head_and_frozen_kept": {"adamh", "muonh"} <= kept and set(learned) <= scaled,
        }  # fmt: skip
        if not all(checks.values()):
            raise RuntimeError(f"bnr config check failed for {label}: {checks}; differs {differs(opt, centre.optimizer)}")
        out[label] = {"r0": r0, "extra": list(extra), "checks": checks,
                      "init_norm_ratio_by_family": {k: fam[k] / centre_fam[k] for k in fam if centre_fam[k] > 0}}
        log(f"bnr {label}: only radial_r0_mult differs; learned-radius leaves x{r0:.4g}, every other leaf bitwise")
    return out


# Node bsb (L138): the law-cap no-decay ball (lbx's code, ``lawball``) at the d512 speedrun, at the caps equivalent to
# MuonC + tl-d's lambda 0.2 and 0.4 equilibria. lbx's law cap is kappa_mult 0.7071 x sqrt(39 e_max / (2 x 0.1)) |U_l|,
# MuonC lambda 0.1's equilibrium in the campaign's calibration (L103/L104/L109/L110); the same law at lambda gives
# kappa_mult 0.7071 x sqrt(0.1 / lambda): 0.5 at lambda 0.2 and 0.35355 at lambda 0.4. Bar: MuonC + tl-d at lambda
# 0.4 (and 0.2, the per-cap partner), LR x1, aux decay 0.05.
BSB_LAMBDAS = (0.2, 0.4)
BSB_KAPPA_MULT = {0.2: 0.5, 0.4: math.sqrt(0.125)}  # = LAWBALL_KAPPA_MULT x sqrt(0.1 / lambda), the arms' flag values


def bsb_labels(steps: int = BASELINE_STEPS) -> dict:
    """cell name -> (variant, label, extras) as the bsb arms build them."""
    out = {}
    for lam in BSB_LAMBDAS:
        label, extra = ladder_label("lawball", 1.0, 0.1, 0.1, steps, 1.0, BSB_KAPPA_MULT[lam])
        out[f"ball_l{lam:g}"] = ("lawball", label, extra)
        label, extra = ladder_label("muonc-tld", 1.0, lam, 0.05, steps)
        out[f"muonc_l{lam:g}"] = ("muonc-tld", label, extra)
    return out


def bsb_config_check() -> dict:
    """Node bsb: the two speedrun ball cells and the MuonC + tl-d cells as their arms build them. Each ball's cap must
    equal lbx's law (0.7071 sqrt(39 e_max / (2 lambda)) |U_l|, recomputed here independently of the optimizer) at the
    cell's lambda, its LR must be MuonC's (x1), its anneals MuonC + tl-d's, no decay, and the two ball cells may differ
    only in ``ball_kappa_mult``. Then the real d512 init on CPU: every Muon-group slice's init norm over its cap,
    per family (a slice that starts above its cap is projected onto it by the first update). Also lbx/lbt's d512
    ladder law cap, for reference."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import AxisType, Mesh
    from levanter.utils.jax_utils import leaf_key_paths

    from experiments.grug.fast_track import law_ball
    from experiments.grug.fast_track.model import Transformer

    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip

    def differs(a, b):
        return {f.name for f in dataclasses.fields(a) if getattr(a, f.name) != getattr(b, f.name)}

    steps = BASELINE_STEPS
    built = {}
    for name, (variant, label, extra) in bsb_labels(steps).items():
        config, _ = build_config(variant, 0, steps, f"checkbsb-{label}", f"{store()}/checkbsb/{label}", "d512", extra)
        check_recipe_assumptions(config)
        built[name] = (label, extra, config)
    bar = built["muonc_l0.4"][2]
    anneal = ("head_anneal_power", "matrix_anneal_power", "matrix_anneal_start", "matrix_anneal_continuous")
    lr_max = float(bar.optimizer.learning_rate)
    out: dict = {"steps": steps, "anneal_start": tld_start(steps), "lr_max": lr_max, "cells": {}}
    for name, (label, extra, config) in built.items():
        t, tb = config.trainer.trainer, bar.trainer.trainer
        same = (config.model == bar.model and t.train_batch_size == tb.train_batch_size and t.num_train_steps == steps
                and t.seed == tb.seed and sorted(config.data.components) == sorted(bar.data.components))  # fmt: skip
        if not same:
            raise RuntimeError(f"bsb {name} changes the model, batch, steps, seed or eval sets")
        opt = config.optimizer
        row = {"label": label, "extra": list(extra), "learning_rate": float(opt.learning_rate)}
        if name.startswith("ball_"):
            lam = float(name.removeprefix("ball_l"))
            law = LAWBALL_KAPPA_MULT * math.sqrt(39.0 * lr_max * 1.0 / (2.0 * lam))  # independent of law_ball.py
            checks = {
                "cap_is_law_at_lambda": abs(opt.law_ball_kappa - law) < 1e-9 * law,
                "kappa_mult": abs(opt.ball_kappa_mult - BSB_KAPPA_MULT[lam]) < 1e-12,
                "ball_lr_is_muonc_lr": opt.ball_lr_mult == 1.0 and opt.learning_rate == bar.optimizer.learning_rate
                and bar.optimizer.muonw_lr_mult == 1.0,
                "anneals_equal_muonc_tld": all(getattr(opt, k) == getattr(bar.optimizer, k) for k in anneal)
                and opt.matrix_anneal_start == tld_start(steps),
                "no_decay_no_muonw": not opt.muonw and not opt.muonc and opt.radial_muonh is None,
            }  # fmt: skip
            row.update(lam_equiv=lam, kappa_mult=opt.ball_kappa_mult, kappa_star_l01=opt.law_ball_kappa_star,
                       cap_in_U=opt.law_ball_kappa, cap_in_U_law=law, checks=checks)  # fmt: skip
        else:
            lam = float(name.removeprefix("muonc_l"))
            checks = {"muonc_lambda": opt.muonc and opt.muonw_matrix_weight_decay == lam
                      and opt.muonw_aux_weight_decay == 0.05 and opt.muonw_lr_mult == 1.0,
                      "anneals": opt.matrix_anneal_start == tld_start(steps) and opt.head_anneal_power == 2.0}
            row.update(checks=checks)
        if not all(checks.values()):
            raise RuntimeError(f"bsb config check failed for {name}: {checks}")
        out["cells"][name] = row
    b2, b4 = built["ball_l0.2"][2].optimizer, built["ball_l0.4"][2].optimizer
    if differs(b2, b4) != {"ball_kappa_mult"}:
        raise RuntimeError(f"the two ball cells differ in {differs(b2, b4)}")
    # lbx/lbt's d512 ladder law cap (kappa_mult 0.7071 at lambda 0.1), for reference only.
    from experiments.grug.fast_track import belay_s7

    lsteps = belay_s7.RUNGS["d512"][1]
    llabel, lextra = ladder_label("lawball", 1.0, 0.1, 0.1, lsteps)
    lcfg, _ = build_config("lawball", 1, lsteps, f"checkbsb-ladder-{llabel}", f"{store()}/checkbsb/ladder", "d512", lextra)
    out["lbx_d512_ladder"] = {"steps": lsteps, "lr_max": float(lcfg.optimizer.learning_rate),
                              "cap_in_U": lcfg.optimizer.law_ball_kappa}  # fmt: skip

    # Real d512 init on CPU: per Muon-group slice, init norm and cap (code and independent formula).
    with jax.set_mesh(mesh):
        shapes = jax.eval_shape(lambda: Transformer.init(bar.model, key=jax.random.key(0)))
    params = eqx.filter(shapes, lambda x: isinstance(x, jax.ShapeDtypeStruct))
    names = [str(n) for n in jax.tree.leaves(leaf_key_paths(params))]
    masks = jax.tree.leaves(b2.create_mask(params))
    leaves = jax.tree.leaves(params)

    def f(key):
        model = b2.scale_initial_params(Transformer.init(bar.model, key=key))
        arrays = jax.tree.leaves(eqx.filter(model, eqx.is_array))
        return [jnp.sqrt(jnp.sum(jnp.square(x.astype(jnp.float32)), axis=law_ball.slice_axes(x))) if x.ndim >= 2
                else jnp.zeros(()) for x in arrays]  # fmt: skip

    with jax.set_mesh(mesh):
        init_norms = [np.asarray(v, dtype=np.float64).reshape(-1) for v in jax.device_get(jax.jit(f)(jax.random.key(0)))]
    if len(init_norms) != len(names):
        raise RuntimeError(f"init leaves {len(init_norms)} != names {len(names)}")
    fams: dict = {}
    worst = 0.0
    cap_sq = {k: 0.0 for k in ("ball_l0.2", "ball_l0.4")}
    for name, lab, leaf, norms in zip(names, masks, leaves, init_norms, strict=True):
        if lab not in ("muonh", "kda_beta"):
            continue
        fan_in, fan_out = int(leaf.shape[-2]), int(leaf.shape[-1])
        n = int(np.prod(leaf.shape[1:-2])) if leaf.ndim > 2 else 1
        u_formula = math.sqrt(n * min(fan_in, fan_out) * max(1.0, fan_out / fan_in))
        u_code = law_ball.muon_update_norm(leaf.shape)
        worst = max(worst, abs(u_code / u_formula - 1.0))
        row = fams.setdefault(law_ball.family(name), {"group": lab, "shape": list(leaf.shape), "U": u_code,
                                                      "init_norms": []})  # fmt: skip
        row["init_norms"].extend(norms.tolist())
        for cell in cap_sq:
            cap_sq[cell] += norms.size * (built[cell][2].optimizer.law_ball_kappa * u_code) ** 2
    for fam, row in fams.items():
        init = row.pop("init_norms")
        for cell in cap_sq:
            cap = built[cell][2].optimizer.law_ball_kappa * row["U"]
            row[f"cap_{cell}"] = cap
            row[f"init_over_cap_{cell}_min"] = min(init) / cap
            row[f"init_over_cap_{cell}_max"] = max(init) / cap
        row["slices"] = len(init)
    out["families"] = fams
    out["cap_total"] = {cell: math.sqrt(v) for cell, v in cap_sq.items()}
    out["max_rel_diff_U_code_vs_formula"] = worst
    if worst > 0.01 or not fams:
        raise RuntimeError(f"bsb: per-slice |U| differs from the formula by {worst} (or no Muon families)")
    log(f"bsb: lr_max {lr_max:.6g}; caps " + ", ".join(f"{c} {out['cells'][c]['cap_in_U']:.4f} |U_l|" for c in cap_sq)
        + f"; lbx d512 ladder {out['lbx_d512_ladder']['cap_in_U']:.4f} |U_l| at lr_max {out['lbx_d512_ladder']['lr_max']:.6g}")
    return out


def bsn_eqtime(args) -> None:
    """Node bsn Stage B on one 8xH100 node, back to back: the five arms at equal data (3030 steps, the speedrun's
    baseline command), then each arm again at equal time, N = round(480 s / its own s/step on this node) with its
    whole schedule (LR decay, and for the scheduled arms the anneal start) fitted to N; an arm whose N is 3030 reuses
    its equal-data run. This is bse's revision-230 rule (every arm, the control included, read at the step reached at
    480 s of its own measured time), RUNBOOK.md stage 4's count. The comparison is against the recipe's MuonH control,
    not MuonW. The node's read (``bsn-read``) pairs the seeds; this arm leaves its summary in ``LAD_INDEX``."""
    kind, _ = detect_hardware()
    if kind != "H100":
        raise SystemExit("bsn's equal-time stage needs H100 timing (one 8xH100 node)")
    seed = args.seed
    shift = seed % len(BSN_ARMS)
    order = list(BSN_ARMS[shift:] + BSN_ARMS[:shift])  # rotate the control's position across seeds
    span = 1.0 / (2 * len(order))
    eqdata, eqtime, counts = {}, {}, {}
    for i, name in enumerate(order):
        label, extra = bsn_label(name, BASELINE_STEPS)
        eqdata[name] = train_child(name, seed, BASELINE_STEPS, f"bse-{label}-s{seed}-n{BASELINE_STEPS}", span * i, span,
                                   rung="d512", extra_opt=extra)  # fmt: skip
    for i, name in enumerate(order):
        n = int(round(SPEEDRUN_BUDGET_S / eqdata[name]["step_time_s"]))
        counts[name] = n
        log(f"equal time: {name} {eqdata[name]['step_time_s']:.5f} s/step on this node -> {n} steps in 480 s")
        if n == BASELINE_STEPS:
            eqtime[name] = eqdata[name]
            continue
        label, extra = bsn_label(name, n)
        eqtime[name] = train_child(name, seed, n, f"bse-{label}-s{seed}-n{n}", 0.5 + span * i, span, rung="d512",
                                   extra_opt=extra)  # fmt: skip
    keep = ("paloma_macro_loss", "paloma_macro_bpb", "step_time_s", "train_wall_s", "tokens_per_second", "num_steps",
            "train_loss_last50", "family_radius_ratio", "tracking_url", "wandb_id", "hardware", "resumed", "tag",
            "early_train_loss", "optimizer")  # fmt: skip
    entry = {
        "seed": seed, "order": order, "hardware": kind, "loop_run_id": os.environ.get("LOOP_RUN_ID"),
        "budget_s": SPEEDRUN_BUDGET_S, "equal_time_steps": counts,
        "equal_data": {k: {f: v.get(f) for f in keep} for k, v in eqdata.items()},
        "equal_time": {k: {f: v.get(f) for f in keep} for k, v in eqtime.items()},
    }  # fmt: skip
    try:
        write_json(f"{LAD_INDEX}/bsn-eqtime-s{seed}.json", entry)
    except Exception as exc:  # noqa: BLE001
        log(f"could not write the bsn index entry: {exc!r}")
        raise
    c_d, c_t = eqdata["control"], eqtime["control"]
    metrics = {
        "seed": seed, "hardware_h100": 1.0,
        "control_paloma_macro_loss": c_d["paloma_macro_loss"],
        "control_equal_time_paloma_macro_loss": c_t["paloma_macro_loss"],
        "control_step_time_s": c_d["step_time_s"],
        "control_diff_vs_belay_baseline": c_d["paloma_macro_loss"] - BASELINE_PALOMA_MACRO,
    }  # fmt: skip
    for name in order:
        d, t = eqdata[name], eqtime[name]
        metrics[f"{name}/equal_data_paloma_macro_loss"] = d["paloma_macro_loss"]
        metrics[f"{name}/equal_time_paloma_macro_loss"] = t["paloma_macro_loss"]
        metrics[f"{name}/equal_time_steps"] = counts[name]
        metrics[f"{name}/step_time_s"] = d["step_time_s"]
        metrics[f"{name}/equal_time_step_time_s"] = t["step_time_s"]
        metrics[f"{name}/equal_time_train_time_s"] = counts[name] * t["step_time_s"]
        if name != "control":
            metrics[f"{name}/equal_data_diff_vs_control"] = d["paloma_macro_loss"] - c_d["paloma_macro_loss"]
            metrics[f"{name}/equal_time_diff_vs_control"] = t["paloma_macro_loss"] - c_t["paloma_macro_loss"]
            metrics[f"{name}/step_time_change"] = d["step_time_s"] / c_d["step_time_s"] - 1
    for when, runs in (("equal_data", eqdata), ("equal_time", eqtime)):
        gain_n = runs["nonsi-tld"]["paloma_macro_loss"] - runs["nonsi"]["paloma_macro_loss"]
        gain_c = runs["muonc-tld"]["paloma_macro_loss"] - runs["muonc"]["paloma_macro_loss"]
        metrics[f"{when}/schedule_gain_on_nonsi"] = gain_n
        metrics[f"{when}/schedule_gain_on_muonc"] = gain_c
        metrics[f"{when}/schedule_gain_muonc_minus_nonsi"] = gain_c - gain_n
    metrics["paloma_macro_loss"] = metrics["validation_loss"] = eqtime["nonsi-tld"]["paloma_macro_loss"]
    metrics["paloma_macro_loss_diff_nonsi_tld_vs_control_equal_time"] = metrics["nonsi-tld/equal_time_diff_vs_control"]
    metrics["tokens_per_second"] = eqdata["nonsi-tld"]["tokens_per_second"]
    state = {}
    for name in order:
        state.update(radius_state(eqdata[name], "" if name == "nonsi-tld" else f"{name}/"))
    urls = {f"{k}-equal-data": v["tracking_url"] for k, v in eqdata.items()}
    urls.update({f"{k}-equal-time": v["tracking_url"] for k, v in eqtime.items()})
    write_result(metrics, state, eqtime["nonsi-tld"]["tracking_url"], {"tracking_urls": urls, "bsn_entry": entry})


def check(args) -> None:
    """Unit tests, then each variant's config built the way a training arm does (eval-set records included), on CPU."""
    tests = unit_tests()
    os.environ.setdefault("MARIN_PREFIX", DATA_PREFIX)
    report = {}
    for variant in VARIANT_OPT_SETS:
        config, kwargs = build_config(variant, 0, BASELINE_STEPS, f"check-{variant}", f"{store()}/check/{variant}")
        opt = config.optimizer
        report[variant] = {
            "model": check_recipe_assumptions(config),
            "num_train_steps": config.trainer.trainer.num_train_steps,
            "train_batch_size": config.trainer.trainer.train_batch_size,
            "optimizer": {
                f.name: getattr(opt, f.name)
                for f in dataclasses.fields(opt)
                if isinstance(getattr(opt, f.name), (int, float, str, bool, type(None)))
            },
            "eval_components": sorted(config.data.components),
            "train_cache": kwargs.get("train_cache_dir"),
        }
    # bs2: the GB200 layout override and the per-attempt checkpoint path, on the control's config.
    config, _ = build_config("control", 0, BASELINE_STEPS, "check-gb200", f"{store()}/check/gb200")
    gb = localize(fit_hardware(config, "GB200"), sub="check-gb200", wandb_name="x", wandb_id="x", checkpoint_dir="checkpoints-attempt-x")
    same = fit_hardware(config, "H100")
    gb_ok = (
        gb.trainer.expert_axis_size == 4
        and gb.trainer.replica_axis_size == 1
        and gb.resources.device.count == 4
        and gb.resources.device.variant == "GB200"
        and gb.trainer.trainer.train_batch_size == config.trainer.trainer.train_batch_size
        and gb.trainer.trainer.num_train_steps == config.trainer.trainer.num_train_steps
        and gb.model == config.model
        and gb.optimizer == config.optimizer
        and gb.trainer.trainer.checkpointer.base_path.endswith("check-gb200/checkpoints-attempt-x")
        and same is config
    )
    report["gb200_layout"] = {
        "ok": gb_ok,
        "h100_expert_axis": config.trainer.expert_axis_size,
        "h100_replica_axis": config.trainer.replica_axis_size,
        "gb200_expert_axis": gb.trainer.expert_axis_size,
        "num_experts": getattr(config.model, "num_experts", None),
        "vocab_size": config.model.vocab_size,
        "step0_reference": math.log(config.model.vocab_size),
    }
    if not gb_ok:
        raise RuntimeError(f"GB200 layout override is wrong: {report['gb200_layout']}")
    base = {k: v for k, v in report["control"]["optimizer"].items() if not k.startswith("radial_muonh")}
    for variant in ("softcap", "nonsi"):
        other = {k: v for k, v in report[variant]["optimizer"].items() if not k.startswith("radial_muonh")}
        if other != base:
            raise RuntimeError(f"{variant} changes more than radial_muonh: {set(other.items()) ^ set(base.items())}")
    if getattr(args, "lad", False):
        report["lad"] = lad_config_check()
    if getattr(args, "lad4", False):
        report["lad4"] = lad4_config_check()
    if getattr(args, "ltd", False):
        report["ltd"] = ltd_config_check()
    if getattr(args, "lmca", False):
        report["lmca"] = lmca_config_check()
    if getattr(args, "lwh", False):
        report["lwh"] = lwh_config_check()
    if getattr(args, "lmc", False):
        report["lmc"] = lwh_config_check("muonc", 0.1)
    if getattr(args, "d5s0", False):
        report["d5s0"] = d5s0_config_check()
    if getattr(args, "l16", False):
        report["l16"] = l16_config_check()
    if getattr(args, "lbt", False):
        report["lbt"] = lbt_config_check()
    if getattr(args, "lbx", False):
        report["lbx"] = lbt_config_check(("d1024", "d1280"))
    if getattr(args, "lna", False):
        report["lna"] = lna_config_check()
    if getattr(args, "bsn", False):
        report["bsn"] = bsn_config_check()
    if getattr(args, "bnt", False):
        report["bnt"] = bnt_config_check()
    if getattr(args, "bnr", False):
        report["bnr"] = bnr_config_check()
    if getattr(args, "bn3", False):
        report["bn3"] = bnr_config_check(BN3_R0)
    if getattr(args, "bsb", False):
        report["bsb"] = bsb_config_check()
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    (run_dir() / "config-check.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    metrics = {
        **tests,
        "configs_built": len(VARIANT_OPT_SETS),
        "gb200_layout_ok": float(report["gb200_layout"]["ok"]),
        **({"l16_configs_ok": float(len(report["l16"]) == len(L16_POINTS))} if "l16" in report else {}),
        **({f"lbt_{rung}_{k}": report["lbt"][rung][k] for rung in ("d512", "d768")
            for k in ("lr_max", "kappa_star_in_U", "cap_in_U", "cap_ratio_vs_kma")} if "lbt" in report else {}),
        **({"lbt_kma_equivalent_cap_in_U": report["lbt"]["kma_equivalent_cap_in_U"]} if "lbt" in report else {}),
        **({f"lbx_{rung}_{k}": report["lbx"][rung][k] for rung in ("d1024", "d1280")
            for k in ("lr_max", "kappa_star_in_U", "cap_in_U", "cap_ratio_vs_kma", "steps", "anneal_start")}
           if "lbx" in report else {}),
        **({f"lbx_{rung}_muon_families": len(report["lbx"][rung]["families"]) for rung in ("d1024", "d1280")}
           if "lbx" in report else {}),
        **({f"lna_{rung}_{k}": report["lna"][rung][k] for rung in LNA_CONTROL_INDEX
            for k in ("steps", "anneal_start", "radial_leaves", "frozen_leaves", "kda_beta_radial_leaves")}
           if "lna" in report else {}),
        **({"lna_checks_pass": float(all(all(report["lna"][r]["checks"].values()) for r in LNA_CONTROL_INDEX))}
           if "lna" in report else {}),
        **({f"bsn_n{n}_{k}": report["bsn"][n][k] for n in report["bsn"]
            for k in ("anneal_start", "radial_leaves", "frozen_leaves", "kda_beta_radial_leaves")} if "bsn" in report else {}),
        **({"bsn_checks_pass": float(all(all(v["checks"].values()) for v in report["bsn"].values()))}
           if "bsn" in report else {}),
        **({"bnt_checks_pass": float(all(all(v["checks"].values()) for k, v in report["bnt"].items() if k != "centre")),
            "bnt_cells_checked": len(report["bnt"]) - 1} if "bnt" in report else {}),
        **({"bnr_checks_pass": float(all(all(v["checks"].values()) for k, v in report["bnr"].items() if k != "centre")),
            "bnr_cells_checked": len(report["bnr"]) - 1} if "bnr" in report else {}),
        **({"bn3_checks_pass": float(all(all(v["checks"].values()) for k, v in report["bn3"].items() if k != "centre")),
            "bn3_cells_checked": len(report["bn3"]) - 1} if "bn3" in report else {}),
        **({"bsb_checks_pass": float(all(all(c["checks"].values()) for c in report["bsb"]["cells"].values())),
            "bsb_lr_max": report["bsb"]["lr_max"], "bsb_lbx_ladder_lr_max": report["bsb"]["lbx_d512_ladder"]["lr_max"],
            "bsb_lbx_ladder_cap_in_U": report["bsb"]["lbx_d512_ladder"]["cap_in_U"],
            "bsb_muon_families": len(report["bsb"]["families"]),
            "bsb_max_rel_diff_U": report["bsb"]["max_rel_diff_U_code_vs_formula"],
            **{f"bsb_{c}_cap_in_U": report["bsb"]["cells"][c]["cap_in_U"] for c in ("ball_l0.2", "ball_l0.4")},
            **{f"bsb_{c}_cap_total": v for c, v in report["bsb"]["cap_total"].items()},
            **{f"bsb_{c}_init_over_cap_min": min(f[f"init_over_cap_{c}_min"] for f in report["bsb"]["families"].values())
               for c in ("ball_l0.2", "ball_l0.4")},
            **{f"bsb_{c}_init_over_cap_max": max(f[f"init_over_cap_{c}_max"] for f in report["bsb"]["families"].values())
               for c in ("ball_l0.2", "ball_l0.4")}} if "bsb" in report else {}),
        "eval_components": len(report["control"]["eval_components"]),
        "paloma_components": sum("paloma" in c for c in report["control"]["eval_components"]),
    }
    write_result(metrics, {}, "", {"report": "config-check.json"})
    if tests["pytest_exit"] != 0 or tests["passed"] == 0:
        raise SystemExit(f"unit tests failed: {tests}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pair")
    p.add_argument("--variant", choices=tuple(v for v in VARIANTS if v != "control"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p = sub.add_parser("single")
    p.add_argument("--variant", choices=tuple(VARIANT_OPT_SETS), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--num-steps", type=int, default=BASELINE_STEPS)
    p = sub.add_parser("run-one")
    p.add_argument("--variant", choices=tuple(VARIANT_OPT_SETS), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--num-steps", type=int, default=BASELINE_STEPS)
    p.add_argument("--tag", required=True)
    p.add_argument("--fraction-base", type=float, default=0.0)
    p.add_argument("--fraction-span", type=float, default=1.0)
    p.add_argument("--rung", default="d512")
    p.add_argument("--opt-extra", action="append", default=[])
    p.add_argument("--grad-accum", type=int, default=None, help="node l16: d1280 microbatches (default 4)")
    p.add_argument("--stop-after", type=int, default=None, help="node l16 smoke: stop after this many steps")
    p.add_argument("--smoke-eval", action="store_true", help="q0160 smoke: keep the end-of-run eval and checkpoint")
    p.add_argument("--max-step-s", type=float, default=None, help="node l16: stop if steps 10-60 are slower")
    p = sub.add_parser("seedset")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--stage-b", action="store_true")
    p = sub.add_parser("check")
    p.add_argument("--lad", action="store_true", help="node lad: also build the ladder rungs' configs")
    p.add_argument("--lad4", action="store_true", help="node lad4: also build all four rungs' lad4 configs")
    p.add_argument("--ltd", action="store_true", help="node ltd: also build all four rungs' tl-d configs")
    p.add_argument("--lmca", action="store_true", help="node lmca: also build all four rungs' MuonC + anneal configs")
    p.add_argument("--lwh", action="store_true", help="node lwh: also build every rung's head-tuned MuonW config")
    p.add_argument("--lmc", action="store_true", help="node lmc: also build every rung's head-scaled MuonC config")
    p.add_argument("--d5s0", action="store_true", help="node d5s0: build the seven d512 seed-0 configs at this commit")
    p.add_argument("--l16", action="store_true", help="node l16: the nine d1280 configs on a 4-tray GB200 gang")
    p.add_argument("--lbt", action="store_true", help="node lbt: the law-cap ball and MuonC + tl-d configs, cap law")
    p.add_argument("--lbx", action="store_true", help="node lbx: the same check at d1024 and d1280")
    p.add_argument("--lna", action="store_true", help="node lna: nonsi + tl-d's schedule at all four rungs")
    p.add_argument("--bsn", action="store_true", help="node bsn: the five speedrun arms at 3030 and equal-time counts")
    p.add_argument("--bnt", action="store_true", help="node bnt: nonsi + tl-d's step-size grid at the speedrun")
    p.add_argument("--bnr", action="store_true", help="node bnr: nonsi + tl-d's initial-radius cells at the speedrun")
    p.add_argument("--bn3", action="store_true", help="node bn3: nonsi + tl-d's outward r0 cells (x2.83, x4)")
    p.add_argument("--bsb", action="store_true", help="node bsb: the law ball at lambda 0.2/0.4-equivalent caps")
    p = sub.add_parser("bsn-eqtime")
    p.add_argument("--seed", type=int, required=True)
    p = sub.add_parser("ladder")
    p.add_argument("--rung", choices=("d512", "d768", "d1024", "d1280"), required=True)
    p.add_argument(
        "--variant",
        choices=("control", "softcap", "nonsi", "muonw", "muonc", *TLD_VARIANTS, *LMCA_VARIANTS, *LAWBALL_VARIANTS,
                 *NONSI_TLD_VARIANTS, *UH_VARIANTS, "muonh-tld", *HYB_VARIANTS),
        required=True,
    )
    p.add_argument("--ball-kappa-mult", type=float, default=None, help="node lbt: the law-cap ball's kappa multiplier")
    p.add_argument("--step-stats", action="store_true", help="node uhs2: MuonW/MuonC bars log per-slice step stats")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--num-steps", type=int, default=None, help="default: the rung's own step count")
    p.add_argument("--lr-mult", type=float, default=1.0)
    p.add_argument("--matrix-wd", type=float, default=0.1)
    p.add_argument("--aux-wd", type=float, default=0.1)
    p.add_argument("--twin", action="store_true", help="node ltd: stop when the other copy of this run has finished")
    p.add_argument("--head-lr-mult", type=float, default=1.0, help="node lwh: MuonW's AdamW head LR multiplier")
    p.add_argument("--radial-lr-mult", type=float, default=1.0, help="node bnt: nonsi-tld's matrix LR multiplier")
    p.add_argument("--rho-lr-mult", type=float, default=1.0, help="node bnt: nonsi-tld's radius-rate multiplier")
    p.add_argument("--r0-mult", type=float, default=1.0, help="node bnr: nonsi-tld's initial-radius multiplier")
    p.add_argument("--mc-init-mult", type=float, default=1.0, help="node mci: MuonW/MuonC Muon matrices' init multiplier")
    p.add_argument("--mc-init-law", action="store_true", help="node mci: MuonW/MuonC Muon slices start at the law size")
    p.add_argument("--psn", choices=PSN_CELLS, default=None, help="node psn: nonsi-tld with per-slice r0 from the table")
    p.add_argument("--grad-accum", type=int, default=None, help="node l16: d1280 microbatches (default 4)")
    p.add_argument("--max-step-s", type=float, default=None, help="node l16: stop if steps 10-60 are slower")
    p.add_argument("--stop-after", type=int, default=None, help="node l16 smoke: stop after this many steps")
    p.add_argument("--smoke-reference-accum", type=int, default=None, help="node l16 smoke: compare with this layout")
    p.add_argument("--smoke-reference-hw", default="", help="q0160: the reference smoke's hardware suffix ('' = GPU)")
    p.add_argument("--smoke-eval", action="store_true", help="q0160 smoke: keep the end-of-run eval and checkpoint")
    p.add_argument("--clg-then-replay-seed", type=int, default=None,
                   help="node clg: after this ELR_CLG=clg cell, run the replay cell of this seed on its z path")
    p.add_argument("--htx-chain", action="store_true",
                   help="node htx: the bar with ANGLE_PATH=log, then nonsi-tld x2.83 replaying its angles (same seed)")
    p.add_argument("--smoke-max-diff", type=float, default=0.02)
    p.add_argument("--smoke-max-step-s", type=float, default=4.0)
    p = sub.add_parser("tld-stats")
    p.add_argument("--rung", choices=("d512", "d768", "d1024", "d1280"), required=True)
    p.add_argument("--variant", choices=(*TLD_VARIANTS, *LMCA_VARIANTS, *LAWBALL_VARIANTS, *NONSI_TLD_VARIANTS,
                                         *UH_TLD_VARIANTS, "muonh-tld", *HYB_VARIANTS), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--num-steps", type=int, required=True)
    sub.add_parser("lad-read")
    sub.add_parser("lad4-read")
    sub.add_parser("ltd-read")
    sub.add_parser("lmca-read")
    sub.add_parser("lwh-read")
    sub.add_parser("lmc-read")
    sub.add_parser("d5s0-read")
    sub.add_parser("lbt-read")
    sub.add_parser("lbx-read")
    sub.add_parser("lna-read")
    sub.add_parser("bsn-read")
    sub.add_parser("bmt-read")
    sub.add_parser("bm8-read")
    sub.add_parser("bnt-read")
    sub.add_parser("bnr-read")
    sub.add_parser("bn3-read")
    args = parser.parse_args()
    if args.command in ("lad-read", "lad4-read", "ltd-read", "lmca-read", "lwh-read", "lmc-read", "d5s0-read", "lbt-read",
                        "lbx-read", "lna-read", "bsn-read", "bmt-read", "bm8-read", "bnt-read", "bnr-read",
                        "bn3-read"):
        from experiments.belay_loop import ladder_read

        {"lad-read": ladder_read.main, "lad4-read": ladder_read.main_lad4, "ltd-read": ladder_read.main_ltd,
         "lmca-read": ladder_read.main_lmca, "lwh-read": ladder_read.main_lwh, "lmc-read": ladder_read.main_lmc,
         "d5s0-read": ladder_read.main_d5s0, "lbt-read": ladder_read.main_lbt,
         "lbx-read": ladder_read.main_lbx, "lna-read": ladder_read.main_lna,
         "bsn-read": ladder_read.main_bsn, "bmt-read": ladder_read.main_bmt,
         "bm8-read": ladder_read.main_bm8, "bnt-read": ladder_read.main_bnt,
         "bnr-read": ladder_read.main_bnr, "bn3-read": ladder_read.main_bn3}[args.command]()  # fmt: skip
        return
    commands = {"pair": pair, "single": single, "seedset": seedset, "run-one": run_one, "check": check,
                "ladder": ladder_entry,
                "tld-stats": tld_stats, "bsn-eqtime": bsn_eqtime}
    commands[args.command](args)


if __name__ == "__main__":
    main()
