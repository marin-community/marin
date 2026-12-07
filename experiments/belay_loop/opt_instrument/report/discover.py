"""Find the optimizer team's runs in the campaign ledger so every report page shows new runs without hand-editing.

Each training arm submitted from an operator-optimizer worktree (wt-okls, wt-sparrow, wt-directions, wt-lead) becomes a
record with its stream, setting (speedrun, d512, ...), seed, device, ladder, steps and a plain label built from what it
changes relative to default v1. The ladder is read from belay_s7.py at the arm's commit ("2-layer blocks" when it has
ATTN_RES_LAYERS_PER_BLOCK, else "8 blocks"). Candidates are paired with the default-v1 control of the same setting,
seed, device class and ladder. Plain names in $OPT/labels.json ({"r14108": "OKLS kernel, equal time"}) override the
automatic label. Diagnostics (--stop-after) and cancelled arms are left out.
"""
import json
import re
import shlex
import subprocess
from pathlib import Path

import wb
import wbread

CAMPAIGN = wb.OPT.parent.parent
LEDGER = CAMPAIGN / "ledger.jsonl"
RUNS = CAMPAIGN / "runs"
LABELS = wb.OPT / "labels.json"
LADDER_CACHE = wb.OPT / "tools" / "cache" / "ladder_by_commit.json"
REPO = Path(__file__).resolve().parents[4]
FIRST_ID = 13995  # the team started at r13996

DEFAULT_ENV = {"ADAM_LR_MULT": "1", "ELR_AIR": "air", "AIR_ALPHA_DIV": "4", "AIR_CUM_MULT": "1.05", "RADIAL_CAP": "2",
               "RADIAL_PIN": "family", "RADIAL_PIN_RHO": "1.25", "ADAM_ALIGN": "muonc"}
NOOP_IF_UNSET = {"RADIAL_CAP", "ADAM_LR_MULT"}  # unset = the variant's own value (cap 2, Adam LR x1)
ALIASES = {"ELR_AIR_ALPHA_DIV": "AIR_ALPHA_DIV", "ELR_AIR_CUM_MULT": "AIR_CUM_MULT"}
LOGGING = {"LAD_INDEX", "LOOP_CHIPS", "PSN_SLICE_NORMS", "KEEP_TRAIN_LOSS", "LOOP_HIDDEN_NORM_EVERY", "LOOP_ANGLE_EVERY",
           "LOOP_GRAD_NORM_EVERY_STEP", "LOOP_OKLS_STATS_EVERY"}
RUNG_STEPS = {"speedrun": 3030, "d512": 10767, "d768": 30389, "d1024": 39210, "d1280": 20023, "d1536": 35568}
STREAM = {"okls": "OKLS", "sparrow": "Sparrow", "directions": "Cheap directions", "lead": "Lead"}


def _plain(key, val):
    """A readable phrase for one changed setting."""
    known = {
        "OKLS": lambda v: "OKLS" if v == "1" else f"OKLS={v}",
        "OKLS_BETA2": lambda v: f"β2 {v}", "OKLS_BETA1": lambda v: f"β1 {v}", "OKLS_EPS": lambda v: f"eps {v}",
        "OKLS_IMPL": lambda v: "batched kernel" if v == "kernel" else f"{v} implementation",
        "OKLS_MM": lambda v: "bf16×3 GEMMs" if v == "bf16x3" else f"{v} GEMMs",
        "OKLS_REFRESH": lambda v: f"roots every {v} steps",
        "MUON_SPARROW": lambda v: "Sparrow" if v == "1" else f"Sparrow={v}",
        "MUON_SPARROW_SCOPE": lambda v: "on " + v.replace("_", ", ").replace("g", "w_g").replace("up", "w_up"),
        "MUON_COEF": lambda v: v.replace("_", " ").title() + " coefficients",
        "MUON_NORMUON": lambda v: f"NorMuon (β2 {v})",
        "MUON_PRE_NORM": lambda v: {"in": "pre-norm, input side", "out": "pre-norm, output side"}.get(v, f"pre-norm {v}"),
        "ORCA_GAMMA": lambda v: f"ORCA (γ {v})",
        "EMBED_LR_MULT": lambda v: f"embed LR ×{v}",
    }
    if key in known:
        return known[key](val)
    return f"{key.lower().replace('_', ' ')} {val}"


def _ladder(commit, cache):
    if commit in cache:
        return cache[commit]
    try:
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:experiments/grug/fast_track/belay_s7.py"],
                             capture_output=True, text=True, timeout=30).stdout
        cache[commit] = "2-layer blocks" if "ATTN_RES_LAYERS_PER_BLOCK" in src else "8 blocks"
    except Exception:
        return "8 blocks"
    return cache[commit]


def _labels():
    try:
        return json.loads(LABELS.read_text())
    except Exception:
        return {}


_ARMS = None


def arms():
    """Every training arm of the team, oldest first (computed once per process from the shared ledger read: the ledger
    is hundreds of MB, so it is parsed once, by wbread.ledger(), not once per page)."""
    global _ARMS
    if _ARMS is None:
        _ARMS = _arms()
    return _ARMS


def _arms():
    cache = json.loads(LADDER_CACHE.read_text()) if LADDER_CACHE.exists() else {}
    names = _labels()
    out = []
    for d in wbread.ledger().values():
        rid, cmd = d.get("id", ""), d.get("command", "")
        if int(rid[1:] or 0) <= FIRST_ID or " ladder " not in f" {cmd} " or d.get("status") == "cancelled":
            continue
        spec_path = RUNS / rid / "spec.json"
        if not spec_path.exists():
            continue
        m = re.search(r"operator-optimizer/wt-(\w+)", str(json.loads(spec_path.read_text()).get("source", "")))
        if not m:
            continue
        toks = shlex.split(cmd)
        env = dict(t.split("=", 1) for t in toks[1:toks.index("bash")] if "=" in t)
        env = {ALIASES.get(k, k): v for k, v in env.items()}
        args = toks[toks.index("ladder") + 1:]
        flag = {a: (args[i + 1] if i + 1 < len(args) and not args[i + 1].startswith("--") else "1")
                for i, a in enumerate(args) if a.startswith("--")}
        if "--stop-after" in flag:
            continue
        variant = flag.get("--variant", "")
        setting = "speedrun" if variant.endswith("speedrun") else flag.get("--rung", "?")
        steps = int(flag.get("--num-steps", RUNG_STEPS.get(setting, 0)))
        parts = [_plain(k, v) for k, v in env.items() if k not in LOGGING and DEFAULT_ENV.get(k) != v]
        parts += [f"no {k.lower().replace('_', ' ')}" for k in DEFAULT_ENV if k not in env and k not in NOOP_IF_UNSET]
        lr = flag.get("--radial-lr-mult")
        if lr and float(lr) != 1.0:
            parts.append(f"LR ×{float(lr):g}")
        if not variant.startswith("softcap-tld-hlw"):
            parts.append(f"variant {variant}")
        if steps != RUNG_STEPS.get(setting, steps):
            parts.append(f"{steps} steps (equal time)")
        device = (d.get("device") or "").lower()
        out.append(dict(rid=rid, stream=m.group(1), setting=setting, seed=flag.get("--seed"), steps=steps,
                        device="tpu" if device.startswith("v") else device, ladder=_ladder(d.get("commit", ""), cache),
                        control=not parts, status=d.get("status"),
                        label=names.get(rid) or ("default v1 + " + ", ".join(parts) if parts else "default v1")))
    LADDER_CACHE.parent.mkdir(parents=True, exist_ok=True)
    LADDER_CACHE.write_text(json.dumps(cache))
    return out


def control_map(controls):
    """{(setting, device class, ladder): run id} from build.CONTROLS ("speedrun, default v1, TPU (...) · 8 blocks")."""
    out = {}
    for rid, what, _ in controls:
        setting = what.split(",")[0].strip()
        dev = "tpu" if "TPU" in what else "gpu"
        ladders = ["8 blocks", "2-layer blocks"] if "both ladders" in what else (
            ["2-layer blocks"] if "2-layer" in what else ["8 blocks"])
        for lad in ladders:
            out.setdefault((setting, dev, lad), rid)
    return out


def pairs(controls, exclude, stream=None, setting=None, device=None):
    """page_pairs tuples for discovered candidates not in ``exclude`` (run ids already on a hand-made list)."""
    cmap = control_map(controls)
    out = []
    for a in arms():
        if a["control"] or a["rid"] in exclude:
            continue
        if stream and a["stream"] != stream:
            continue
        if setting and a["setting"] != setting:
            continue
        dev = "tpu" if a["device"] == "tpu" else "gpu"
        if device and dev != device:
            continue
        # same-hardware control if one exists, else the other hardware's (person 2026-12-06: hardware noise does
        # not matter; never launch a control just to match hardware)
        ctrl = cmap.get((a["setting"], dev, a["ladder"])) or cmap.get((a["setting"], "gpu", a["ladder"])) \
            or cmap.get((a["setting"], "tpu", a["ladder"]))
        if not ctrl:
            continue
        short = a["label"].removeprefix("default v1 + ")
        out.append((a["rid"], ctrl, a["label"], "default v1", a["setting"], short))
    return out


def bench_arms():
    """okls_bench arms (not cancelled), oldest first: [(run id, status, device)]."""
    out = []
    for d in wbread.ledger().values():
        if "experiments.belay_loop.okls_bench" in d.get("command", "") and d.get("status") != "cancelled":
            out.append((d["id"], d.get("status"), (d.get("device") or "h100").lower()))
    return out
