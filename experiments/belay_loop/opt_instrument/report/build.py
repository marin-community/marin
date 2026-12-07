"""Better-optimizer report (issue marin-community/marin#11785): one PNG per stream plus a master PDF.

Run on tiger6:  /scr/kaiyue/byte-belay-env/bin/python -I build.py     (any directory)
Writes $OPT/figures/*.png and $OPT/figures/opt-report.pdf. Reads W&B through wb.py (stitched histories of resumed arms,
cached under $OPT/tools/cache). The instrument agent maintains the arm lists below.
"""
import datetime, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wb
from kernel_page import page_kernel  # noqa: E402  (OKLS kernel speed page)
from subset_page import page_subsets  # noqa: E402  (bundle subset search)
import discover  # noqa: E402  (new runs found in the campaign ledger)
import fcntl
import time  # noqa: E402

import json  # noqa: E402

from calc import block_means, offset_adjusted, paired_gap  # noqa: E402  (../calc.py, on sys.path via wb)
from ce import ce as ce_of  # noqa: E402  (../ce.py: CE vs the Belay MuonH baseline ladder)

HERE = Path(__file__).resolve().parent
OUT = wb.OPT / "figures"; OUT.mkdir(exist_ok=True)
PDF = OUT / "opt-report.pdf"
LADDER_PNG = OUT / "ladder-ce-new-default.png"
VERDICTS = wb.OPT / "VERDICTS.md"
LADDER_REFS = json.loads((HERE.parent / "ladder_refs.json").read_text())

BLUE, ORANGE, GRAY, GRID = "#1F77B4", "#FF7F0E", "#5F6368", "#B0B0B0"
CAT = ["#1F77B4", "#2CA02C", "#D62728", "#9467BD", "#8C564B", "#E377C2", "#17BECF", "#BCBD22", "#FF7F0E", "#7F7F7F"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12.5, "axes.titleweight": "bold",
                     "axes.labelsize": 11.5, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9.5,
                     "axes.linewidth": 1.2, "pdf.fonttype": 42, "figure.facecolor": "white"})

# ---- arms -------------------------------------------------------------------------------------------------------
OKLS_ARMS = [("r13980", "release defaults"), ("r13981", "LR ×0.5"), ("r13982", "LR ×0.7"), ("r13983", "LR ×1.4"),
             ("r13984", "LR ×2"), ("r13985", "β2 .9"), ("r13986", "β2 .98"), ("r13987", "β1 .95"), ("r13988", "β1 .98"),
             ("r13989", "eps 1e-7"), ("r13990", "eps 1e-5"), ("r13991", "per-matrix norm"), ("r13992", "no pin")]
OKLS_REF, OKLS_REF2 = "r13914", "r13927"          # pin Muon, same config twice (H100 noise)
OKLS_CURVES = ["r13980", "r13985", "r13982", "r13983", "r13986", "r13989", "r13990"]
# Legends use plain names only (the person cannot read run ids); ids appear only in the status page's lookup column.
SPARROW_PAIRS = [("r13999", "r13998", "default v1 + Sparrow", "default v1", "speedrun", "Sparrow added to default v1"),
                 ("r13979", "r13461", "default v1, old Adam side, no pin + Sparrow", "default v1, old Adam side, no pin", "speedrun",
                  "Sparrow added to default v1, old Adam side, no pin")]
AAE_PAIRS = [("r13959", "r13944", "default v1 + embed LR ×4", "default v1", "d768", "d768"),
             ("r13960", "r13945", "default v1 + embed LR ×4", "default v1", "d1024", "d1024"),
             ("r13961", "r13946", "default v1 + embed LR ×4", "default v1", "d1280", "d1280")]
# the bundle (person 2026-12-06): default v1 + Sparrow up_g ×1 + column pre-norm + Polar Express + NorMuon, equal time,
# on TPU, paired with the finished H100 default v1 at the same rung (hardware noise is accepted)
BUNDLE = "bundle (Sparrow + column pre-norm + Polar Express + NorMuon)"
BUNDLE_PAIRS = [("r14297", "r14006", BUNDLE + ", d512", "default v1, d512 (H100)", "d512", "d512"),
                ("r14299", "r13944", BUNDLE + ", d768", "default v1, d768 (H100)", "d768", "d768")]
BUNDLE_SPEEDRUN_PAIRS = [("r14300", "r14007", BUNDLE + ", speedrun", "default v1, speedrun (H100)", "speedrun",
                          "speedrun")]
V1 = "r14007"   # speedrun, default v1, H100: the equal-time control for every speedrun candidate


def ladder_update_pairs():
    """default v1 on the 2-layer-block ladder vs on the 8-block ladder, per rung (same recipe, seed and steps;
    ladder_refs.json). d1280 is skipped: 8 blocks of 2 layers is the same model there (one run serves both)."""
    old, new = LADDER_REFS["default_v1_runs"], LADDER_REFS["default_v1_runs_2layer"]
    return [(new[r], old[r], "default v1, 2-layer blocks", "default v1, 8 blocks", r, r)
            for r in ("speedrun", "d512", "d768", "d1024", "d1536") if r in new and r in old and new[r] != old[r]]
OKLS_V1_PAIRS = [("r14019", V1, "default v1 + OKLS (release defaults)", "default v1", "speedrun", "OKLS, release defaults"),
                 ("r14026", V1, "default v1 + OKLS (β2 .9)", "default v1", "speedrun", "OKLS, β2 .9"),
                 ("r14027", V1, "default v1 + OKLS (LR ×0.7)", "default v1", "speedrun", "OKLS, LR ×0.7")]
SPARROW_V1_PAIRS = [("r14008", V1, "default v1 + Sparrow", "default v1", "speedrun", "Sparrow, LR ×1"),
                    ("r14013", V1, "default v1 + Sparrow (LR ×0.7)", "default v1", "speedrun", "Sparrow, LR ×0.7"),
                    ("r14014", V1, "default v1 + Sparrow (LR ×1.4)", "default v1", "speedrun", "Sparrow, LR ×1.4"),
                    ("r14028", V1, "default v1 + Sparrow (w_up only)", "default v1", "speedrun", "Sparrow, w_up only"),
                    ("r14029", V1, "default v1 + Sparrow (w_up, w_g, attention)", "default v1", "speedrun",
                     "Sparrow, w_up + w_g + attention")]
DIR_V1_PAIRS = [("r14016", V1, "default v1 + pre-norm (output side)", "default v1", "speedrun", "row/col pre-norm, output side"),
                ("r14017", V1, "default v1 + pre-norm (input side)", "default v1", "speedrun", "row/col pre-norm, input side"),
                ("r14018", V1, "default v1 + Polar Express", "default v1", "speedrun", "Polar Express coefficients"),
                ("r14039", V1, "default v1 + NorMuon", "default v1", "speedrun", "NorMuon (β2 .95)"),
                ("r14040", V1, "default v1 + ORCA", "default v1", "speedrun", "ORCA (γ 1, first 25%)")]
D1536_PAIRS = [("r14003", "r13947", "Belay MuonH baseline", "default v1", "d1536", "Belay MuonH baseline"),
               ("r14004", "r13947", "vanilla MuonH + AIR", "default v1", "d1536", "vanilla MuonH + AIR")]
# Ladders (DECISIONS 16:29/16:35): "8 blocks" = the old ladder, every current pair's control; "2-layer blocks" = Block
# AttnRes with two layers per block, the updated ladder. Pairs never mix ladders; the switch happens when all five new
# controls have finished. d1280 r13946 counts for both.
CONTROLS = [("r14007", "speedrun, default v1, H100 (equal-time control) · 8 blocks", 3030),
            ("r13998", "speedrun, default v1, TPU (control for the TPU screens) · 8 blocks", 3030),
            ("r14006", "d512, default v1 · 8 blocks", 10767),
            ("r13944", "d768, default v1 · 8 blocks", 30389), ("r13945", "d1024, default v1 · 8 blocks", 39210),
            ("r13946", "d1280, default v1 · both ladders", 20023), ("r13947", "d1536, default v1 · 8 blocks", 35568),
            ("r14063", "speedrun, default v1, H100 · 2-layer blocks", 3030),
            ("r14064", "d512, default v1 · 2-layer blocks", 10767),
            ("r14065", "d768, default v1 · 2-layer blocks", 30389),
            ("r14067", "d1024, default v1 · 2-layer blocks", 39210),
            ("r14071", "d1536, default v1 · 2-layer blocks", 35568)]
STREAM_FILES = {"directions": "no runs yet (agent started 2026-12-06)"}
# candidates that reach the ladder: {plain name: {rung: run id}}
LADDER_CANDIDATES: dict = {}


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.85, alpha=0.65)
    for s in ax.spines.values():
        s.set_color("black"); s.set_linewidth(1.2)


def R(rid):
    try:
        return wb.run(rid)
    except Exception as e:  # keep the report going when one lookup fails
        print("W&B lookup failed", rid, e)
        return None


def device_of(rid):
    """The arm's device from the campaign ledger ("h100", "v4-8", ...), None for a W&B path or an unknown arm."""
    return (wb.wbread.ledger().get(rid) or {}).get("device")


def final(c):
    if not c:
        return None
    v = c["summary"].get("eval/paloma/macro_loss")
    return v if c["state"] == "finished" and isinstance(v, (int, float)) else None


def roll(x, w):
    x = np.asarray(x, float)
    w = max(1, min(w, len(x) // 3))  # a short curve (e.g. a restarted arm still running) gets a shorter window, never none
    if w == 1:
        return x
    k = np.ones(w) / w
    y = np.convolve(x, k, mode="valid")
    return np.concatenate([np.full(w - 1, np.nan), y])


def gap(a, b, w=100):
    """(steps, rolling mean of loss_a - loss_b) at common steps; same seed = same data order."""
    if not a or not b:
        return np.array([]), np.array([])
    da = {s: l for s, _, l in a["train"]}
    db = {s: l for s, _, l in b["train"]}
    st = sorted(set(da) & set(db))
    if not st:
        return np.array([]), np.array([])
    if a.get("filled") or b.get("filled"):
        # an arm filled from its finishing attempt's 10-step means: compare 10-step blocks on both sides (aligned, so
        # the same batches still cancel), smoothed over w/10 blocks
        blocks = {}
        for s in st:
            blocks.setdefault(s // 10, []).append(da[s] - db[s])
        ks = sorted(blocks)
        return np.array([10 * k + 5 for k in ks]), roll([float(np.mean(blocks[k])) for k in ks], max(1, w // 10))
    return np.array(st), roll([da[s] - db[s] for s in st], w)


def frac_gap(a, b, n_bins=200):
    """Gap against fraction of training, for runs whose step counts differ; binned means."""
    if not a or not b or not a["train"] or not b["train"]:
        return np.array([]), np.array([])
    sa = np.array([s for s, _, _ in a["train"]]); la = np.array([l for _, _, l in a["train"]])
    sb = np.array([s for s, _, _ in b["train"]]); lb = np.array([l for _, _, l in b["train"]])
    nb = b.get("steps") or sb.max() + 1
    na = a.get("steps") or nb
    edges = np.linspace(0, 1, n_bins + 1)
    xs, ys = [], []
    if na == nb:
        # same length (same rung, same seed): step k is the same batch and the same point of the schedule in both runs,
        # so the difference is taken at common steps first and each bin compares the same batches. Runs of different
        # length (equal time) are aligned on the fraction of training over the whole curve (below), never by step: at
        # the same step the shorter run is further along its LR schedule, which flatters it (person 2026-12-07, after
        # the d768 bundle curve led at common steps while its final Paloma lost by +0.0037)
        db = dict(zip(sb.tolist(), lb.tolist()))
        common = [(s, l - db[s]) for s, l in zip(sa.tolist(), la.tolist()) if s in db]
        if not common:
            return np.array([]), np.array([])
        fs = np.array([s for s, _ in common]) / na; d = np.array([v for _, v in common])
        # a bin must be at least half full: a running run's last bin with a few steps is one noisy batch, not a gap
        need = max(5, int(0.5 * nb / n_bins))
        if a.get("filled") or b.get("filled"):
            # a side filled from 10-step means (gap() above): difference whole 10-step blocks before binning, or a bin
            # edge inside a block pairs a block mean with single steps (+-0.02 noise on the r14063 vs r14007 speedrun)
            blocks = {}
            for s, v in common:
                blocks.setdefault(s // 10, []).append(v)
            ks = sorted(blocks)
            fs = np.array([(10 * k + 5) / na for k in ks]); d = np.array([float(np.mean(blocks[k])) for k in ks])
            need = max(1, int(0.05 * nb / n_bins))
        full = 0
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (fs >= lo) & (fs < hi)
            if m.sum() >= need:
                xs.append((lo + hi) / 2); ys.append(d[m].mean()); full = max(full, int(m.sum()))
                last_n = int(m.sum())
            elif xs and not np.isnan(ys[-1]):
                xs.append((lo + hi) / 2); ys.append(np.nan)  # a hole stays a hole
        # a running run's last bin is partial: drop it unless it is nearly full
        if xs and full and fs.max() < 0.995 and last_n < 0.9 * full:
            while xs and np.isnan(ys[-1]):
                xs.pop(); ys.pop()
            xs.pop(); ys.pop()
        return np.array(xs), np.array(ys)
    # different lengths (equal time): the two sides see different batches at the same fraction, so the batch noise does
    # not cancel. Each side is smoothed over 2% of its run (centered; the half-window at a running run's end is
    # dropped), then binned in 2% bins (50 bins): at 1% smoothing and 200 bins the d768 bundle curve swung +-0.01
    edges = np.linspace(0, 1, min(n_bins, 50) + 1)
    n_bins = len(edges) - 1

    def smooth(s, l, n):
        w = max(1, int(0.02 * n))
        if len(l) <= w:
            return s[:0], l[:0]
        k = np.convolve(l, np.ones(w) / w, mode="valid")
        return s[w // 2: w // 2 + len(k)], k
    sa, la = smooth(sa, la, na); sb, lb = smooth(sb, lb, nb)
    fa, fb = sa / na, sb / nb
    need_a, need_b = max(5, int(0.5 * na / n_bins)), max(5, int(0.5 * nb / n_bins))
    for lo, hi in zip(edges[:-1], edges[1:]):
        ma, mb = (fa >= lo) & (fa < hi), (fb >= lo) & (fb < hi)
        if ma.sum() >= need_a and mb.sum() >= need_b:  # half-full bins only (see above)
            xs.append((lo + hi) / 2); ys.append(la[ma].mean() - lb[mb].mean())
    return np.array(xs), np.array(ys)


def window_gap(a, b):
    """Amendment-1 paired readout: mean train-loss gap (a - b) over the last 20% of training, aligned on the fraction of
    training when step counts differ (equal-time runs). None unless both runs are finished. Returns calc.paired_gap's
    dict: "se" is set when the pairs don't share batches (fraction alignment, TPU vs H100, a filled side)."""
    if not a or not b or a["state"] != "finished" or b["state"] != "finished" or not a.get("steps") or not b.get("steps"):
        return None
    sa, la = [t[0] for t in a["train"]], [t[2] for t in a["train"]]
    sb, lb = [t[0] for t in b["train"]], [t[2] for t in b["train"]]
    if (a.get("filled") or b.get("filled")) and a["steps"] == b["steps"]:
        # a side filled from 10-step means pairs by blocks (calc.block_means), as gap() does
        (sa, la), (sb, lb) = block_means(sa, la), block_means(sb, lb)
    r = paired_gap(sa, la, a["steps"], sb, lb, b["steps"], 0.8)
    return r if r.get("gap") is not None else None


# ---- pages --------------------------------------------------------------------------------------------------------
def page_status(pdf):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    fig = plt.figure(figsize=(11, 10.5))
    fig.text(0.04, 0.95, "Better optimizer for the Belay ladder: report", fontsize=17, weight="bold")
    fig.text(0.04, 0.92, f"Built {now} from W&B. Plan: marin-community/marin#11785 (preregistered 2026-12-06, amendment 1).",
             fontsize=9.5, color=GRAY)
    rule = ("Decision rule: better than default v1 = leads by ≥0.003 Paloma at d512 AND d768 (same seed, equal wall-clock),\n"
            "and does not lose at the speedrun (Δ ≤ +0.003).")
    fig.text(0.04, 0.89, rule, fontsize=10, va="top", linespacing=1.5)
    rows = []
    for rid, what, steps in CONTROLS:
        c = R(rid)
        f = final(c)
        if c and c["train"]:
            last = c["train"][-1][0] + 1
            prog = f"{last}/{steps}" if steps else f"{last}"
        else:
            prog = "not started"
        rows.append([what, c["state"] if c else "queued", prog, f"{f:.4f}" if f else "—", rid])
    ax = fig.add_axes([0.04, 0.50, 0.92, 0.33]); ax.axis("off")
    ax.set_title("Default v1 controls", loc="left", fontsize=12.5)
    t = ax.table(cellText=rows, colLabels=["control run", "W&B state", "steps logged", "final Paloma", "run id"], loc="upper left",
                 colWidths=[0.53, 0.11, 0.14, 0.12, 0.08], cellLoc="left")
    t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.3)
    for (r, _), cell in t.get_celld().items():
        cell.set_edgecolor("#DDDDDD")
        if r == 0:
            cell.set_text_props(weight="bold"); cell.set_facecolor("#F2F2F2")
        elif _ == 4:
            cell.set_text_props(color=GRAY, fontsize=8)
    lines = ["Pages, in this order, grouped by stream (every candidate is compared against default v1 on the same seed):",
             "  Bundle: Sparrow + column pre-norm + Polar Express + NorMuon − default v1 at d512 and d768",
             "  OKLS: tuning bars (final Paloma of every setting, default v1 line); OKLS on default v1 − default v1;",
             "        kernel speed (step-time overhead vs default v1 per implementation, target ≤ 5%)",
             "  Sparrow: default v1 + Sparrow − default v1 (H100); TPU screens",
             "  Cheap directions: pre-norm, Polar Express, NorMuon, ORCA − default v1; then the lead's speedrun checks and",
             "        promotions to d512 and up (new runs appear on these pages by themselves)",
             "  Ladder: default v1 + embed LR ×4 at d768/d1024/d1280; d1536 reference runs; 2-layer vs 8-block default v1;",
             "        final Paloma by rung;",
             "        CE vs the Belay baseline ladder (then the issue's own CE figure); verdicts table",
             "",
             "Paired gap = candidate train loss − control train loss at the same step (same seed ⇒ same data order),",
             "100-step mean; below zero = candidate better. It is steadier than Paloma, but not noise-free: same-seed reruns",
             "(the outage restarts) put a paired gap's run-to-run noise at about ±0.003, so |gap| < 0.006 is within noise.",
             "Two H100 runs of one speedrun config differed by 0.008 Paloma (default v1, old Adam side, and its rerun).",
             "Every comparison uses the same seed for candidate and control.",
             "",
             "Names used in every figure:",
             "  default v1 = softcap radial MuonH + AIR + family pin ρ1.25 + X0281 Adam side (the current WN default).",
             "  default v1, old Adam side = default v1 with the previous Adam settings (embedding LR ×4, no X0281 alignment).",
             "      OKLS round 1 used this Adam side, so it is OKLS round 1's baseline.",
             "  …, no pin = without the family pin (the previous center recipe).",
             "  default v1 + embed LR ×4 = default v1 with the embedding Adam LR ×4 (X0281 alignment kept).",
             "  + OKLS / + Sparrow / + pre-norm / + Polar Express / + NorMuon / + ORCA = default v1 with that change to the",
             "      matrix direction only.   X0250, X0281, X0287v2 = earlier Belay ladder recipes (reference lines).",
             "  Paired gap last 20% = mean train-loss gap over the last 20% of training (amendment 1), next to every Paloma Δ.",
             "  8 blocks = the ladder so far; 2-layer blocks = updated ladder (Block AttnRes, two layers per block; person's",
             "      change of 2026-12-06). Every pair uses a control on its own ladder; the switch happens when all five new",
             "      controls have finished. d1280 (one run) counts for both.",
             "  Outage restarts: arms restarted after the outages reopened their old W&B runs, which refused every step below",
             "      the old last step. Every figure reads such an arm from its finishing attempt only: the abandoned attempt's steps",
             "      are replaced by the finishing attempt's own record (10-step means) once the arm has finished; a running one",
             "      starts where the finishing attempt appears in W&B (dotted line for a control)."]
    fig.text(0.04, 0.475, "\n".join(lines), fontsize=9.5, va="top", linespacing=1.45)
    pdf.savefig(fig); fig.savefig(OUT / "1-status.png", dpi=150); plt.close(fig)


def page_okls(pdf):
    """OKLS tuning bars: final Paloma of every OKLS setting on ONE absolute axis, with default v1 as the reference line.
    Settings run on default v1 (blue) and round-1 settings run on the old Adam side (gray) are both shown; the old-Adam-side
    control and its rerun mark round 1's own reference and the H100 run-to-run noise."""
    v1 = final(R(V1))
    old, old2 = final(R(OKLS_REF)), final(R(OKLS_REF2))
    rows = []   # (label, value or None, group, state)
    for rid, short in [(p[0], p[5]) for p in OKLS_V1_PAIRS]:
        c = R(rid)
        rows.append((short.replace("OKLS, ", "") + "  [on default v1]", final(c), "v1", c["state"] if c else "queued"))
    for rid, lab in OKLS_ARMS:
        c = R(rid)
        rows.append((lab + "  [old Adam side]", final(c), "old", c["state"] if c else "queued"))
    done = sorted([r for r in rows if r[1] is not None], key=lambda r: r[1])
    pending = [r for r in rows if r[1] is None]
    order = done + pending
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
    refs = [v for v in (v1, old, old2) if v]
    lo = min([r[1] for r in done] + refs) - 0.006
    hi = (max(refs) if refs else lo + 0.05) + 0.045
    y = np.arange(len(order))
    for i, (lab, v, grp, st) in enumerate(order):
        col = BLUE if grp == "v1" else "#9AA0A6"
        if v is None:
            txt = "diverged (NaN)" if st in ("finished", "crashed", "failed") else ("running" if st == "running" else "queued")
            a1.text(lo + 0.001, i, txt, va="center", ha="left", fontsize=8.5, color=ORANGE if "NaN" in txt else GRAY, style="italic")
            continue
        a1.barh(i, min(v, hi) - lo, left=lo, color=col, height=0.66)
        if v > hi:
            a1.text(hi - 0.0005, i, f"{v:.4f} (slow, off scale) ", va="center", ha="right", fontsize=8.5, color="white", weight="bold")
        else:
            a1.text(v + 0.0006, i, f"{v:.4f}", va="center", ha="left", fontsize=8.5)
    a1.set_yticks(y, [r[0] for r in order]); a1.set_ylim(len(order) - 0.5, -0.5)
    if old and old2:
        a1.axvspan(min(old, old2), max(old, old2), color=ORANGE, alpha=0.12, lw=0,
                   label=f"same config run twice on H100: noise band ({abs(old2 - old):.4f})")
    if old:
        a1.axvline(old, color=GRAY, lw=1.6, ls="--", label=f"default v1, old Adam side (round 1's control) {old:.4f}")
    if v1:
        a1.axvline(v1, color="black", lw=2.2, label=f"default v1 {v1:.4f}")
    else:
        a1.plot([], [], color="black", lw=2.2, label="default v1 (control running; line appears when it finishes)")
    a1.set_xlim(lo, hi)
    a1.set_xlabel("final Paloma macro loss (speedrun, s408, H100, 3030 steps; lower is better)")
    a1.set_title("OKLS 1/2 · tuning: every setting's final Paloma", loc="left")
    a1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.5); style(a1)
    # right: gap curves, each against its own same-seed control
    for i, (cand, ctrl, cname, kname, setting, short) in enumerate(OKLS_V1_PAIRS):
        x, g = gap(R(cand), R(ctrl))
        if len(x):
            a2.plot(x, g, color=CAT[i], lw=2.4, label=f"{short.replace('OKLS, ', '')} [on default v1]")
    ref = R(OKLS_REF)
    for i, rid in enumerate(OKLS_CURVES):
        x, g = gap(R(rid), ref)
        if len(x):
            a2.plot(x, g, color=CAT[(i + 3) % len(CAT)], lw=1.2, alpha=0.55,
                    label=f"{dict(OKLS_ARMS)[rid]} [old Adam side]")
    a2.axhline(0, color="black", lw=1.2)
    a2.set_xlim(0, 3030); a2.set_ylim(-0.03, 0.12)
    a2.set_xlabel("step"); a2.set_ylabel("train-loss gap to the same-seed control (100-step mean)")
    a2.set_title("OKLS 1/2 · gap to same-seed control", loc="left")
    a2.text(0.98, 0.03, "β2 .98, eps 1e-7: gap above +0.12 throughout", transform=a2.transAxes, ha="right", fontsize=8.5, color=GRAY)
    a2.legend(frameon=False, fontsize=7.8, loc="upper right"); style(a2)
    fig.text(0.01, 0.005, "Blue bars: OKLS on default v1 (the comparison that decides). Gray bars: round 1, run on the old Adam side "
             "before default v1 existed. Equal steps; OKLS ran 3.3 it/s vs 4.1 it/s, so equal time would give it ~2440 steps.",
             fontsize=9, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    pdf.savefig(fig); fig.savefig(OUT / "2-okls-tuning.png", dpi=150); plt.close(fig)


def page_pairs(pdf, pairs, title, fname, by_fraction=False, ylim=None, note="", total_steps=None, ladder="8 blocks"):
    """ladder: which ladder the pairs' controls are on ("8 blocks" = old, "2-layer blocks" = updated); never mixed."""
    title = f"{title} · {ladder}"
    # plots on top, both legends in their own space underneath (long labels never cover curves or leave the page)
    fig = plt.figure(figsize=(14, 8.2))
    a1 = fig.add_axes([0.065, 0.43, 0.42, 0.50])
    # raw curves: one panel per scale (setting), so each scale gets its own y range (person 2026-12-06)
    settings = list(dict.fromkeys(p[4] for p in pairs)) or [""]
    rows = 1 if len(settings) <= 2 else 2
    cols = -(-len(settings) // rows)
    cw = (0.42 - 0.045 * (cols - 1)) / cols; ch = (0.50 - 0.07 * (rows - 1)) / rows
    axes2 = {}
    for k, st in enumerate(settings):
        r, c = divmod(k, cols)
        axes2[st] = fig.add_axes([0.565 + c * (cw + 0.045), 0.43 + (rows - 1 - r) * (ch + 0.07), cw, ch])
    drawn = set()  # a control shared by several pairs is drawn once, in black, under one name
    shared = {p[1] for p in pairs if sum(q[1] == p[1] for q in pairs) > 1}
    # one smoothing window for every curve on the raw panel (a longer window on the control alone would bias it early)
    lens = [len(c["train"]) for c in (R(p[0]) for p in pairs) if c and c["train"]]
    W = max(5, min(200, max(lens) // 10)) if lens else 200  # longest curve: arms read from their finishing attempt only are short
    for i, (cand, ctrl, cname, kname, setting, short) in enumerate(pairs):
        a, b = R(cand), R(ctrl)
        col = CAT[i]
        if by_fraction:
            x, g = frac_gap(a, b)
            x, g = x[x > 0.02], g[x > 0.02]
        elif a and b and a.get("steps") and b.get("steps") and a["steps"] != b["steps"]:
            # different lengths (equal time): fraction-aligned over the whole run, drawn on the control's step axis
            x, g = frac_gap(a, b)
            x = x * b["steps"]
        else:
            x, g = gap(a, b)
        fa, fb = final(a), final(b)
        wg = window_gap(a, b)
        wtxt = (f", paired gap last 20% {wg['gap']:+.4f}" + (f" ±{wg['se']:.4f}" if wg.get("se") is not None else "")
                if wg is not None else "")
        oa = offset_adjusted(fa - fb if fa and fb else None, *(device_of(r) for r in (cand, ctrl)))
        otxt = (f"; {oa['label']} = {oa['adjusted']:+.4f}" + (" MARGINAL" if oa["marginal"] else "")
                if oa else "")
        tail = (f" (Paloma Δ {fa - fb:+.4f}{otxt}{wtxt})"
                if fa and fb else (" (running)" if len(x) else " (not started)"))
        lab = f"{short}{tail}"
        if len(x):
            a1.plot(x, g, color=col, lw=2.0, label=lab)
        else:
            a1.plot([], [], color=col, label=lab)
        a2 = axes2[setting]
        for rid, c, ls, nm in ((cand, a, "-", f"{cname}, {setting}"), (ctrl, b, "--", f"{kname}, {setting}")):
            if rid in drawn:
                continue
            drawn.add(rid)
            colr = "black" if rid in shared else col
            is_ctrl = rid == ctrl
            if c and c["train"]:
                s = np.array([t[0] for t in c["train"]])
                # missing steps (a restart's dropped range, a fenced stretch) split the curve: each stretch is
                # smoothed on its own (a window across a hole mixes two points of training) and drawn with a gap
                raw = np.array([t[2] for t in c["train"]], float)
                cut = np.where(np.diff(s) > 50)[0] + 1
                l = np.concatenate([roll(seg, W) for seg in np.split(raw, cut)])
                ntot = c.get("steps") or (s.max() + 1)  # each run's own planned length: a running run ends before 1
                xx = s / ntot if by_fraction else s
                if len(cut):
                    xx = np.insert(xx.astype(float), cut, np.nan); l = np.insert(l, cut, np.nan)
                # controls: thick and faded (dashes vanish on dense noisy curves); candidates: thin and solid on top
                a2.plot(xx, l, color=colr, lw=3.2 if is_ctrl else 1.3, alpha=0.35 if is_ctrl else 1.0,
                        zorder=1 if is_ctrl else 3, label=nm + (" (control)" if is_ctrl else ""))
    # Arms restarted into their old W&B run are read from the finishing attempt only (operator 19:45): the steps an
    # abandoned attempt left in W&B are dropped (wbread.spliced_ranges), and the control's restart point is marked.
    sw = sorted({(hi, b.get("steps") or ((b["train"][-1][0] + 1) if b["train"] else None)) for ctl in {p[1] for p in pairs}
                 for b in [R(ctl)] if b and not b.get("filled") for lo, hi in wb.wbread.spliced_ranges(ctl) if lo == 0})
    for k, (x, ntot) in enumerate(sw):
        if by_fraction and not ntot:
            continue
        a1.axvline(x / ntot if by_fraction else x, color=GRAY, ls=":", lw=1.4, zorder=0, gid="switch",
                   label="control restarted: its finishing attempt is in W&B from here" if k == 0 else None)
    a1.axhline(0, color="black", lw=1.2)
    if not any(len(ln.get_xdata()) for ln in a1.get_lines()[:-1] if ln.get_gid() != "switch"):
        a1.set_xlim(0, 1.0 if by_fraction else (total_steps or 1))
        a1.text(0.5, 0.5, "waiting for runs to start", transform=a1.transAxes, ha="center", va="center", fontsize=12, color=GRAY)
    if ylim:
        a1.set_ylim(*ylim)
    if total_steps and not by_fraction:
        a1.set_xlim(0, total_steps)  # the whole run, even when a control is read from a late finishing attempt
    xl = "fraction of training (each run's own steps)" if by_fraction else "step"
    a1.set_xlabel(xl); a1.set_ylabel("train-loss gap, candidate − control" + ("" if by_fraction else " (100-step mean)"))
    a1.set_title(title, loc="left"); style(a1)
    h1, l1 = a1.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper left", bbox_to_anchor=(0.065, 0.33), frameon=False, fontsize=9,
               title="candidate − control", title_fontsize=9, alignment="left")
    # raw panels start at 10% of training (person 2026-12-06): before that the early drop sets the y range and the
    # curves carry no information; y is fitted to what is shown, per panel
    multi = len(axes2) > 1
    fig.text(0.565, 0.965 if multi else 0.945, ("Raw curves (y fitted to the last 70%)" if multi else f"Raw curves · {settings[0]} (y fitted to the last 70%)"),
             fontsize=12, weight="bold")
    if multi:
        fig.text(0.775, 0.375, xl, ha="center", fontsize=11)
    h, l = [], []
    for k, (st, a2) in enumerate(axes2.items()):
        r, c = divmod(k, cols)
        lines = [ln for ln in a2.get_lines() if len(ln.get_xdata())]
        xmax = 1.0 if by_fraction else (total_steps or (max(float(np.nanmax(ln.get_xdata())) for ln in lines) * 1.01
                                                        if lines else 1.0))
        x0 = 0.1 * xmax
        a2.set_xlim(x0, xmax)
        # y is fitted to the last 70% of training (person 2026-12-06): the 10-30% stretch leaves through the top,
        # so differences of a few 1e-3 stay visible; a run not yet past 30% is fitted to what it has
        ys = np.array([y for ln in lines for x, y in zip(ln.get_xdata(), ln.get_ydata())
                       if np.isfinite(x) and np.isfinite(y) and x >= 0.3 * xmax], float)
        if not len(ys):
            ys = np.array([y for ln in lines for x, y in zip(ln.get_xdata(), ln.get_ydata())
                           if np.isfinite(x) and np.isfinite(y) and x >= x0], float)
        if len(ys):
            lo, hi = float(ys.min()), float(ys.max()); pad = 0.04 * max(hi - lo, 0.01)
            a2.set_ylim(lo - pad, hi + pad)
        else:
            a2.text(0.5, 0.5, "no run past 10% yet", transform=a2.transAxes, ha="center", va="center", fontsize=10,
                    color=GRAY)
        if multi:
            a2.set_title(st, loc="left", fontsize=10, pad=3)
        else:
            a2.set_xlabel(xl)
        if c == 0:
            a2.set_ylabel(f"train loss ({W}-step mean)" if rows == 1 else "train loss", fontsize=10 if multi else None)
        if len(axes2) > 2:
            a2.tick_params(labelsize=8)
        style(a2)
        hh, ll = a2.get_legend_handles_labels(); h += hh; l += ll
    # the raw panels' candidates have the left legend's colors; their own legend names only the controls
    seen = {}
    for hh, ll in zip(h, l):
        if ll.endswith("(control)"):
            seen.setdefault(ll, hh)
    fig.legend(seen.values(), seen.keys(), loc="upper left", bbox_to_anchor=(0.72, 0.33), frameon=False, fontsize=9,
               title="controls (thick faded); candidates are the thin lines", title_fontsize=9,
               alignment="left")
    if note:
        fig.text(0.01, 0.01, note, fontsize=9, color=GRAY)
    pdf.savefig(fig); fig.savefig(OUT / fname, dpi=150); plt.close(fig)


def default_v1_ladders():
    """(current, faded): default v1 per rung on each ladder. The 2-layer-block ladder becomes current only when every one
    of its controls has finished (DECISIONS 16:35); until then the 8-block ladder is current and the new one is shown
    faded as "in progress". Returns ((name, {rung: paloma}), (name, {rung: paloma}))."""
    old = {r: f for r, rid in LADDER_REFS["default_v1_runs"].items() if (f := final(R(rid)))}
    new_runs = LADDER_REFS["default_v1_runs_2layer"]
    new = {r: f for r, rid in new_runs.items() if (f := final(R(rid)))}
    if len(new) == len(new_runs):
        return ("default v1 (2-layer blocks)", new), ("default v1 (8 blocks, old ladder)", old)
    return ("default v1 (8 blocks)", old), ("default v1 (2-layer blocks, in progress)", new)


def page_ladder_paloma(pdf):
    """Final Paloma vs training compute for the reference recipes and default v1 (left), and each recipe minus default v1
    at the same rung (right). Candidates are added here when they reach the ladder (LADDER_CANDIDATES)."""
    comp = LADDER_REFS["compute"]
    rungs = [r for r in ("d512", "d768", "d1024", "d1280", "d1536")]
    series = {k: dict(v) for k, v in LADDER_REFS["paloma"].items()}
    (v1name, v1), (fadename, fade) = default_v1_ladders()
    series = {v1name: v1, **series}
    for name, runs in LADDER_CANDIDATES.items():
        series[name] = {rung: f for rung, rid in runs.items() if (f := final(R(rid)))}
    cols = {v1name: "black", "X0250": CAT[0], "X0281": CAT[1], "X0287v2": CAT[2]}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.6))
    fr = [r for r in rungs if r in fade]
    if fr:
        a1.plot([comp[r] for r in fr], [fade[r] for r in fr], "o--", color="black", alpha=0.3, lw=1.6, ms=4, label=fadename)
        frr = [r for r in fr if r in v1]
        if frr:
            a2.plot([comp[r] for r in frr], [fade[r] - v1[r] for r in frr], "o--", color="black", alpha=0.3, lw=1.6, ms=4,
                    label=fadename)
    for i, (name, d) in enumerate(series.items()):
        rs = [r for r in rungs if r in d]
        if not rs:
            continue
        c = cols.get(name, CAT[(i + 3) % len(CAT)])
        a1.plot([comp[r] for r in rs], [d[r] for r in rs], "o-", color=c, lw=2.4 if name == v1name else 1.6,
                ms=5, label=name)
        if name != v1name:
            rr = [r for r in rs if r in v1]
            if rr:
                a2.plot([comp[r] for r in rr], [d[r] - v1[r] for r in rr], "o-", color=c, lw=1.6, ms=5, label=name)
    a1.set_xscale("log"); a2.set_xscale("log")
    a1.set_xlabel("training compute (FLOPs, analytic, input embedding excluded)")
    a1.set_ylabel("final Paloma macro loss")
    a1.set_title("Ladder · final Paloma by rung (d512 → d1536)", loc="left")
    for r in rungs:
        a1.annotate(r, (comp[r], max(d.get(r, 0) for d in series.values())), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8.5, color=GRAY)
    a1.legend(frameon=False); style(a1)
    a2.axhline(0, color="black", lw=2.0, label=v1name)
    a2.axhspan(-0.003, 0.003, color=ORANGE, alpha=0.12, lw=0, label="±0.003 (decision bar)")
    a2.set_xlabel("training compute (FLOPs)")
    a2.set_ylabel(f"final Paloma − {v1name} at the same rung (below 0 = better)")
    a2.set_title("Ladder · difference to default v1", loc="left")
    a2.legend(frameon=False, fontsize=9); style(a2)
    miss = [r for r in rungs if r not in v1]
    fig.text(0.01, 0.005, "Seeds differ between the reference recipes (seed 0) and default v1 (d768 s8, d1024 s2, d1280 s1, d1536 s0)."
             + (f" default v1 at {', '.join(miss)}: not finished yet." if miss else "") + " X0250 has no d1536 run.",
             fontsize=9, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    pdf.savefig(fig); fig.savefig(OUT / "ladder.png", dpi=150); plt.close(fig)


def page_ladder_ce(pdf):
    """CE against the Belay MuonH baseline ladder (s7n runs; d1536 = the fit until the baseline run finishes), per rung,
    for default v1, the reference recipes and ladder candidates. Method in ../ce.py; reproduces issue 11785's figure."""
    comp = LADDER_REFS["compute"]
    B = LADDER_REFS["belay_baseline"]
    base = [(comp[r], L) for r, L in B["paloma"].items()]
    d1536 = final(R(B["d1536_run"]))
    if d1536:
        base.append((comp["d1536"], d1536))
    rungs = ["speedrun", "d512", "d768", "d1024", "d1280", "d1536"]
    (v1name, v1), (fadename, fade) = default_v1_ladders()
    series = {v1name: v1, fadename: fade}
    series.update({k: dict(v) for k, v in LADDER_REFS["paloma"].items()})
    for name, runs in LADDER_CANDIDATES.items():
        series[name] = {r: f for r, rid in runs.items() if (f := final(R(rid)))}
    cols = {v1name: "black", fadename: "black", "X0250": CAT[0], "X0281": CAT[1], "X0287v2": CAT[2]}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.6))
    bc = sorted(base)
    a1.plot([c for c, _ in bc], [l for _, l in bc], "o-", color=GRAY, lw=2.0, ms=5, label="Belay MuonH baseline (runs)")
    cc = np.geomspace(comp["speedrun"] * 0.8, comp["d1536"] * 1.25, 100)
    f = B["fit"]
    a1.plot(cc, f["E"] + f["A"] * cc ** -f["alpha"], ":", color=GRAY, lw=1.2, label="baseline fit")
    for i, (name, d) in enumerate(series.items()):
        rs = [r for r in rungs if r in d]
        if not rs:
            continue
        c = cols.get(name, CAT[(i + 3) % len(CAT)])
        lw = 2.6 if name == v1name else 1.6
        kw = dict(alpha=0.3, ls="--") if name == fadename else dict(ls="-")
        a1.plot([comp[r] for r in rs], [d[r] for r in rs], marker="o", color=c, lw=lw, ms=5, label=name, **kw)
        ys = [ce_of(d[r], comp[r], base, f) for r in rs]
        a2.plot([comp[r] for r in rs], ys, marker="o", color=c, lw=lw, ms=5, label=name, **kw)
        if name == v1name:
            for r, y in zip(rs, ys):
                a2.annotate(f"{y:.2f}×", (comp[r], y), textcoords="offset points", xytext=(0, 7), ha="center",
                            fontsize=8.5, color="black", weight="bold")
    for a in (a1, a2):
        a.set_xscale("log")
        a.set_xticks([comp[r] for r in rungs], rungs)
        a.minorticks_off()
        a.set_xlabel("training compute (FLOPs), by rung")
        style(a)
    a1.set_ylabel("final Paloma macro loss"); a1.set_title("Ladder · final Paloma with the Belay baseline", loc="left")
    a1.legend(frameon=False, fontsize=8.5)
    a2.axhline(1.0, color=GRAY, lw=1.2)
    a2.set_ylabel("compute efficiency vs the Belay MuonH baseline (×)")
    a2.set_title("Ladder · compute efficiency (CE)", loc="left")
    a2.legend(frameon=False, fontsize=8.5)
    note = ("CE = baseline compute needed for the same loss ÷ the run's compute; between baseline rungs log C is interpolated "
            "in log L. d1536: " + ("the baseline run." if d1536 else "vs the baseline fit (the Belay baseline d1536 run is "
            "still training)."))
    fig.text(0.01, 0.005, note, fontsize=9, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    pdf.savefig(fig); fig.savefig(OUT / "ladder-ce.png", dpi=150); plt.close(fig)


def page_verdicts(pdf):
    """VERDICTS.md (the lead's table) as a page; run ids only in the small gray lookup columns."""
    rows, header = [], None
    for line in VERDICTS.read_text().splitlines() if VERDICTS.exists() else []:
        if not line.startswith("|") or set(line.replace("|", "").strip()) <= set("-: "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
        else:
            rows.append(cells)
    fig = plt.figure(figsize=(14, 1.8 + 0.42 * max(len(rows), 1)))
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.84]); ax.axis("off")
    fig.text(0.02, 0.95, "Verdicts · every comparison against default v1 (the lead's VERDICTS.md)", fontsize=13, weight="bold")
    if not header:
        ax.text(0.0, 0.5, "VERDICTS.md not found", fontsize=11, color=GRAY)
    elif not rows:
        ax.text(0.0, 0.6, "No comparison has finished yet.", fontsize=11, color=GRAY)
    if header and rows:
        idcols = {i for i, h in enumerate(header) if h.lower() in ("run", "control")}
        order = [i for i in range(len(header)) if i not in idcols] + sorted(idcols)
        t = ax.table(cellText=[[r[i] if i < len(r) else "" for i in order] for r in rows],
                     colLabels=[header[i] for i in order], loc="upper left", cellLoc="left")
        t.auto_set_font_size(False); t.set_fontsize(8.5); t.scale(1, 1.4)
        for (r, cidx), cell in t.get_celld().items():
            cell.set_edgecolor("#DDDDDD")
            if r == 0:
                cell.set_text_props(weight="bold"); cell.set_facecolor("#F2F2F2")
            elif order[cidx] in idcols:
                cell.set_text_props(color=GRAY, fontsize=7.5)
    pdf.savefig(fig); fig.savefig(OUT / "verdicts.png", dpi=150); plt.close(fig)


def page_ladder(pdf):
    if not LADDER_PNG.exists():
        return
    img = plt.imread(LADDER_PNG)
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(11, 11 * h / w + 0.6))
    ax = fig.add_axes([0, 0, 1, 1 - 0.6 / (11 * h / w + 0.6)]); ax.imshow(img); ax.axis("off")
    fig.text(0.02, 0.985, "Ladder: final Paloma and compute efficiency (CE vs the Belay baseline ladder); d1536 baseline "
             "is a fit until the Belay MuonH baseline at d1536 finishes", fontsize=11, weight="bold", va="top")
    pdf.savefig(fig); plt.close(fig)


def listed_ids():
    """Run ids already on a hand-made list (their plain names win over the automatic ones)."""
    ids = {r for r, _ in OKLS_ARMS} | {OKLS_REF, OKLS_REF2} | {r for r, _, _ in CONTROLS}
    for lst in [v for k, v in globals().items() if k.endswith("_PAIRS")]:  # every hand-made pair list
        ids |= {p[0] for p in lst} | {p[1] for p in lst}
    return ids


def auto_pages(pdf, hand, title, fname, by_ladder_note, **kw):
    """The hand-made pairs plus every newer run of the stream found in the ledger, one page per ladder and at most 8
    candidates per page (a page never mixes ladders)."""
    groups = {}
    for p in hand:
        groups.setdefault("8 blocks", []).append(p)
    for lad, p in kw.pop("found"):
        groups.setdefault(lad, []).append(p)
    if not groups:
        groups["8 blocks"] = []
    n = 0
    for lad in sorted(groups, key=lambda x: x != "8 blocks"):
        ps = groups[lad]
        chunks = [ps[i:i + 8] for i in range(0, len(ps), 8)] or [[]]
        for j, chunk in enumerate(chunks):
            suffix = f" ({j + 1}/{len(chunks)})" if len(chunks) > 1 else ""
            name = fname if n == 0 else fname.replace(".png", f"-{n + 1}.png")
            page_pairs(pdf, chunk, title + suffix, name, ladder=lad, note=by_ladder_note, **kw)
            n += 1


def found(stream=None, setting=None, device=None, exclude=None):
    """[(ladder, pair)] for discovered candidates."""
    lad = {a["rid"]: a["ladder"] for a in discover.arms()}
    return [(lad[p[0]], p) for p in discover.pairs(CONTROLS, exclude or listed_ids(), stream=stream, setting=setting,
                                                   device=device)]


def main():
    lock = open(OUT / ".build.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)  # the 30-minute cron rebuild and the instrument agent never write at once
    t0 = time.time()
    wb.prefetch(listed_ids() | {a["rid"] for a in discover.arms()})  # benchmarks log no W&B run
    print(f"fetched W&B runs in {time.time() - t0:.0f} s")
    H100 = ("Speedrun s408 on H100, 3030 steps (equal steps). Equal time is applied once each method's H100 step time is "
            "measured; a slower method then gets proportionally fewer steps.")
    with PdfPages(PDF) as pdf:
        page_status(pdf)                                                                       # 1
        page_pairs(pdf, BUNDLE_PAIRS, "Bundle · bundle − default v1 at d512 and d768", "1b-bundle.png",
                   by_fraction=True, ylim=(-0.03, 0.03),
                   note="Bundle on TPU v4 at equal time (3.1% fewer steps: the parts' H100 overheads); control is the "
                        "finished H100 default v1 at the same rung and seed. x = fraction of training.")  # 1b
        page_pairs(pdf, BUNDLE_SPEEDRUN_PAIRS, "Bundle · bundle − default v1, speedrun (H100)", "bundle-speedrun.png",
                   ylim=(-0.03, 0.03), total_steps=3030,
                   note="Speedrun s408 on H100 at equal steps (3030); the bundle's step time is ×1.022 the control's. Same "
                        "seed, so the two runs see the same batch at each step.")  # 1c
        page_subsets(pdf, OUT / "1d-subset-search.png")                                         # 1d
        page_okls(pdf)                                                                         # 2  OKLS 1/2
        auto_pages(pdf, OKLS_V1_PAIRS, "OKLS 2/2 · OKLS on default v1 − default v1", "3-okls-vs-default.png", H100,
                   found=found("okls", "speedrun", "gpu"), ylim=(-0.06, 0.12), total_steps=3030)  # 3  OKLS 2/2
        page_kernel(pdf, OUT / "3k-okls-kernel-speed.png", controls=CONTROLS)                                    # 4  OKLS kernel speed
        auto_pages(pdf, SPARROW_V1_PAIRS, "Sparrow 1/2 · default v1 + Sparrow − default v1 (H100)",
                   "4-sparrow-vs-default.png", H100, found=found("sparrow", "speedrun", "gpu"), ylim=(-0.06, 0.06),
                   total_steps=3030)                                                           # 4
        auto_pages(pdf, SPARROW_PAIRS, "Sparrow 2/2 · TPU screens: with − without Sparrow", "5-sparrow-tpu.png",
                   "Equal-step screens on TPU v4.", found=found("sparrow", "speedrun", "tpu"), total_steps=3030,
                   ylim=(-0.06, 0.06))                                                         # 5
        auto_pages(pdf, DIR_V1_PAIRS, "Cheap directions · variant − default v1 (H100)", "6-directions-vs-default.png",
                   H100, found=found("directions", "speedrun", "gpu"), ylim=(-0.06, 0.06), total_steps=3030)  # 6
        lead = found("lead", "speedrun")
        if lead:
            auto_pages(pdf, [], "Lead's speedrun checks · variant − default v1", "6l-lead-vs-default.png", H100,
                       found=lead, ylim=(-0.06, 0.06), total_steps=3030)
        promo = [x for st in ("d512", "d768", "d1024", "d1280", "d1536") for x in found(setting=st)]
        if promo:
            auto_pages(pdf, [], "Promotions · candidate − default v1 at d512 and up", "6p-promotions.png",
                       "Each candidate against default v1 at the same setting and seed; x = fraction of training.",
                       found=promo, by_fraction=True, ylim=(-0.03, 0.03))
        page_pairs(pdf, AAE_PAIRS, "Ladder checks 1/2 · default v1 + embed LR ×4 − default v1", "7-aae.png",
                   by_fraction=True, ylim=(-0.03, 0.03),
                   note="Embedding LR ×4 is adopted only between rounds, and only if it wins at two or more rungs.")  # 7
        page_pairs(pdf, D1536_PAIRS, "Ladder checks 2/2 · d1536 reference runs − default v1", "8-d1536.png",
                   ylim=None, total_steps=35568,
                   note="These fill the d1536 point of the CE plot (no extrapolation). About 50 h each on 32 H100.")  # 8
        page_pairs(pdf, ladder_update_pairs(), "Ladder update · 2-layer blocks − 8 blocks", "8u-ladder-update.png",
                   by_fraction=True, ylim=(-0.03, 0.03), ladder="default v1",
                   note="Same recipe, seed and steps; only the AttnRes block size changes (d1280 is the same model on both "
                        "ladders). The ladder pages switch to 2-layer blocks once all of these have finished.")  # 8u
        page_ladder_paloma(pdf)                                                                # 9  Ladder 1/2
        page_ladder_ce(pdf)                                                                    # 10 Ladder 2/2 (CE)
        page_ladder(pdf)                                                                       # 10b issue-11785 CE figure
        page_verdicts(pdf)                                                                     # 11
    print("wrote", PDF)


if __name__ == "__main__":
    main()
