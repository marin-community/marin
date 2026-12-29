# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas", "numpy", "matplotlib"]
# ///
"""Main-text curriculum figure (Section 6.4, `figures/r_curricula.pdf`), 2026-12-04.

Every cell is a programming-languages BPB reduction (positive = lower loss) on one diverging scale
(linear, with |gain| <= 0.015 stretched to 30% of each half): best single-phase
mixture against proportional mixing (3.6% StarCoder; A, C) and best two-phase schedule against the best single-phase
mixture (B, D). Bottom block (C, D): the dense Nemotron-CC/StarCoder sweep, the 210M model's four token budgets by seven
S/D levels, selected mixtures retrained on five fresh paired seeds; Holm-significant gains boxed. Top block (A, B):
three scaling paths at S/D = 3.8%. The More tokens row and the shared start reuse the bottom block's S/D = 3.8% row
(the same runs); the More parameters and Both cells beyond the start come from the matched-compute sweep's fitted
quartic-ridge surfaces and are set in italic. Proportional mixing: wherever S/D >= 3.8%, the mean of the two sweeps'
proportional runs (deterministic aliases: 3.6% StarCoder never exhausts those subsets); otherwise the single run.

usage (from the repository root):
  uv run --no-project --with pandas --with numpy --with matplotlib python \
    experiments/domain_phase_mix/exploratory/two_phase_many/plot_curricula_gain_grid_20261204.py
then trim with the paper's revision_notes/20260914_figure_trim/trim_figures.py and copy figure.pdf/png to
figures/r_curricula.{pdf,png}."""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath

mpl.rcParams.update(
    {"text.usetex": False, "font.family": "DejaVu Sans", "font.size": 8, "axes.grid": False, "pdf.fonttype": 42}
)
INK, MUTED, FRAME = "#111111", "#444444", "#5A5A5A"
HERE = Path(__file__).resolve().parent
DEFAULTS = (
    Path("release_build_20261109b/data/starcoder"),
    HERE
    / "reference_outputs/starcoder_wsd80_matched_nd_stage1_20260731"
    / "optimum_scaling_20260802/discovered_optimum_scaling.csv",
    HERE / "reference_outputs/curricula_gain_grid_20261204",
)
data, matched_csv, out = (Path(a) for a in sys.argv[1:4]) if len(sys.argv) == 4 else DEFAULTS
out.mkdir(parents=True, exist_ok=True)
blocks = pd.read_csv(data / "starcoder_curricula.csv")
obs = pd.read_csv(data / "starcoder_observations.csv").set_index("observation_id")
matched = pd.read_csv(matched_csv).set_index("cell_id")
PROP_W = 0.036419
STEPS = ("03820", "07320", "14960", "28260")
D_CELLS = [
    "r0_shared_h0640_s03820",
    "r1_increase_d_h0640_s07320",
    "r2_increase_d_h0640_s14960",
    "r3_increase_d_h0640_s28260",
]
LEVELS = ["full", "m0125", "m025", "m050", "m100", "m200", "m400"]
SD_LABEL = {
    "full": ">100%",
    "m0125": "30%",
    "m025": "15%",
    "m050": "7.6%",
    "m100": "3.8%",
    "m200": "1.9%",
    "m400": "0.95%",
}
BUDGETS = sorted(blocks.materialized_tokens.unique())


def bpb(name):
    assert abs(obs.loc[name, "starcoder_weight"] - PROP_W) < 2e-4, name
    return float(obs.loc[name, "observed_bpb"])


def proportional(level, i):
    if level in ("m200", "m400"):
        return bpb(f"dss_r{i}d{STEPS[i]}_{level}_c028_s0711")
    return np.mean([bpb(f"dss_r{i}d{STEPS[i]}_full_c028_s0711"), bpb(f"s1_{D_CELLS[i]}_diag_prop")])


# bottom block: rows are S/D levels (least repetition first), columns are token budgets
C = np.zeros((7, 4))
Dm = np.zeros((7, 4))
Dsig = np.zeros((7, 4), bool)
for r, lev in enumerate(LEVELS):
    g = blocks[blocks.support_id == lev].sort_values("materialized_tokens")
    for i, (_, row) in enumerate(g.iterrows()):
        C[r, i] = proportional(lev, i) - row.fresh_tied_mean_bpb
        Dm[r, i] = row.mean_gain_bpb
        Dsig[r, i] = bool(row.holm_positive)
SHARED = LEVELS.index("m100")
# top block: More tokens row and the shared start reuse the bottom block's S/D = 3.8% row
PATHS = [
    ("More tokens", None),
    ("More parameters", ["r1_increase_n_h0896_s03820", "r2_increase_n_h1280_s03820", "r3_increase_n_h1664_s03820"]),
    ("Both", ["r1_increase_nd_h0768_s05380", "r2_increase_nd_h0896_s07820", "r3_increase_nd_h1024_s11420"]),
]
A = np.zeros((3, 4))
B = np.zeros((3, 4))
Bsig = np.zeros((3, 4), bool)
SIZE = [[""] * 4 for _ in range(3)]


def size(cell):
    r = matched.loc[cell]
    n, t = r.total_parameters, r.materialized_tokens
    return (f"{n / 1e9:.1f}B" if n >= 1e9 else f"{n / 1e6:.0f}M") + "/" + f"{t / 1e9:.1f}B"


for k, (_, cells) in enumerate(PATHS):
    for j in range(4):
        if cells is None or j == 0:
            A[k, j], B[k, j], Bsig[k, j] = C[SHARED, j], Dm[SHARED, j], Dsig[SHARED, j]
            SIZE[k][j] = size(D_CELLS[j])
        else:
            cell = cells[j - 1]
            r = matched.loc[cell]
            A[k, j] = bpb(f"s1_{cell}_diag_prop") - r.fitted_tied_bpb
            B[k, j] = r.fitted_gain_tied_minus_untied_bpb
            SIZE[k][j] = size(cell)
pd.DataFrame(C, index=[SD_LABEL[l] for l in LEVELS]).round(4).to_csv(out / "values_bottom_single_vs_proportional.csv")
pd.DataFrame(Dm, index=[SD_LABEL[l] for l in LEVELS]).round(4).to_csv(out / "values_bottom_two_vs_single.csv")
pd.DataFrame(A, index=[p[0] for p in PATHS]).round(4).to_csv(out / "values_top_single_vs_proportional.csv")
pd.DataFrame(B, index=[p[0] for p in PATHS]).round(4).to_csv(out / "values_top_two_vs_single.csv")
print("top A:\n", np.round(1000 * A).astype(int), "\nbottom C (3.8% row):", np.round(1000 * C[SHARED]).astype(int))
print("top B:\n", np.round(1000 * B, 1), "\nbottom D (3.8% row):", np.round(1000 * Dm[SHARED], 1))
computes = [matched.loc[c].compute_flops for c in D_CELLS]
VMAX = float(max(np.abs(C).max(), np.abs(A).max()))
cmap = mpl.colors.LinearSegmentedColormap.from_list("gain", ["#B5473A", "#E7A38F", "#F4F2EE", "#9CCDB1", "#3F8F69"])
VMAX = 0.36
KNEE, KNEE_F = 0.015, 0.30  # |gain| up to 0.015 (the two-phase range) gets 30% of each half of the scale


def _f(v):
    v = np.abs(np.asarray(v, dtype=float))
    return np.where(v <= KNEE, KNEE_F * v / KNEE, KNEE_F + (1 - KNEE_F) * (v - KNEE) / (VMAX - KNEE))


def _finv(u):
    u = np.abs(np.asarray(u, dtype=float))
    return np.where(u <= KNEE_F, KNEE * u / KNEE_F, KNEE + (u - KNEE_F) * (VMAX - KNEE) / (1 - KNEE_F))


norm = mpl.colors.FuncNorm((lambda x: np.sign(x) * _f(x), lambda y: np.sign(y) * _finv(y)), vmin=-VMAX, vmax=VMAX)


fig = plt.figure(figsize=(5.5, 4.75))
gs = fig.add_gridspec(
    2,
    5,
    width_ratios=[1, 0.11, 1, 0.05, 0.045],
    height_ratios=[3, 7],
    wspace=0.0,
    hspace=0.47,
    left=0.19,
    right=0.88,
    top=0.885,
    bottom=0.135,
)
MINUS = "\N{MINUS SIGN}"


def fmt(v, kind):
    s = f"{v:.3f}"
    return "0.000" if float(s) == 0 else s.replace("-", MINUS)


def text_color(v):
    # pick white or ink by WCAG contrast against the cell's own fill
    def lin(ch):
        return ch / 12.92 if ch <= 0.03928 else ((ch + 0.055) / 1.055) ** 2.4

    r, g, bl, _ = cmap(norm(v))
    L = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(bl)
    return "white" if 1.05 / (L + 0.05) > (L + 0.05) / (0.0056 + 0.05) else INK


SUB_FS = 5.3
SUBS = []


def draw(ax, mat, kinds, sig, sizes=None):
    im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            col = INK
            dy = -0.13 if sizes is not None else 0.0
            ax.text(
                j,
                i + dy,
                fmt(v, kinds[i][j]),
                ha="center",
                va="center",
                fontsize=6.6,
                color=col,
                fontweight="bold" if sig[i][j] else "normal",
                fontstyle="italic" if kinds[i][j] == "fitted" else "normal",
            )
            if sizes is not None:
                sub = ax.text(j, i + 0.27, sizes[i][j], ha="center", va="center", fontsize=SUB_FS, color=col)
                SUBS.append((ax, sub))
            if sig[i][j]:
                ax.add_patch(mpl.patches.Rectangle((j - 0.42, i - 0.40), 0.84, 0.80, fill=False, edgecolor=INK, lw=1.0))
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, pad=2, labelsize=6.6)
    return im


def frame_row(ax, row, ncols):
    ax.add_patch(
        mpl.patches.Rectangle(
            (-0.5, row - 0.5), ncols, 1.0, fill=False, edgecolor=FRAME, lw=1.1, ls=(0, (3, 1.6)), clip_on=False, zorder=5
        )
    )


top_kind_single = [["single"] * 4] + [["single"] + ["fitted"] * 3 for _ in range(2)]
top_kind_gain = [["fresh"] * 4] + [["fresh"] + ["fitted"] * 3 for _ in range(2)]
none_top = [[False] * 4 for _ in range(3)]
a = fig.add_subplot(gs[0, 0])
draw(a, A, top_kind_single, none_top, SIZE)
b = fig.add_subplot(gs[0, 2])
draw(b, B, top_kind_gain, Bsig.tolist())
c = fig.add_subplot(gs[1, 0])
draw(c, C, [["single"] * 4 for _ in range(7)], [[False] * 4 for _ in range(7)])
d = fig.add_subplot(gs[1, 2])
im = draw(d, Dm, [["fresh"] * 4 for _ in range(7)], Dsig.tolist())
for ax in (a, b):
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{x / 1e18:.1f}" for x in computes])
for ax in (c, d):
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{t / 1e9:.1f}B" for t in BUDGETS])
a.set_yticks(range(3))
a.set_yticklabels([p[0] for p in PATHS])
b.set_yticks([])
c.set_yticks(range(7))
c.set_yticklabels([SD_LABEL[l] for l in LEVELS])
d.set_yticks([])
for ax in (a, b):
    frame_row(ax, 0, 4)
for ax in (c, d):
    frame_row(ax, SHARED, 4)
cax = fig.add_subplot(gs[:, 4])
cb = fig.colorbar(
    im,
    cax=cax,
    ticks=[-0.01, 0, 0.01, 0.1, 0.2, 0.3],
    format=mpl.ticker.FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:g}".replace("-", MINUS)),
)
cb.set_label("BPB reduction", fontsize=7, labelpad=3)
cb.ax.tick_params(labelsize=6.3, length=2)
cb.ax.set_ylim(-0.016, VMAX)
for sp in cb.ax.spines.values():
    sp.set_linewidth(0.5)

fig.canvas.draw()
R = fig.canvas.get_renderer()
inv = fig.transFigure.inverted()


def ext(artist):
    return artist.get_window_extent(R).transformed(inv)


pa, pb, pc, pd_ = a.get_position(), b.get_position(), c.get_position(), d.get_position()
# panel titles: one size for all four, shrunk only if the longest would overhang its panel
TITLES = {
    "A": "Single-phase vs. proportional",
    "B": "Two-phase vs. single-phase",
    "C": "Single-phase vs. proportional",
    "D": "Two-phase vs. single-phase",
}
TITLE_FS = 7.2
letter_w = ext(probe := fig.text(0, 0, "A", fontsize=TITLE_FS, fontweight="bold")).width
probe.remove()
widths = []
for v in TITLES.values():
    t = fig.text(0, 0, v, fontsize=TITLE_FS)
    widths.append(ext(t).width)
    t.remove()
GAP = 0.010
scale = min(1.0, (pa.x1 - pa.x0) / (letter_w + GAP + max(widths)))
TITLE_ART = {}
for k, p in zip("ABCD", (pa, pb, pc, pd_), strict=True):
    TITLE_ART[k] = fig.text(p.x0, p.y1 + 0.009, k, ha="left", va="bottom", fontsize=TITLE_FS * scale, fontweight="bold")
    fig.text(p.x0 + (letter_w + GAP) * scale, p.y1 + 0.009, TITLES[k], ha="left", va="bottom", fontsize=TITLE_FS * scale)
# headers over the row-label columns
sd_head = fig.text(pc.x0 - 0.012, pc.y1 + 0.009, "$S/D$", ha="right", va="bottom", fontsize=6.6, color=MUTED)
# x-axis labels a fixed gap below their own tick labels
for axes, label in (((a, b), "Training compute ($10^{18}$ FLOPs)"), ((c, d), "Training tokens (210M model)")):
    for ax in axes:
        y = min(ext(t).y0 for t in ax.get_xticklabels())
        p = ax.get_position()
        xl = fig.text((p.x0 + p.x1) / 2, y - 0.010, label, ha="center", va="top", fontsize=6.4, color=MUTED)
        if ax is a:
            top_xlabel = xl
        if ax is c:
            bot_xlabel = xl
# bracket arrow: from the More tokens label down to the S/D = 3.8% label
src = ext(a.get_yticklabels()[0])
dst = ext(c.get_yticklabels()[SHARED])
x_bar = 0.016
gap = 0.008
y_top = (src.y0 + src.y1) / 2
y_bot = (dst.y0 + dst.y1) / 2
verts = [(src.x0 - gap, y_top), (x_bar, y_top), (x_bar, y_bot), (dst.x0 - gap, y_bot)]
fig.add_artist(
    mpl.patches.FancyArrowPatch(
        path=MPath(verts, [MPath.MOVETO, MPath.LINETO, MPath.LINETO, MPath.LINETO]),
        arrowstyle="-|>",
        mutation_scale=7,
        lw=0.9,
        color=FRAME,
        transform=fig.transFigure,
    )
)
row_h_bot = (pc.y1 - pc.y0) / 7
KEY_FS = 6.6
key1 = fig.text(
    x_bar,
    ext(bot_xlabel).y0 - 0.020,
    "$S/D$ is the number $S$ of unique StarCoder tokens available to a run, divided by its $D$ training tokens.",
    ha="left",
    va="top",
    fontsize=KEY_FS,
    color=MUTED,
)
key2 = fig.text(
    x_bar,
    ext(key1).y0 - 0.008,
    "StarCoder repeats once its weight exceeds $S/D$, and at a fixed weight a smaller $S/D$ means more passes.",
    ha="left",
    va="top",
    fontsize=KEY_FS,
    color=MUTED,
)
# one claim title per block of panels, sized so the longer one fits the figure width
BLOCK_TITLES = (
    "A second phase helps more as training tokens grow",
    "A second phase helps only in the longest runs with the most repetition",
)
BT_FS = 7.4
# the top title may run to the right edge (above the colorbar); the bottom one must stop before the colorbar
LEFT = x_bar + 0.016
room = (0.985 - LEFT, cax.get_position().x0 - 0.012 - LEFT)
fit = 1.0
for t, r in zip(BLOCK_TITLES, room, strict=True):
    probe = fig.text(0, 0, t, fontsize=BT_FS, fontweight="bold")
    fit = min(fit, r / ext(probe).width)
    probe.remove()
bt_fs = BT_FS * fit
BT = []
for t, (k1, k2) in zip(BLOCK_TITLES, (("A", "B"), ("C", "D")), strict=True):
    y = max(ext(TITLE_ART[k1]).y1, ext(TITLE_ART[k2]).y1) + 0.016
    BT.append(fig.text(LEFT, y, t, ha="left", va="bottom", fontsize=bt_fs, fontweight="bold", color=INK))
key1.set_x(LEFT)
key2.set_x(LEFT)
full = c.get_yticklabels()[0]
fb = ext(full)
fig.text(fb.x0 - 0.008, (fb.y0 + fb.y1) / 2, "full corpus", ha="right", va="center", fontsize=6.0, color=MUTED)
fig.savefig(out / "figure.pdf")
fig.savefig(out / "figure.png", dpi=300)
worst = min((max(abs(A).max(), abs(C).max()),))
print(
    "min ink contrast",
    round(
        (lambda L: (L + 0.05) / 0.0556)(
            sum(
                w * (ch / 12.92 if ch <= 0.03928 else ((ch + 0.055) / 1.055) ** 2.4)
                for w, ch in zip((0.2126, 0.7152, 0.0722), cmap(norm(worst))[:3], strict=True)
            )
        ),
        2,
    ),
    "| title scale",
    round(scale, 3),
    "| C title bottom",
    round(c.get_position().y1 + 0.009, 3),
    "vs A x-label bottom",
    round(ext(top_xlabel).y0, 3),
    "| widest sublabel / cell",
    round(max(ext(t).width for _, t in SUBS), 4),
    "/",
    round((a.get_position().x1 - a.get_position().x0) / 4, 4),
    "| block title fs",
    round(bt_fs, 2),
    "top title top",
    round(ext(BT[0]).y1, 3),
    "| bottom title bottom",
    round(ext(BT[1]).y0, 3),
    "vs A x-label bottom",
    round(ext(top_xlabel).y0, 3),
    "| bottom title x0/x1",
    round(ext(BT[1]).x0, 3),
    round(ext(BT[1]).x1, 3),
    "| key bottom",
    round(ext(key2).y0, 3),
    "right",
    round(max(ext(key1).x1, ext(key2).x1), 3),
    "| colorbar x0",
    round(cax.get_position().x0, 3),
    "bar",
    x_bar,
    "| wrote",
    out / "figure.pdf",
)
