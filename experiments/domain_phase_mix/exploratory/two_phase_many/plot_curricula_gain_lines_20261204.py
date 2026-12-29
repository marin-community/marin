# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas", "numpy", "matplotlib"]
# ///
"""Curriculum figure as line plots: main text (Section 6.4, `figures/r_curricula.pdf`) and appendix (E.2,
`figures/a_curricula_measured.pdf`), 2026-12-04.

Same data as plot_curricula_gain_grid_20261204.py (the heatmap version). Top row: BPB reduction against compute along
three scaling paths from a 210M model trained on 1.0B tokens at S/D = 3.8% (filled = fresh seeds, hollow = fitted
surfaces). Bottom row: BPB reduction against S/D, one line per token budget of the 210M model; red rings mark
Holm-significant two-phase gains. Dashed lines in A and C add the two-phase gain to the single-phase reduction. The
More Tokens runs (A, B) are the S/D = 3.8% column (C, D, marked by a gold band), so the More Tokens line shades through
the token-budget colors of C and D. The
main-text version shows two-phase gains below zero as zero; --measured draws them as measured, with 95% paired-t
intervals. Set in Noto Sans, Figure 1's typeface.

usage (from the repository root):
  uv run --no-project --with pandas --with numpy --with matplotlib python \
    experiments/domain_phase_mix/exploratory/two_phase_many/plot_curricula_gain_lines_20261204.py [--measured]
then copy figure.{pdf,png} to the paper's figures/r_curricula.{pdf,png} (figure_measured to a_curricula_measured) and
trim them with the paper's revision_notes/20260914_figure_trim/trim_figures.py."""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

for _file in ("NotoSans-Regular.ttf", "NotoSans-Bold.ttf", "NotoSans-Italic.ttf"):
    if (_font := Path.home() / "Library/Fonts" / _file).is_file():
        font_manager.fontManager.addfont(str(_font))
mpl.rcParams.update(
    {
        "text.usetex": False,
        "font.family": ["Noto Sans", "DejaVu Sans"],
        "font.size": 8,
        "axes.grid": False,
        "pdf.fonttype": 42,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Noto Sans",
        "mathtext.it": "Noto Sans:italic",
        "mathtext.bf": "Noto Sans:bold",
        "mathtext.fallback": "stixsans",
    }
)  # DejaVu and STIX only for glyphs Noto lacks
INK = "#111111"
HERE = Path(__file__).resolve().parent
DEFAULTS = (
    Path("release_build_20261109b/data/starcoder"),
    HERE
    / "reference_outputs/starcoder_wsd80_matched_nd_stage1_20260731"
    / "optimum_scaling_20260802/discovered_optimum_scaling.csv",
    HERE / "reference_outputs/curricula_gain_lines_20261204",
)
# --measured draws the appendix version: two-phase gains as measured, with 95% paired-t intervals. Without it, the
# main-text version shows two-phase gains below zero as zero (a schedule can keep the single-phase mixture).
MEASURED = "--measured" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--measured"]
data, matched_csv, out = (Path(a) for a in ARGS) if len(ARGS) == 3 else DEFAULTS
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
    "m400": "0.94%",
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
# top block: More Tokens row and the shared start reuse the bottom block's S/D = 3.8% row
PATHS = [
    ("More Tokens", None),
    ("More Parameters", ["r1_increase_n_h0896_s03820", "r2_increase_n_h1280_s03820", "r3_increase_n_h1664_s03820"]),
    ("Both", ["r1_increase_nd_h0768_s05380", "r2_increase_nd_h0896_s07820", "r3_increase_nd_h1024_s11420"]),
]
A = np.zeros((3, 4))
B = np.zeros((3, 4))
Bsig = np.zeros((3, 4), bool)
for k, (_, cells) in enumerate(PATHS):
    for j in range(4):
        if cells is None or j == 0:
            A[k, j], B[k, j], Bsig[k, j] = C[SHARED, j], Dm[SHARED, j], Dsig[SHARED, j]
        else:
            cell = cells[j - 1]
            r = matched.loc[cell]
            A[k, j] = bpb(f"s1_{cell}_diag_prop") - r.fitted_tied_bpb
            B[k, j] = r.fitted_gain_tied_minus_untied_bpb
pd.DataFrame(C, index=[SD_LABEL[l] for l in LEVELS]).round(4).to_csv(out / "values_bottom_single_vs_proportional.csv")
pd.DataFrame(Dm, index=[SD_LABEL[l] for l in LEVELS]).round(4).to_csv(out / "values_bottom_two_vs_single.csv")
pd.DataFrame(A, index=[p[0] for p in PATHS]).round(4).to_csv(out / "values_top_single_vs_proportional.csv")
pd.DataFrame(B, index=[p[0] for p in PATHS]).round(4).to_csv(out / "values_top_two_vs_single.csv")
print("top A:\n", np.round(1000 * A).astype(int), "\nbottom C (3.8% row):", np.round(1000 * C[SHARED]).astype(int))
print("top B:\n", np.round(1000 * B, 1), "\nbottom D (3.8% row):", np.round(1000 * Dm[SHARED], 1))
computes = [matched.loc[c].compute_flops for c in D_CELLS]

mpl.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "axes.labelsize": 6.6,
        "legend.fontsize": 6.0,
    }
)
GRID = "#d9d9d9"
CI = np.zeros((7, 4, 2))
for r, lev in enumerate(LEVELS):
    g = blocks[blocks.support_id == lev].sort_values("materialized_tokens")
    for i, (_, row) in enumerate(g.iterrows()):
        CI[r, i] = row.ci95_low, row.ci95_high
PATH_COL = {"More Parameters": "#E69F00", "Both": "#009E73"}  # More Tokens takes the token-budget colors
BUD_COL = ["#9ecae1", "#5ba3cf", "#2171b5", "#08306b"]
HIGHLIGHT = "#F3DC8E"  # the S/D = 3.8% column of C and D
SMALL = (-0.018, 0.02) if MEASURED else (-0.0012, 0.0165)  # y range of the two-phase panels
BIG = (-0.02, 0.37)
fig = plt.figure(figsize=(5.5, 4.12))
gs = fig.add_gridspec(2, 2, wspace=0.30, hspace=0.56, left=0.095, right=0.985, top=0.858, bottom=0.095)
ga = gs[0, 0].subgridspec(2, 1, height_ratios=[5.5, 1], hspace=0.08)
a, a_low = fig.add_subplot(ga[0]), None
a_low = fig.add_subplot(ga[1], sharex=a)
b, c, d = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
A_TOP = (0.19, 0.262)  # upper segment of A, around its lines
A_LOW = (-0.004, 0.02)  # lower segment of A, which keeps zero in view


def style(ax, ylim):
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.axhline(0, color="#555555", lw=0.8, zorder=1)


# Bright red rings mark Holm-significant gains; black edges were illegible on the dark-blue points.
SIG_RING = "#FF0000"


def marker(ax, x, y, col, measured, sig, yerr=None):
    if yerr is not None:
        ax.errorbar(x, y, yerr=yerr, fmt="none", ecolor=col, elinewidth=0.6, capsize=1.4, alpha=0.55, zorder=3)
    ax.plot(x, y, "o", ms=3.4, mfc=col if measured else "white", mec=col, mew=0.9, zorder=4)
    if sig:
        ax.plot(x, y, "o", ms=7.4, mfc="none", mec=SIG_RING, mew=1.0, zorder=4.5)


def gradient_line(ax, x, y, cols, lw, zorder, n=24):
    """A line whose color moves smoothly from cols[j] to cols[j + 1] between consecutive points."""
    segs, colors = [], []
    for j in range(len(x) - 1):
        c0, c1 = np.array(to_rgb(cols[j])), np.array(to_rgb(cols[j + 1]))
        t = np.linspace(0, 1, n + 1)
        px, py = x[j] + (x[j + 1] - x[j]) * t, y[j] + (y[j + 1] - y[j]) * t
        for k in range(n):
            segs.append([(px[k], py[k]), (px[k + 1], py[k + 1])])
            colors.append(c0 + (c1 - c0) * (k + 0.5) / n)
    ax.add_collection(LineCollection(segs, colors=colors, linewidths=lw, zorder=zorder, capstyle="round"))


# top row: three scaling paths against compute. The More Tokens runs are the S/D = 3.8% column of C and D, so the
# More Tokens line takes that column's token-budget colors, light to dark.
xc = np.log2(np.array(computes) / 1e18)
for ax, M, small in ((a, A, False), (b, B if MEASURED else np.maximum(B, 0), True)):
    for k in (1, 2, 0):  # More Tokens last, so its first point shows its 1.0B-token color
        label, cells = PATHS[k]
        if k == 0:
            gradient_line(ax, xc, M[k], BUD_COL, 1.4, 2)
        else:
            ax.plot(xc, M[k], "-", color=PATH_COL[label], lw=1.4, zorder=2)
        for j in range(4):
            col = BUD_COL[j] if k == 0 else PATH_COL[label]
            measured = cells is None or j == 0
            yerr = None
            if small and measured and MEASURED:
                lo, hi = CI[SHARED, j]
                yerr = [[M[k, j] - lo], [hi - M[k, j]]]
            marker(
                ax,
                xc[j],
                M[k, j],
                col,
                measured,
                bool(Bsig[k, j]) if small else False,
                yerr if (small and k == 0) else None,
            )
    if small:
        ax.set_xticks(xc)
        ax.set_xticklabels([f"{x / 1e18:.1f}" for x in computes])
        ax.set_xlabel("Training compute ($10^{18}$ FLOPs)")
        style(ax, SMALL)
GAIN_B = B if MEASURED else np.maximum(B, 0)
(two_phase_line,) = a.plot(xc, A[0] + GAIN_B[0], ls=(0, (3.5, 1.8)), color=BUD_COL[2], lw=1.1, zorder=2.5)
a.set_ylim(*A_TOP)
a.grid(axis="y", color=GRID, lw=0.5)
a.set_axisbelow(True)
a.spines["bottom"].set_visible(False)
a.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
a_low.set_ylim(*A_LOW)
a_low.set_yticks([0])
a_low.axhline(0, color="#555555", lw=0.8, zorder=1)
a_low.spines["top"].set_visible(False)
a_low.set_xticks(xc)
a_low.set_xticklabels([f"{x / 1e18:.1f}" for x in computes])
a_low.set_xlabel("Training compute ($10^{18}$ FLOPs)")
for ax_, y_ in ((a, 0.0), (a_low, 1.0)):  # break marks on the y axis
    ax_.plot(
        [-0.018, 0.018],
        [y_ - 0.02 * (5.5 if ax_ is a_low else 1), y_ + 0.02 * (5.5 if ax_ is a_low else 1)],
        transform=ax_.transAxes,
        color="#555555",
        lw=0.8,
        clip_on=False,
    )
more_tokens = tuple(Line2D([], [], color=c_, lw=1.4) for c_ in BUD_COL)
path_lines = [Line2D([], [], color=PATH_COL[l_], lw=1.4) for l_ in ("More Parameters", "Both")]
a.legend(
    [more_tokens, path_lines[0], path_lines[1], two_phase_line],
    ["More Tokens", "More Parameters", "Both", "More Tokens, two-phase"],
    handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
    loc="upper left",
    ncol=2,
    frameon=False,
    handlelength=1.6,
    columnspacing=0.8,
    borderaxespad=0.3,
)
# bottom row
xs = np.arange(7)
for ax, M, small in ((c, C, False), (d, Dm if MEASURED else np.maximum(Dm, 0), True)):
    for i, t in enumerate(BUDGETS):
        col = BUD_COL[i]
        dx = 0  # no horizontal offset: every point above a tick is the same S/D setting
        ax.plot(xs + dx, M[:, i], "-", color=col, lw=1.4 if i == 3 else 1.1, zorder=2, label=f"{t / 1e9:.1f}B tokens")
        for r in range(7):
            yerr = [[M[r, i] - CI[r, i, 0]], [CI[r, i, 1] - M[r, i]]] if (small and MEASURED) else None
            marker(ax, xs[r] + dx, M[r, i], col, True, bool(Dsig[r, i]) if small else False, yerr)
    ax.set_xticks(xs)
    ax.set_xticklabels([">100%", "30%", "15%", "7.6%", "3.8%", "1.9%", "0.94%"])
    ax.set_xlabel("Available unique StarCoder tokens / training tokens")
    style(ax, SMALL if small else BIG)
    ax.axvline(4, color=HIGHLIGHT, alpha=0.75, zorder=0.6, lw=7.5, solid_capstyle="butt")
    if not small:
        GAIN_D = Dm if MEASURED else np.maximum(Dm, 0)
        ax.plot(
            xs,
            C[:, 3] + GAIN_D[:, 3],
            ls=(0, (3.5, 1.8)),
            color=BUD_COL[3],
            lw=1.1,
            zorder=2.5,
            label="7.4B tokens, two-phase",
        )

    ax.text(
        4,
        0.985,
        "the More Tokens runs in A and B",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=5.3,
        color="#5f5232",
        linespacing=1.05,
    )
c.legend(loc="lower left", bbox_to_anchor=(0.0, 0.06), frameon=False, handlelength=1.6, borderaxespad=0.2)
for ax in (a, c):
    ax.set_ylabel("BPB reduction")
a.yaxis.set_label_coords(-0.135, 0.42)  # centred on A's two segments
# Titles say which way each reduction goes. A and C start both lines from
# proportional mixing: the dashed line keeps the two-phase gain on the single-phase scale, where B and D's
# zoomed axes would otherwise make it look large.
TITLES = {
    a: "$\\bf{A}$  From proportional to single- and two-phase",
    b: "$\\bf{B}$  From single-phase to two-phase",
    c: "$\\bf{C}$  From proportional to single- and two-phase",
    d: "$\\bf{D}$  From single-phase to two-phase",
}
for ax, t in TITLES.items():
    ax.set_title(t, loc="left", fontsize=7.0, pad=4)
fig.canvas.draw()
R = fig.canvas.get_renderer()
inv = fig.transFigure.inverted()
for ax in (c, d):
    lab = ax.xaxis.label
    w = lab.get_window_extent(R).width
    aw = ax.get_window_extent(R).width
    if w > aw:
        lab.set_fontsize(lab.get_fontsize() * aw / w)
fig.canvas.draw()
for ax0, t in (
    (a, "A second phase helps more as training tokens grow"),
    (c, "A second phase helps significantly only in the longest runs with the most repetition"),
):
    y = ax0.title.get_window_extent(R).transformed(inv).y1 + 0.026
    fig.text(0.02, y, t, ha="left", va="bottom", fontsize=7.4, fontweight="bold", color=INK)
_xl = min(ax_.xaxis.label.get_window_extent(R).transformed(inv).y0 for ax_ in (a_low, b))
_rb = min(
    t.get_window_extent(R).transformed(inv).y0
    for t in fig.texts
    if t.get_text().startswith("A second phase helps significantly only")
)
print(f"gap between top x labels and bottom row title: {(_xl - _rb) * fig.get_figheight():.2f} in")
stem = "figure_measured" if MEASURED else "figure"
fig.savefig(out / f"{stem}.pdf")
fig.savefig(out / f"{stem}.png", dpi=300)
print("wrote", out / f"{stem}.pdf")
