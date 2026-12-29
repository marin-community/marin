# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Fit-quality figures and table (Section 4.3 and Appendix B.2): predicted against measured objective BPB.

Every prediction follows the single-phase observatory's certify protocol, the one behind Table 10's rankings and the
paper's held-out results, on the Qwen3 360M/1.6B swarm. Out-of-fold predictions (five mixture-blocked folds, one fold
assignment) are read from the observatory runs that produced Table 10's rows. In-sample predictions for the swarm
runs and predictions for the frozen held-out set (505 runs at 425 Uncheatable and 264 OlmoBaseEval Easy coordinates,
each measured as its coordinate mean) come from each model's fit to the whole swarm, made here by the observatory's
own held-out fit; before anything is drawn, these refits must reproduce the held-out predictions that the observatory
stored for MARINER and tuned RegMix. Component predictions are aggregated with the panel's weights, and
the proportional anchor (swarm row 0) is in every fit and scored nowhere.

Outputs, in ``reference_outputs/fit_quality_scatter_20261209/``:

- ``fit_quality_main``: the main-text figure. Rows are MARINER, Olmix, and tuned RegMix; for each objective the
  columns are out of fold and the held-out set, on one range so their spreads of measured loss compare directly, and
  an equal-scale zoom on every held-out coordinate with lower measured loss than the best swarm run ("best held-out").
  The zoom's window is tinted in the held-out panel, the window's other coordinates are grey, and dotted lines mark
  the best swarm run's measured loss on both axes: points left of the vertical line measured below it, and points under
  the horizontal line are predicted below it.
- ``fit_quality_insample``: the appendix figure, in-sample beside out of fold on one range per objective.
- ``fit_quality_table.{csv,tex}``: RMSE, Spearman, and Pearson correlation of every set of mixtures in the two
  figures, for the three models, released RegMix, and the natural cubic spline; the LaTeX holds the tabular for the
  appendix table.
- ``fit_quality_obe_snr`` (preview) and ``fit_quality_obe_snr_scores.csv``: the main figure for the means of
  the OlmoBaseEval Easy components with SNR at least five and at least eight (Appendix tab:a-snr-subset's subsets),
  each with the repeat std of its own subset mean.

Both figures are drawn at the paper's 5.5 in text width, with each panel's RMSE and Spearman's rho on two lines
above it. Their grey bands are ±1 std of the objective over the ten
proportional repeats, the sample std that Appendix tab:a-snr reports as the repeat std.

usage: OMP_NUM_THREADS=1 uv run --offline --no-sync --with lightgbm==4.7.0 python -m \\
    experiments.domain_phase_mix.exploratory.two_phase_many.plot_fit_quality_scatter_20261209 [--workers 12]
"""

import argparse
import functools
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import matplotlib as mpl
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from scipy import stats

mpl.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.domain_phase_mix.exploratory.two_phase_many import (  # noqa: E402
    analyze_table9_snr_subset_validation_20260928 as snr_subsets,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (  # noqa: E402
    benchmark_single_phase_observatory_20260902 as benchmark,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (  # noqa: E402
    table9_snr_table_20260905 as snr,
)

REFERENCE = SCRIPT_DIR / "reference_outputs"
OUTPUT = REFERENCE / "fit_quality_scatter_20261209"
OBSERVATORY = {  # record id: (observatory model id, run holding its Table 10 out-of-fold predictions)
    "mariner": (
        "weibull_softplus_unscaled@kappa_floor_link_flat15_nocap",
        "single_phase_observatory_comparators_20260908",
    ),
    "olmix": ("olmix_loglinear_taskwise", "single_phase_observatory_mariner_ablations_20260908"),
    "regmix": ("lightgbm_regmix", "single_phase_observatory_regmix_released_20260926"),
    "regmix_official": ("lightgbm_regmix_released", "single_phase_observatory_regmix_released_20260926"),
    "spline": ("spline_log_epoch@kappa_floor_link_flat15_nocap", "single_phase_observatory_comparators_20260908"),
}
STORED_HELDOUT = {  # record id: run whose stored held-out predictions the refits must reproduce (the Olmix and
    # released-RegMix runs stored none)
    "mariner": "single_phase_observatory_comparators_20260908",
    "regmix": "single_phase_observatory_comparators_20260908",
}
# Whole-swarm fits read from an observatory run's stored shards instead of refitting: today's code refits the spline
# differently (by up to 0.26 BPB on held-out mixtures), and Table 10 and the trained proposals use the September fit.
STORED_FITS = {"spline": "single_phase_observatory_comparators_20260908"}
REPRODUCTION_TOLERANCE = 1e-6  # BPB, on aggregated held-out predictions

TARGETS = {"uncheatable": "Uncheatable Eval", "table9": "OlmoBaseEval Easy"}
SNR_SUBSETS = {"table9_snr5": "OlmoBaseEval Easy, SNR ≥ 5", "table9_snr8": "OlmoBaseEval Easy, SNR ≥ 8"}
NOISE_MATRIX = benchmark.DELPHI_NOISE_DIR / "noise_component_matrix.csv"  # proportional repeats x components
PROPORTIONAL_REPEATS = benchmark.DELPHI_NOISE_DIR / "noise_panel.csv"  # each proportional repeat's objectives
PROPORTIONAL_REPEAT_COUNT = 10
REPEAT_COLUMNS = {"uncheatable": "uncheatable_bpb", "table9": "table9_macro_bpb"}
MODELS = (  # record id, label, colour (Figure 7's); the figures' rows
    ("mariner", "MARINER", "#469C76"),
    ("olmix", "Olmix", "#CC79A7"),
    ("regmix", "RegMix (tuned)", "#B35806"),
)
TABLE_MODELS = (
    *MODELS,
    ("regmix_official", "RegMix (released)", "#E69F00"),
    ("spline", "Natural cubic spline", "#0072B2"),
)
LABELS = [label for _, label, _ in MODELS]

ANCHOR_ROW = 0
PAPER_WIDTH = 5.5
HEADER_STRIP = 0.14  # inches above the layout for the objective names
OBJECTIVE_RULE = "#B9C0C8"  # the rule under each objective name, spanning its panels
INK, GRID, DIAGONAL, BAND = "#111111", "#b8b8b8", "#b4b8c0", "#e3e5e9"
ZOOM_TINT, ZOOM_EDGE, CONTEXT = "#eaf0f8", "#8da2c2", "#b9bdc6"  # zoom window tint and edge, context points
FONT_DIR = Path.home() / "Library" / "Fonts"


@dataclass(frozen=True)
class Column:
    title: str
    frame: pd.DataFrame
    span: tuple[float, float]  # one range for both axes
    scored: pd.Index | None = None  # in the zoom, the points drawn in colour and scored; the rest are context
    best_swarm_run: float | None = None  # in the zoom, the swarm's lowest measured loss, drawn on both axes


def style() -> None:
    for face in ("Regular", "Bold", "Italic"):
        if (font := FONT_DIR / f"NotoSans-{face}.ttf").is_file():
            font_manager.fontManager.addfont(str(font))
    mpl.rcParams.update(
        {
            "font.family": ["Noto Sans", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Noto Sans",
            "mathtext.it": "Noto Sans:italic",
            "mathtext.bf": "Noto Sans:bold",
            "mathtext.fallback": "stixsans",
            "text.usetex": False,
            "font.size": 8,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.alpha": 0.72,
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def observatory_split_hash() -> str:
    """The certify tier's one-repeat split-manifest hash, computed as the observatory's command line computes it."""
    plan = benchmark.tier_plan("certify")
    panels = tuple(benchmark.load_panel(name) for name in plan.components) + tuple(
        benchmark.load_panel(f"{benchmark.STARCODER_PANEL_PREFIX}{curve}") for curve in plan.curves
    )
    tabular = tuple(panel for panel in panels if panel.kind == "tabular")
    curves = tuple(panel for panel in panels if panel.kind == "curve")
    manifest = pd.concat([benchmark.split_manifest(tabular, 1), benchmark.split_manifest(curves, 1)], ignore_index=True)
    return benchmark.manifest_hash(manifest)


def fit_whole_swarm(panel: benchmark.BenchPanel, out: Path, workers: int) -> None:
    """Fit every model to the whole swarm, per component, with the observatory's held-out fit (cached by protocol)."""
    split_hash = observatory_split_hash()
    jobs = [
        (model_id, panel.name, target, index)
        for model, (model_id, _run) in OBSERVATORY.items()
        if model not in STORED_FITS
        for target in TARGETS
        for index in range(len(panel.group(target).components))
    ]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        statuses = Parallel(n_jobs=workers, batch_size=1)(
            delayed(benchmark.fit_heldout_component)(*job, out, split_hash) for job in jobs
        )
    if "failed" in statuses:
        raise RuntimeError(f"{statuses.count('failed')} whole-swarm fits failed; see the shards in {out}")


def whole_swarm_predictions(
    panel: benchmark.BenchPanel, target: str, model_id: str, out: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-component in-sample predictions (panel rows) and held-out predictions (coordinates) of one model."""
    group = panel.group(target)
    fitted, heldout, coordinates = {}, {}, None
    for index, component in enumerate(group.components):
        payload = benchmark.load_shard(benchmark.heldout_shard_path(out, model_id, panel.name, target, index, component))
        if payload is None or str(payload["status"].item()) != "ok":
            raise FileNotFoundError(f"{model_id}/{target}/{component}: no whole-swarm fit")
        fitted[component], heldout[component] = payload["fit_prediction"], payload["prediction"]
        coordinates = payload["coordinate_id"].astype(str)
    return pd.DataFrame(fitted, index=range(panel.rows)), pd.DataFrame(heldout, index=coordinates)


@functools.cache
def component_table(run: str) -> pd.DataFrame:
    columns = ["model", "panel", "target", "component", "repeat", "row_index", "prediction"]
    return pd.read_csv(REFERENCE / run / "component_predictions.csv", usecols=columns)


def out_of_fold(panel: benchmark.BenchPanel, target: str, model_id: str, run: str) -> pd.DataFrame:
    """Per-component out-of-fold predictions (panel rows) from the observatory run behind Table 10's row."""
    group = panel.group(target)
    table = component_table(run)
    table = table[table.model.eq(model_id) & table.panel.eq(panel.name) & table.target.eq(target) & table.repeat.eq(0)]
    wide = table.pivot(index="row_index", columns="component", values="prediction").reindex(
        columns=list(group.components)
    )
    if wide.isna().any().any() or len(wide) != panel.rows - 1:
        raise ValueError(f"{model_id}/{target}: incomplete out-of-fold predictions in {run}")
    return wide


def heldout_measured(panel: benchmark.BenchPanel, target: str) -> pd.DataFrame:
    """Per-component coordinate means of the frozen held-out set, for the coordinates the benchmark scores."""
    bank, _query = benchmark.heldout_features(panel, target)
    _coordinates, components, _hashes = benchmark.heldout_registry()
    rows = components[components.panel.eq(panel.name) & components.target.eq(target)]
    wide = rows.pivot(index="coordinate_id", columns="component", values="bpb_mean")
    wide.index = wide.index.astype(str)
    return wide.reindex(index=bank.coordinate_id.astype(str), columns=list(panel.group(target).components))


def check_reproduction(target: str, model: str, heldout: pd.Series) -> None:
    """The whole-swarm refit must reproduce the held-out predictions the observatory run stored."""
    model_id, _run = OBSERVATORY[model]
    table = pd.read_csv(
        REFERENCE / STORED_HELDOUT[model] / "external_heldout_predictions.csv", dtype={"coordinate_id": str}
    )
    table = table[table.model.eq(model_id) & table.panel.eq(snr.PANEL) & table.target.eq(target)]
    stored = table.set_index("coordinate_id").prediction.reindex(heldout.index)
    gap = float((stored - heldout).abs().max())
    if not gap <= REPRODUCTION_TOLERANCE:
        raise ValueError(f"{target}/{model}: refit differs from {STORED_HELDOUT[model]} by {gap:.2e} BPB")


def subset_weights(panel: benchmark.BenchPanel, subset: str) -> np.ndarray:
    """Equal weights over the OlmoBaseEval Easy components in one SNR subset, zero elsewhere."""
    members = set(snr_subsets.subset_members()[subset])
    keys = panel.group("table9").components
    inside = np.array([snr_subsets.component_name(key) in members for key in keys])
    if inside.sum() != len(members):
        raise ValueError(f"{subset}: matched {inside.sum()} of {len(members)} components")
    return inside / inside.sum()


def proportional_repeat_sd(target: str) -> float:
    """Sample standard deviation of the objective over the ten proportional repeats."""
    repeats = pd.read_csv(PROPORTIONAL_REPEATS)[REPEAT_COLUMNS[target]]
    if len(repeats) != PROPORTIONAL_REPEAT_COUNT or repeats.isna().any():
        raise ValueError(f"{PROPORTIONAL_REPEATS.name}: expected {PROPORTIONAL_REPEAT_COUNT} measured repeats")
    return float(repeats.std(ddof=1))


def subset_repeat_sd(panel: benchmark.BenchPanel, weights: np.ndarray) -> float:
    """Standard deviation over the proportional repeats of the weighted component mean."""
    keys = list(panel.group("table9").components)

    def panel_key(column: str) -> str:  # the benchmark's own matching (_delphi_repeat_noise); MMLU keys are bare
        name = column.removeprefix("olmo_base_easy/table9/")
        return next(
            (key for key in (f"olmo_base_eval/easy_bpb/{name}", name.removesuffix("/bpb")) if key in keys), column
        )

    matrix = pd.read_csv(NOISE_MATRIX, index_col=0)
    matrix = matrix.rename(columns={column: panel_key(column) for column in matrix.columns}).reindex(columns=keys)
    if matrix.isna().any().any():
        raise ValueError("the noise matrix lacks an OlmoBaseEval Easy component")
    return float((matrix.to_numpy() @ weights).std(ddof=1))


def frames(
    panel: benchmark.BenchPanel, target: str, out: Path, weights: np.ndarray | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """In-sample, out-of-fold, and held-out frames: one aggregated prediction column per model plus ``measured``.

    ``weights`` aggregates the target's components (default: the objective's own weights).
    """
    group = panel.group(target)
    full = weights is None
    weights = group.aggregation_weights if full else weights
    measured = pd.Series(group.outcomes @ weights, index=range(panel.rows))
    observed = heldout_measured(panel, target).loc[:, weights > 0]
    complete = observed.notna().all(axis=1)  # a few Uncheatable coordinates lack a component score
    rebuilt = pd.Series(observed[complete].to_numpy() @ weights[weights > 0], index=observed.index[complete])
    if full:
        # The objective keeps the benchmark's coordinate means, which cover every coordinate; the component means must
        # reproduce them wherever every component was scored.
        bank, _query = benchmark.heldout_features(panel, target)
        mean_column = benchmark.HELDOUT_TARGET_COLUMNS[target][1]
        heldout_mean = pd.Series(bank[mean_column].to_numpy(float), index=bank.coordinate_id.astype(str))
        if not np.allclose(rebuilt, heldout_mean[rebuilt.index], atol=1e-9) or not np.allclose(
            measured, group.aggregate
        ):
            raise ValueError(f"{target}: component means do not reproduce the objective")
    else:
        heldout_mean = rebuilt
    insample, oof, heldout = {"measured": measured}, {"measured": measured}, {"measured": heldout_mean}
    for model, label, _colour in TABLE_MODELS:
        model_id, run = OBSERVATORY[model]
        shards = REFERENCE / STORED_FITS[model] if model in STORED_FITS else out
        fitted, predicted = whole_swarm_predictions(panel, target, model_id, shards)
        predicted = pd.Series(predicted.to_numpy() @ weights, index=predicted.index)
        if full and model in STORED_HELDOUT:
            check_reproduction(target, model, predicted)
        insample[label] = pd.Series(fitted.to_numpy() @ weights, index=fitted.index)
        heldout[label] = predicted.reindex(heldout_mean.index)
        wide = out_of_fold(panel, target, model_id, run)
        oof[label] = pd.Series(wide.to_numpy() @ weights, index=wide.index)
    frames = [
        pd.DataFrame(insample).drop(index=ANCHOR_ROW),
        pd.DataFrame(oof).drop(index=ANCHOR_ROW),
        pd.DataFrame(heldout),
    ]
    if any(frame.isna().any().any() for frame in frames):
        raise ValueError(f"{target}: a run or coordinate lacks a prediction")
    return frames[0], frames[1], frames[2]


def square(frame: pd.DataFrame) -> tuple[float, float]:
    values = np.concatenate([frame.measured.to_numpy()] + [frame[label].to_numpy() for label in LABELS])
    lo, hi = np.nanpercentile(values, [0.5, 99.5])
    pad = 0.06 * (hi - lo)
    return lo - pad, hi + pad


def zoom_column(heldout: pd.DataFrame, best_swarm_run: float) -> Column:
    """A square window around every held-out coordinate below the best swarm run and every model's predictions."""
    scored = heldout.index[heldout.measured < best_swarm_run]
    chosen = heldout.loc[scored]
    values = np.concatenate([chosen.measured.to_numpy(), chosen[LABELS].to_numpy().ravel()])
    lo, hi = float(values.min()), float(values.max())
    pad = 0.06 * (hi - lo)
    return Column("Best held-out", heldout, (lo - pad, hi + pad), scored, best_swarm_run)


def columns_for(insample: pd.DataFrame, oof: pd.DataFrame, heldout: pd.DataFrame) -> list[Column]:
    """In-sample, out of fold, held-out set, and the zoom; the two swarm columns share one range."""
    zoom = zoom_column(heldout, float(oof.measured.min()))
    lo, hi = square(heldout)
    margin = 0.02 * (hi - lo)  # the zoom window sits inside the held-out panel, clear of its spines
    swarm_span = square(pd.concat([insample, oof]))
    return [
        Column("In-sample", insample, swarm_span),
        Column("Cross-validated", oof, swarm_span),
        Column("Held-out set", heldout, (min(lo, zoom.span[0] - margin), max(hi, zoom.span[1]))),
        zoom,
    ]


def on_one_range(columns: list[Column]) -> list[Column]:
    """The main figure's columns: out of fold and the held-out set on one shared range, then the zoom."""
    _insample, oof, heldout, zoom = columns
    span = (min(oof.span[0], heldout.span[0]), max(oof.span[1], heldout.span[1]))
    return [replace(oof, title="Swarm (CV)", span=span), replace(heldout, span=span), zoom]


def draw_panel(axis, column: Column, model: tuple, sd: float) -> None:
    _, label, colour = model
    lo, hi = column.span
    xs = np.array([lo, hi])
    axis.fill_between(xs, xs - sd, xs + sd, color=BAND, linewidth=0, zorder=0.5)
    axis.plot(xs, xs, color=DIAGONAL, linewidth=0.8, zorder=1)
    scored = column.frame if column.scored is None else column.frame.loc[column.scored]
    if column.scored is not None:
        context = column.frame.drop(index=column.scored)
        axis.scatter(context.measured, context[label], s=2.2, color=CONTEXT, alpha=0.8, linewidths=0, zorder=1.8)
    axis.scatter(scored.measured, scored[label], s=2.2, color=colour, alpha=0.8, linewidths=0, zorder=2)
    if column.best_swarm_run is not None:
        for draw_line in (axis.axhline, axis.axvline):
            draw_line(column.best_swarm_run, color=ZOOM_EDGE, linewidth=0.6, linestyle=(0, (1.2, 1.6)), zorder=1.2)
    x, y = scored.measured.to_numpy(), scored[label].to_numpy()
    rmse, rho = float(np.sqrt(np.mean((y - x) ** 2))), float(stats.spearmanr(y, x).statistic)
    axis.annotate(  # a fixed offset in points, so the two lines clear the row label at every panel size
        f"RMSE {rmse:.4f}\nSpearman \u03c1 {rho:.2f}",
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(0, 1.5),
        textcoords="offset points",
        fontsize=5.5,
        color=colour,
        ha="left",
        va="bottom",
        linespacing=1.0,
    )
    axis.set_xlim(column.span)
    axis.set_ylim(column.span)
    axis.set_box_aspect(1)
    axis.xaxis.set_major_locator(MaxNLocator(3))
    axis.yaxis.set_major_locator(MaxNLocator(3))


def mark_zoom(source, zoom, column: Column) -> None:
    """Tint the zoom window in the held-out panel and give the zoom panel the same tint."""
    lo, hi = column.span
    source.add_patch(
        Rectangle((lo, lo), hi - lo, hi - lo, facecolor=ZOOM_TINT, edgecolor=ZOOM_EDGE, linewidth=0.6, zorder=0.3)
    )
    zoom.set_facecolor(ZOOM_TINT)


def side_by_side(
    columns_by_target: dict[str, list[Column]],
    pick: Callable[[list[Column]], list[Column]],
    sds: dict[str, float],
    titles: dict[str, str],
    height: float,
    path: Path,
) -> None:
    """Both objectives side by side, one row per model with its name above the row.

    Each column shares one range across the rows, so only the bottom row carries x tick labels.
    """
    width = len(pick(next(iter(columns_by_target.values()))))
    ratios = [1] * width + [0.12] + [1] * width
    fig, grid = plt.subplots(
        len(MODELS),
        2 * width + 1,
        figsize=(PAPER_WIDTH, height),
        constrained_layout=True,
        gridspec_kw={"width_ratios": ratios},
    )
    fig.get_layout_engine().set(
        w_pad=0.01, h_pad=0.019, wspace=0.02, hspace=0.0, rect=(0, 0, 1, 1 - HEADER_STRIP / height)
    )
    for axis in grid[:, width]:
        axis.set_visible(False)  # a spacer between the objectives
    for n, (target, columns) in enumerate(columns_by_target.items()):
        chosen, axes = pick(columns), grid[:, (width + 1) * n : (width + 1) * n + width]
        for r, model in enumerate(MODELS):
            if chosen[-1].scored is not None:
                mark_zoom(axes[r, -2], axes[r, -1], chosen[-1])
            for k, column in enumerate(chosen):
                axis = axes[r, k]
                draw_panel(axis, column, model, sds[target])
                axis.tick_params(labelsize=5, length=1.5, pad=1.5, labelbottom=r == len(MODELS) - 1)
                if r == 0:
                    letter = "ABCDEFGH"[width * n + k]
                    axis.set_title(f"{letter}. {column.title}", fontsize=6, fontweight="bold", loc="left", pad=22.5)
            if n == 0:
                axes[r, 0].annotate(
                    model[1],
                    xy=(0, 1),
                    xycoords="axes fraction",
                    xytext=(0, 14.5),
                    textcoords="offset points",
                    fontsize=6,
                    fontweight="bold",
                    color=model[2],
                    ha="left",
                    va="bottom",
                )
    fig.supxlabel("Measured BPB", fontsize=6)
    fig.supylabel("Predicted BPB", fontsize=6)
    for _ in range(2):  # run the layout to convergence, then freeze it, so each name stays centered over its panels
        fig.canvas.draw()
    fig.set_layout_engine("none")
    name_y = 1 - 0.003 * 3.1 / height
    rule_y = name_y - 9.5 / 72 / height
    for n, target in enumerate(columns_by_target):
        x0 = grid[0, (width + 1) * n].get_position().x0
        x1 = grid[0, (width + 1) * n + width - 1].get_position().x1
        fig.text((x0 + x1) / 2, name_y, titles[target], ha="center", va="top", fontsize=6.5, fontweight="bold")
        fig.add_artist(
            Line2D([x0, x1], [rule_y, rule_y], transform=fig.transFigure, color=OBJECTIVE_RULE, linewidth=0.6)
        )
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)


def score_rows(target: str, columns: list[Column]) -> list[dict]:
    """RMSE, Spearman, and Pearson correlation of every model on every set of mixtures the figures show."""
    rows = []
    for column in columns:
        frame = column.frame if column.scored is None else column.frame.loc[column.scored]
        for _, label, _ in TABLE_MODELS:
            x, y = frame.measured.to_numpy(), frame[label].to_numpy()
            rows.append(
                {
                    "target": target,
                    "set": column.title,
                    "model": label,
                    "n": len(frame),
                    "rmse": float(np.sqrt(np.mean((y - x) ** 2))),
                    "spearman": float(stats.spearmanr(y, x).statistic),
                    "pearson": float(stats.pearsonr(y, x).statistic),
                }
            )
    return rows


def latex_tabular(table: pd.DataFrame) -> str:
    """The appendix tabular: one row per model within each objective; bold marks each column's best value."""
    sets = list(dict.fromkeys(table["set"]))
    header_sets = " & ".join(rf"\multicolumn{{3}}{{c}}{{{name}}}" for name in sets)
    rules = "".join(rf"\cmidrule(lr){{{2 + 3 * k}-{4 + 3 * k}}}" for k in range(len(sets)))
    lines = [
        r"\begin{tabular}{l" + "rrr" * len(sets) + "}",
        r"\toprule",
        rf"& {header_sets} \\",
        rules,
        "Model" + r" & RMSE & $\rho$ & $r$" * len(sets) + r" \\",
        r"\midrule",
    ]
    for target, name in TARGETS.items():
        lines.append(rf"\multicolumn{{{1 + 3 * len(sets)}}}{{l}}{{\emph{{{name}}}}} \\")
        sub = table[table.target.eq(target)]
        formatted = {
            (row.set, row.model): (f"{row.rmse:.4f}", f"{row.spearman:.3f}", f"{row.pearson:.3f}")
            for row in sub.itertuples()
        }
        best = {}
        for column_set in sets:
            cells = [formatted[(column_set, label)] for _, label, _ in TABLE_MODELS]
            best[column_set] = (
                min(c[0] for c in cells),
                max(cells, key=lambda c: float(c[1]))[1],
                max(cells, key=lambda c: float(c[2]))[2],
            )
        for _, label, _ in TABLE_MODELS:
            cells = []
            for column_set in sets:
                for value, top in zip(formatted[(column_set, label)], best[column_set], strict=True):
                    text = value.replace("-", "$-$")
                    cells.append(rf"\textbf{{{text}}}" if value == top else text)
            lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    style()
    panel = benchmark.load_panel(snr.PANEL)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fit_whole_swarm(panel, args.output_dir, args.workers)
    columns_by_target, rows = {}, []
    for target in TARGETS:
        insample, oof, heldout = frames(panel, target, args.output_dir)
        columns_by_target[target] = columns_for(insample, oof, heldout)
        rows += score_rows(target, columns_by_target[target])
    sds = {target: proportional_repeat_sd(target) for target in TARGETS}
    insample_columns = lambda columns: columns[:2]  # noqa: E731
    side_by_side(columns_by_target, on_one_range, sds, TARGETS, 3.24, args.output_dir / "fit_quality_main")
    side_by_side(columns_by_target, insample_columns, sds, TARGETS, 4.56, args.output_dir / "fit_quality_insample")
    table = pd.DataFrame(rows)
    table.to_csv(args.output_dir / "fit_quality_table.csv", index=False)
    (args.output_dir / "fit_quality_table.tex").write_text(latex_tabular(table))
    print("Band half-widths (proportional repeat std):", {target: round(sd, 6) for target, sd in sds.items()})
    print(table.round(4).to_string(index=False))

    columns_by_subset, subset_rows, subset_sds = {}, [], {}
    for subset in SNR_SUBSETS:
        weights = subset_weights(panel, subset)
        insample, oof, heldout = frames(panel, "table9", args.output_dir, weights)
        columns_by_subset[subset] = columns_for(insample, oof, heldout)
        subset_rows += score_rows(subset, columns_by_subset[subset])
        subset_sds[subset] = subset_repeat_sd(panel, weights)
    side_by_side(columns_by_subset, on_one_range, subset_sds, SNR_SUBSETS, 3.24, args.output_dir / "fit_quality_obe_snr")
    subset_table = pd.DataFrame(subset_rows)
    subset_table.to_csv(args.output_dir / "fit_quality_obe_snr_scores.csv", index=False)
    print({subset: round(sd, 5) for subset, sd in subset_sds.items()})
    print(subset_table[subset_table.model.ne("RegMix (released)")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
