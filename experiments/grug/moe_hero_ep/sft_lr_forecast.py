# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Forecast the hero's held-out loss after SFT at each learning rate from a ladder sweep.

A power law fitted straight to the rungs' losses misses the hero because the ladder underestimates the hero's
loss before SFT. So the forecast is of a ratio, loss after SFT over loss before it:

- the SFT-loss ratio follows a power law in width, fitted per data seed and extrapolated to the hero;
- the replay-loss ratio has no width trend, so its forecast is the mean over rungs and seeds.

Multiplying a ratio by the hero's measured loss before SFT gives a loss. The input is a CSV with one row per
scored checkpoint: ``size`` (``d512``), ``lr_multiplier`` (0 for the rung's checkpoint before SFT),
``data_seed`` and ``scores``, the per-document CSV ``score_held_out.py`` wrote for it.

    python -m experiments.grug.moe_hero_ep.sft_lr_forecast --scores sweep.csv \
        --target-sft-loss 0.5951 --target-replay-loss 0.6199 --plot forecast.png
"""

import csv
import dataclasses
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import click
import matplotlib.pyplot as plt
import numpy as np
from rigging.filesystem.storage_path import StoragePath

from experiments.grug.moe_hero_ep.hero_recipe import HERO_MODEL_CONFIG

# Document sets under this prefix are SFT; every other set is replay.
SFT_SET_PREFIX = "sft/"
PRE_SFT = 0.0
LOSS_TICKS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0)


@dataclasses.dataclass(frozen=True)
class RungScore:
    """Held-out loss of one checkpoint, in nats per token."""

    width: int
    lr_multiplier: float
    """Multiple of the Mochi rule the SFT trained at; ``PRE_SFT`` for the rung's checkpoint before SFT."""
    data_seed: int
    sft_loss: float
    replay_loss: float


@dataclasses.dataclass(frozen=True)
class LrForecast:
    """Loss after SFT over loss before it at one learning rate, per rung and forecast to the target width."""

    lr_multiplier: float
    widths: tuple[int, ...]
    sft_ratio: np.ndarray
    """Shape ``[seeds, rungs]``."""
    replay_ratio: np.ndarray
    target_sft_ratio: float
    target_sft_ratio_sd: float
    """Spread of the per-seed forecasts; NaN with one seed."""
    target_replay_ratio: float
    width_exponent: float
    """Exponent of the power law through the seed-mean SFT ratios."""


def held_out_losses(documents: Iterable[Mapping[str, str]]) -> tuple[float, float]:
    """Token-weighted SFT and replay loss from per-document ``set``, ``tokens`` and ``nll`` rows."""
    totals = {True: [0.0, 0], False: [0.0, 0]}
    for document in documents:
        total = totals[document["set"].startswith(SFT_SET_PREFIX)]
        total[0] += float(document["nll"])
        total[1] += int(document["tokens"])
    for is_sft, (_, tokens) in totals.items():
        if tokens == 0:
            raise ValueError(f"no {'SFT' if is_sft else 'replay'} documents scored")
    return totals[True][0] / totals[True][1], totals[False][0] / totals[False][1]


def power_law(widths: Sequence[float], values: Sequence[float]) -> tuple[float, float]:
    """Exponent and coefficient of ``value = coefficient * width ** exponent``, least squares in log-log."""
    exponent, log_coefficient = np.polyfit(np.log(widths), np.log(values), 1)
    return float(exponent), float(np.exp(log_coefficient))


def forecast_ratios(scores: Sequence[RungScore], target_width: int) -> list[LrForecast]:
    """Forecast each learning rate's loss ratios at ``target_width``, lowest SFT ratio first.

    A seed counts for a learning rate only if every rung has it. A rung's loss before SFT is shared by all
    of its seeds, which start from the same checkpoint.
    """
    before = {score.width: score for score in scores if score.lr_multiplier == PRE_SFT}
    widths = tuple(sorted(before))
    if len(widths) < 2:
        raise ValueError(f"a power law in width needs pre-SFT scores for at least two rungs, got {widths}")
    after: dict[float, dict[int, dict[int, RungScore]]] = defaultdict(lambda: defaultdict(dict))
    for score in scores:
        if score.lr_multiplier != PRE_SFT:
            after[score.lr_multiplier][score.data_seed][score.width] = score

    forecasts = []
    for lr_multiplier, seeds in after.items():
        complete = [by_width for _, by_width in sorted(seeds.items()) if set(by_width) == set(widths)]
        if not complete:
            raise ValueError(f"no seed at {lr_multiplier:g}x covers every rung {widths}")
        sft = np.array([[run[w].sft_loss / before[w].sft_loss for w in widths] for run in complete])
        replay = np.array([[run[w].replay_loss / before[w].replay_loss for w in widths] for run in complete])
        per_seed = []
        for ratios in sft:
            exponent, coefficient = power_law(widths, ratios)
            per_seed.append(coefficient * target_width**exponent)
        forecasts.append(
            LrForecast(
                lr_multiplier=lr_multiplier,
                widths=widths,
                sft_ratio=sft,
                replay_ratio=replay,
                target_sft_ratio=float(np.mean(per_seed)),
                target_sft_ratio_sd=float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else math.nan,
                target_replay_ratio=float(replay.mean()),
                width_exponent=power_law(widths, sft.mean(axis=0))[0],
            )
        )
    return sorted(forecasts, key=lambda forecast: forecast.target_sft_ratio)


def read_scores(table: str) -> list[RungScore]:
    """Read the sweep table and aggregate each row's per-document scores."""
    scores = []
    for row in csv.DictReader(StoragePath(table).read_text().splitlines()):
        documents = csv.DictReader(StoragePath(row["scores"]).read_text().splitlines())
        sft_loss, replay_loss = held_out_losses(documents)
        scores.append(
            RungScore(
                width=int(row["size"].removeprefix("d")),
                lr_multiplier=float(row["lr_multiplier"]),
                data_seed=int(row["data_seed"]),
                sft_loss=sft_loss,
                replay_loss=replay_loss,
            )
        )
    return scores


def format_forecasts(
    forecasts: Sequence[LrForecast], target_sft_loss: float | None, target_replay_loss: float | None
) -> str:
    """One line per learning rate: ratios per rung, the target forecast, and losses where a pre-SFT loss is known."""
    lines = []
    for forecast in forecasts:
        rungs = " ".join(f"{ratio:.3f}" for ratio in forecast.sft_ratio.mean(axis=0))
        spread = "" if math.isnan(forecast.target_sft_ratio_sd) else f" ± {forecast.target_sft_ratio_sd:.3f}"
        line = (
            f"{forecast.lr_multiplier:>5g}x  seeds {len(forecast.sft_ratio)}  SFT ratio by rung {rungs}"
            f"  target {forecast.target_sft_ratio:.3f}{spread} (width^{forecast.width_exponent:+.2f})"
            f"  replay ratio {forecast.target_replay_ratio:.3f}"
        )
        if target_sft_loss is not None:
            line += f"  SFT loss {forecast.target_sft_ratio * target_sft_loss:.3f}"
        if target_replay_loss is not None:
            line += f"  replay loss {forecast.target_replay_ratio * target_replay_loss:.3f}"
        lines.append(line)
    return "\n".join(lines)


def plot_forecasts(
    forecasts: Sequence[LrForecast],
    before: Mapping[int, RungScore],
    target_width: int,
    target_sft_loss: float,
    target_replay_loss: float,
    output: Path,
) -> None:
    """Held-out loss against width on log-log axes: rung means, and each learning rate's forecast as a star.

    Each curve is the fitted ratio times the loss before SFT, interpolated in log-log between the rungs and
    the target's measured loss, so it ends on the star.
    """
    widths = forecasts[0].widths
    span = np.geomspace(widths[0] * 0.9, target_width * 1.1, 100)
    knots = np.log([*widths, target_width])
    panels = (
        ("Held-out SFT loss", [before[w].sft_loss for w in widths], target_sft_loss),
        ("Held-out replay loss", [before[w].replay_loss for w in widths], target_replay_loss),
    )
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    colors = plt.get_cmap("viridis")(np.linspace(0.05, 0.9, len(forecasts)))
    for axis, (title, rung_before, target_before) in zip(axes, panels, strict=True):
        is_sft = title == panels[0][0]
        before_curve = np.exp(np.interp(np.log(span), knots, np.log([*rung_before, target_before])))
        axis.plot(widths, rung_before, "o", color="0.5", label=f"before SFT: {target_before:.3f} measured (◆)")
        axis.plot([target_width], [target_before], "D", color="0.5")
        for forecast, color in zip(sorted(forecasts, key=lambda f: f.lr_multiplier), colors, strict=True):
            ratios = (forecast.sft_ratio if is_sft else forecast.replay_ratio).mean(axis=0)
            if is_sft:
                exponent, coefficient = power_law(widths, ratios)
                ratio_curve = coefficient * span**exponent
                target_ratio = forecast.target_sft_ratio
            else:
                ratio_curve = np.full_like(span, forecast.target_replay_ratio)
                target_ratio = forecast.target_replay_ratio
            axis.plot(span, ratio_curve * before_curve, "--", color=color, lw=1.1)
            label = f"{forecast.lr_multiplier:g}x: {target_ratio * target_before:.3f}"
            axis.plot(widths, ratios * np.array(rung_before), "o", color=color, label=label)
            axis.plot([target_width], [target_ratio * target_before], "*", color=color, ms=14)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xticks([*widths, target_width], [f"d{w}" for w in (*widths, target_width)])
        axis.minorticks_off()
        # A log axis spanning less than a decade labels only powers of ten; label the losses themselves.
        low, high = axis.get_ylim()
        ticks = [tick for tick in LOSS_TICKS if low <= tick <= high]
        axis.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
        axis.set_xlabel("Model width (log scale)")
        axis.set_ylabel("Loss, nats per token (log scale)")
        axis.set_title(title, loc="left", fontweight="bold")
        axis.grid(alpha=0.3)
        axis.legend(
            frameon=False, loc="lower left", title="SFT learning rate as a multiple of the Mochi rule: ★ forecast"
        )
    figure.tight_layout()
    figure.savefig(output, dpi=150)


@click.command()
@click.option("--scores", required=True, help="CSV of size, lr_multiplier, data_seed and scores path per checkpoint.")
@click.option(
    "--target-width",
    type=int,
    default=HERO_MODEL_CONFIG.hidden_dim,
    show_default=True,
    help="Width to forecast: the hero's.",
)
@click.option("--target-sft-loss", type=float, default=None, help="The target's measured SFT loss before SFT.")
@click.option("--target-replay-loss", type=float, default=None, help="The target's measured replay loss before SFT.")
@click.option(
    "--plot",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write a loss-against-width figure here; needs both target losses.",
)
def main(
    scores: str,
    target_width: int,
    target_sft_loss: float | None,
    target_replay_loss: float | None,
    plot: Path | None,
) -> None:
    rung_scores = read_scores(scores)
    forecasts = forecast_ratios(rung_scores, target_width)
    print(format_forecasts(forecasts, target_sft_loss, target_replay_loss))
    if plot is None:
        return
    if target_sft_loss is None or target_replay_loss is None:
        raise click.UsageError("--plot needs --target-sft-loss and --target-replay-loss")
    before = {score.width: score for score in rung_scores if score.lr_multiplier == PRE_SFT}
    plot_forecasts(forecasts, before, target_width, target_sft_loss, target_replay_loss, plot)


if __name__ == "__main__":
    main()
