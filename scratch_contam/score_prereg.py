"""Score a committed pre-registration against the target rung's observed contamination results.

Parses the forecast table of ``preregistered_<target>.md``, computes the observed accuracy of each arm and cell on
the target (655 problems, 95% bootstrap CI), and prints forecast, observed and error, plus whether each forecaster
gets the arm ordering / effect sign right. Also plots predicted vs observed unhinted accuracy and arm effects.

Usage: python score_prereg.py <preregistered md> <results dir> <target> <out dir>
"""

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from preregister import ARMS, load

UNHINTED = ["law:truncation", "law:masking", "law:hinted_ensemble", "law:sigmoid_baseline", "delta:none@0.0"]
CELL_OF = {
    "law:truncation": ("none", 0.0), "law:masking": ("none", 0.0), "law:hinted_ensemble": ("none", 0.0),
    "law:sigmoid_baseline": ("none", 0.0), "delta:none@0.0": ("none", 0.0),
    "law:masking@m0.8": ("masking", 0.8), "delta:masking@0.8": ("masking", 0.8),
    "law:masking@m1.0": ("masking", 1.0), "delta:masking@1.0": ("masking", 1.0),
    "law:truncation@t1.0": ("truncation", 1.0), "delta:truncation@1.0": ("truncation", 1.0),
}
# `delta-effect:<method>@<H>` rows (target clean SFT unmeasured at pre-registration) forecast arm minus clean; they
# are scored as the target's observed clean accuracy plus that effect, under the matching `delta:` key.
DELTA_EFFECT = "delta-effect:"


def parse(md: Path) -> dict[str, dict[str, float]]:
    rows, header = {}, None
    for line in md.read_text().splitlines():
        if line.startswith("| forecast |"):
            header = [c.strip() for c in line.strip("|").split("|")][1:]
        elif header and line.startswith("| ") and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            rows[cells[0]] = {arm: float(re.match(r"[-\d.]+", v).group()) for arm, v in zip(header, cells[1:], strict=True)}
    return rows


def observed(t, method: str, hint: float, rng) -> tuple[float, float, float]:
    rows = t[t["method"] == "none"] if method == "none" else t[(t["method"] == method) & (t["hint"] == hint)]
    v = rows["rate"].to_numpy()
    boots = v[rng.integers(0, len(v), size=(2000, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def main() -> None:
    md, results, target, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    forecasts = parse(md)
    names = [name for _, name in ARMS]
    from preregister import label  # noqa: PLC0415 (same scratch directory)

    rng = np.random.default_rng(0)
    obs = {}
    for arm, name in ARMS:
        try:
            t = load(results, label(target, arm))
        except FileNotFoundError:
            continue
        obs[name] = {cell: observed(t, *cell, rng) for cell in set(CELL_OF.values())}
    for key in [k for k in forecasts if k.startswith(DELTA_EFFECT)]:
        cell_key = "delta:" + key.removeprefix(DELTA_EFFECT)
        cell = CELL_OF[cell_key]
        forecasts[cell_key] = {n: obs["clean SFT"][cell][0] + e for n, e in forecasts.pop(key).items()}
    print(f"# {target}: pre-registered forecast vs observed\n")
    first = next(iter(forecasts.values()))
    names = [n for n in names if n in first]
    obs = {n: v for n, v in obs.items() if n in first}
    print("| forecast | " + " | ".join(n for n in names if n in obs) + " | MAE, all arms | MAE, contaminated arms |")
    print("|---|" + "---|" * (len(obs) + 2))
    for key, values in forecasts.items():
        cell = CELL_OF[key]
        errs = [values[n] - obs[n][cell][0] for n in names if n in obs and n in values]
        parts = [f"{values[n]:.4f} vs {obs[n][cell][0]:.4f} ({values[n] - obs[n][cell][0]:+.4f})" for n in names if n in obs]
        contaminated = [values[n] - obs[n][cell][0] for n in names if n in obs and n in values and n != "clean SFT"]
        print(f"| {key} | " + " | ".join(parts) + f" | {np.mean(np.abs(errs)):.4f} | {np.mean(np.abs(contaminated)):.4f} |")
    print("\nObserved with 95% CI:")
    for n in names:
        if n in obs:
            print(f"- {n}: " + "; ".join(f"{m} H={h}: {v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]" for (m, h), v in sorted(obs[n].items())))

    clean = "clean SFT"
    if clean in obs and clean in first:
        print("\nArm effect vs clean (observed / forecast-implied), and sign agreement:")
        for key, values in forecasts.items():
            cell = CELL_OF[key]
            agree = []
            for n in names:
                if n == clean or n not in obs:
                    continue
                o = obs[n][cell][0] - obs[clean][cell][0]
                f = values[n] - values[clean]
                agree.append(np.sign(o) == np.sign(f))
            print(f"- {key}: sign right for {sum(agree)}/{len(agree)} arms")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    arms_seen = [n for n in names if n in obs]
    x = np.arange(len(arms_seen))
    for ax, keys, cell, title in (
        (axes[0], UNHINTED, ("none", 0.0), "unhinted accuracy"),
        (axes[1], ["law:masking@m1.0", "delta:masking@1.0"], ("masking", 1.0), "masking H=1 accuracy"),
    ):
        o = np.array([obs[n][cell] for n in arms_seen])
        ax.errorbar(x, o[:, 0], yerr=[o[:, 0] - o[:, 1], o[:, 2] - o[:, 0]], fmt="o", color="#1f1f1e", ms=7, capsize=3, label="observed", zorder=5)
        for i, key in enumerate(keys):
            ax.plot(x + 0.08 * (i + 1), [forecasts[key][n] for n in arms_seen], "D", mfc="none", ms=6, label=key)
        ax.set_xticks(x, arms_seen, rotation=25, fontsize=8)
        ax.set_title(f"{target}: {title}", fontsize=10, loc="left")
        ax.grid(color="#e4e3de", lw=0.6)
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    path = out / f"prereg_{target}_scored.png"
    fig.savefig(path, dpi=150)
    print("\nwrote", path)


if __name__ == "__main__":
    main()
