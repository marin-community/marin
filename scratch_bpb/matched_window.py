# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mix25 base, LCE and SFT rungs at matched scoring windows (scratch).

Each stage is scored with the harness's 4,095-token and 65,535-token windows, so the stage deltas (LCE - base,
SFT - LCE) can be read at an identical window. Prints the per-rung table with session-bootstrap intervals, the paired
deltas in absolute and relative terms for all, copied and novel argument bytes, and BPB by token position inside the
scoring window for the 65K runs; draws BPB against total parameters.

A token's bytes for the position buckets are its own UTF-8 length, so bucket BPBs sum to within a token boundary of
the harness's span-byte denominators.

Usage: python -m scratch_bpb.matched_window <sessions.jsonl.gz> <bits dir> <tables dir> <params.jsonl> <plots dir>
           --tokenizer <dir or repo>
"""

import argparse
import ast
import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scratch_bpb import analyze, repo, spans, tables

RUNGS = ("d512", "d768", "d1024", "d1536")
STAGES = {"base": analyze.PURPLE, "lce": analyze.GREEN, "sft": analyze.BLUE}
# stage, window -> label pattern of the scored run
LABELS = {
    ("base", "4k"): "mix25_base_{r}",
    ("lce", "4k"): "mix25_lce_{r}_w4k",
    ("sft", "4k"): "mix25_sft_{r}_w4k",
    ("base", "65k"): "mix25_base_{r}_w65k",
    ("lce", "65k"): "mix25_lce_{r}",
    ("sft", "65k"): "mix25_sft_{r}",
}
MARIN_BOS_ID = 128000
WINDOW_TOKENS = {"4k": 4095, "65k": 65535}
SPLITS = ("bpb_tool_args", "args_novel", "args_copy")
DELTAS = (("lce", "base"), ("sft", "lce"))
BUCKETS = (0, 4096, 8192, 16384, 32768, 65537)


def ratio(frame: pd.DataFrame, metric: str, draws: np.ndarray) -> np.ndarray:
    """[point estimate, then one value per bootstrap draw] of a ratio-of-sums metric."""
    bits_column, bytes_column = analyze.METRICS[metric]
    bits, size = frame[bits_column].to_numpy(), frame[bytes_column].to_numpy()
    return np.concatenate([[bits.sum() / size.sum()], bits[draws].sum(1) / size[draws].sum(1)])


def cell(samples: np.ndarray, digits: int = 4) -> str:
    point, lo, hi = analyze.interval(samples)
    return f"{point:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def harness_plan():
    """The harness's ``swe_pretrain.bpb.plan``, compiled from its source so that torch is not needed here."""
    source = Path(repo.checkout()) / "swe_pretrain" / "bpb.py"
    tree = ast.parse(source.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "plan")
    namespace: dict = {}
    exec(compile(ast.Module([function], []), str(source), "exec"), namespace)
    return namespace["plan"]


def window_positions(plan, n: int, window: int, first_id: int) -> np.ndarray:
    """In-window position (0 = first slot of the prompt, BOS included) at which each of n tokens is scored."""
    position = np.zeros(n, np.int64)
    for lo, hi, scored_from, prepend in plan(n, window, MARIN_BOS_ID, first_id):
        position[scored_from:hi] = np.arange(scored_from, hi) - lo + (1 if prepend else 0)
    return position


def token_bytes(tokenizer, text: str) -> np.ndarray:
    offsets = np.asarray(tokenizer.encode(text, add_special_tokens=False).offsets, np.int64).reshape(-1, 2)
    widths = np.frombuffer(text.encode("utf-32-le"), np.uint32)
    byte_at = np.concatenate([[0], np.cumsum(1 + (widths > 0x7F) + (widths > 0x7FF) + (widths > 0xFFFF))])
    return byte_at[offsets[:, 1]] - byte_at[offsets[:, 0]]


def position_table(sessions: list[spans.Session], tokenizer_source: str, bits_dir: Path) -> pd.DataFrame:
    """Argument BPB by in-window position of the 65K runs, with the 4K-window base score of the same tokens."""
    tokenizer = spans.load_tokenizer(tokenizer_source)
    index = {s.id: i for i, s in enumerate(sessions)}
    plan = harness_plan()
    per_token = []
    for session in sessions:
        x = spans.labels(tokenizer, session.text)
        per_token.append(
            pd.DataFrame(
                {
                    "bytes": token_bytes(tokenizer, session.text),
                    "args": x.flags & spans.TOOL_ARGS > 0,
                    "position": window_positions(plan, len(x.ids), WINDOW_TOKENS["65k"], int(x.ids[0])),
                    "index": np.arange(len(x.ids)),
                }
            )
        )
    rows = []
    for rung in RUNGS:
        runs = {
            "base@65K": LABELS["base", "65k"].format(r=rung),
            "base@4K": LABELS["base", "4k"].format(r=rung),
            "lce@65K": LABELS["lce", "65k"].format(r=rung),
            "lce@4K": LABELS["lce", "4k"].format(r=rung),
        }
        frames = []
        for name, label in runs.items():
            stored = tables.load_bits(str(bits_dir / f"{label}.npz"))
            parts = []
            for k, sid in enumerate(stored["session_ids"]):
                part = per_token[index[sid]].copy()
                part["bits"] = stored["bits"][stored["offsets"][k] : stored["offsets"][k + 1]]
                part["session"] = sid
                parts.append(part)
            frame = pd.concat(parts, ignore_index=True).sort_values(["session", "index"], ignore_index=True)
            frames.append(frame.rename(columns={"bits": name}))
        merged = frames[0]
        for frame, name in zip(frames[1:], list(runs)[1:], strict=True):
            merged[name] = frame[name].to_numpy()
        scored = merged[merged["args"] & merged[list(runs)].notna().all(axis=1)]
        first = scored[scored["index"] < WINDOW_TOKENS["4k"]]  # same context in the 4K and 65K runs
        rows.append(
            {
                "rung": rung,
                "bucket": "sanity: first 4,095 tokens of a session",
                "arg_bytes": int(first.bytes.sum()),
                **{name: first[name].sum() / first.bytes.sum() for name in runs},
                "max_abs_bits_diff": float((first["base@65K"] - first["base@4K"]).abs().max()),
            }
        )
        for lo, hi in itertools.pairwise(BUCKETS):
            part = scored[(scored.position >= lo) & (scored.position < hi)]
            rows.append(
                {
                    "rung": rung,
                    "bucket": f"{lo // 1024}K-{hi // 1024}K",
                    "arg_bytes": int(part.bytes.sum()),
                    **{name: part[name].sum() / part.bytes.sum() for name in runs},
                }
            )
    table = pd.DataFrame(rows)
    table["base65K_over_base4K"] = table["base@65K"] / table["base@4K"]
    table["base65K_over_lce65K"] = table["base@65K"] / table["lce@65K"]
    return table


def plot_params(samples: dict, params: dict[str, dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6))
    xs = [params[f"base_{r}"]["total"] for r in RUNGS]
    for stage, color in STAGES.items():
        for window, style in (("65k", "-"), ("4k", "--")):
            points = [analyze.interval(samples[stage, window, r]["bpb_tool_args"]) for r in RUNGS]
            ys = [p[0] for p in points]
            errors = [[p[0] - p[1] for p in points], [p[2] - p[0] for p in points]]
            ax.errorbar(
                xs,
                ys,
                yerr=errors,
                ls=style,
                color=color,
                marker="o",
                ms=5,
                mfc=color if window == "65k" else "white",
                lw=1.6,
                capsize=2,
                label=f"{stage.upper() if stage != 'base' else 'base (4K-trained)'}, {window.upper()} window",
            )
    for x, rung in zip(xs, RUNGS, strict=True):
        ax.annotate(rung, (x, ax.get_ylim()[0]), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5])
    ax.get_yaxis().set_major_formatter(analyze.mpl.ticker.FormatStrFormatter("%.3g"))
    ax.minorticks_off()
    ax.set_xticks(xs, [f"{x / 1e9:.2f}B" for x in xs])
    ax.set_xlabel("total parameters (exact, from the export weights)", color=analyze.INK)
    ax.set_ylabel("dev AgenticBPB (bits per byte of tool-call arguments)", color=analyze.INK)
    ax.set_title(
        "Mix25 stages at matched scoring windows; 95% session-bootstrap intervals",
        fontsize=11,
        loc="left",
        color=analyze.INK,
    )
    analyze.style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sessions")
    parser.add_argument("bits", type=Path)
    parser.add_argument("tables", type=Path)
    parser.add_argument("params", type=Path)
    parser.add_argument("plots", type=Path)
    parser.add_argument("--tokenizer", required=True, help="tokenizer of the base and LCE rungs")
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    pd.set_option("display.width", 320, "display.max_columns", 30, "display.float_format", "{:.4f}".format)

    models = analyze.load(args.tables, wanted=None)
    params = {row["model"]: row for row in map(json.loads, args.params.read_text().splitlines())}
    count = len(models[LABELS["base", "4k"].format(r=RUNGS[0])])
    draws = np.random.default_rng(0).integers(0, count, (args.resamples, count))
    samples = {
        (stage, window, rung): {m: ratio(models[pattern.format(r=rung)], m, draws) for m in SPLITS}
        for (stage, window), pattern in LABELS.items()
        for rung in RUNGS
    }

    print("== Parameters")
    print(pd.DataFrame([params[f"base_{r}"] for r in RUNGS]).to_string(index=False))

    print(f"\n== BPB per rung, stage and window ({count} sessions)")
    for metric in SPLITS:
        rows = [
            {"metric": metric, "rung": r, **{f"{s}@{w}": cell(samples[s, w, r][metric]) for s, w in LABELS}}
            for r in RUNGS
        ]
        print(pd.DataFrame(rows).to_string(index=False))

    print("\n== Paired stage deltas at a matched window (later stage minus earlier stage)")
    rows = []
    for metric in SPLITS:
        for later, earlier in DELTAS:
            for window in WINDOW_TOKENS:
                for rung in RUNGS:
                    a, b = samples[later, window, rung][metric], samples[earlier, window, rung][metric]
                    rows.append(
                        {
                            "metric": metric,
                            "delta": f"{later}-{earlier}",
                            "window": window,
                            "rung": rung,
                            "absolute": cell(a - b),
                            "relative": cell(a / b - 1, 3),
                        }
                    )
    deltas = pd.DataFrame(rows)
    print(deltas.to_string(index=False))
    deltas.to_csv(args.tables / "table_matched_window_deltas.csv", index=False)

    print("\n== Window effect within a stage (65K window minus 4K window)")
    rows = []
    for metric in SPLITS:
        for stage in STAGES:
            for rung in RUNGS:
                a, b = samples[stage, "65k", rung][metric], samples[stage, "4k", rung][metric]
                rows.append(
                    {
                        "metric": metric,
                        "stage": stage,
                        "rung": rung,
                        "absolute": cell(a - b),
                        "relative": cell(a / b - 1, 3),
                    }
                )
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n== Argument BPB by position in the 65K scoring window")
    positions = position_table(spans.read_sessions(args.sessions), args.tokenizer, args.bits)
    print(positions.to_string(index=False))
    positions.to_csv(args.tables / "table_matched_window_positions.csv", index=False)

    args.plots.mkdir(parents=True, exist_ok=True)
    plot_params(samples, params, args.plots / "agentic_bpb_matched_window_vs_params.png")


if __name__ == "__main__":
    main()
