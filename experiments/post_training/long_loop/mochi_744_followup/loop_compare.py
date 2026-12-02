"""Iris CPU job: loop-incidence comparison, .744 shaped vs .735 unshaped.

All detection code is the frozen replay package (frozen_replay/, sha256-recorded
byte-identical copies of mochi-loop-detector-replay/replay). This script only loads
data, calls the frozen functions with their frozen constants, and aggregates.

Training side (retained rollouts, compare horizon: .744 native 6-50 vs .735 1-50):
  static family per row (tail-loop widened, non-anchored periodic, 8-gram degeneration),
  outcome-gated (pass / fail / infra), plus full-population response-length stats.
Micro210 side (both runs, full traces):
  static family + near-duplicate chain + timeout/length/S1 stops, per benchmark family.
Trainer telemetry fire rates (loop.penalty / non_termination) are aggregated separately
from finelog and merged into the final report.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.post_training.long_loop.mochi_744_followup import common
from experiments.post_training.long_loop.mochi_744_followup import runs as runs_cfg
from experiments.post_training.long_loop.mochi_744_followup.publish_traces import load_micro210_records

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("loop_compare")

STAMP = "2026.12.01.1"

# The frozen static family exactly as final_tables.py composes it. The modules are
# staged verbatim under frozen_replay/ and resolved through sys.path at runtime.
common.setup_frozen_replay()
from extensions import (  # noqa: E402 (needs sys.path setup)  # pyrefly: ignore[missing-import]
    e1_near_duplicate,
    episode_pairs,
)
from final_tables import (  # noqa: E402 (needs sys.path setup)  # pyrefly: ignore[missing-import]
    MAX_TURNS,
    PER_TURN_CAP,
    WIDENED,
    ngram_ratio,
    non_anchored_periodic,
)
from rolloutengine.repetition import (  # noqa: E402 (needs sys.path setup)  # pyrefly: ignore[missing-import]
    detect_tail_loop,
)

NGRAM_DEGENERATION_THRESHOLD = 0.5  # final_tables.py: "ng": (ngram_ratio(ids) or 1.0) < 0.5
E1_THETA = 0.8  # extensions.py union uses e1["0.8"]
S1_STOP = "repeat_stall"
TIMEOUT_STOP = "total_turn_timeout"
LENGTH_STOP = "length"


def frozen_file_hashes() -> dict[str, str]:
    hashes = {}
    sums = Path(common.FROZEN_DIR / "SHA256SUMS").read_text().splitlines()
    for line in sums:
        digest, name = line.split()
        hashes[name] = digest
    return hashes


def _optional_none(value):
    return None if value is None else value


def static_family(ids: list[int], mask: list[int] | None) -> dict:
    """The frozen final_tables family on one response."""
    eff_mask = mask if mask is not None else [1] * len(ids)
    ratio = ngram_ratio(ids)
    return {
        "widened_anchored": detect_tail_loop(ids, eff_mask, **WIDENED) is not None,
        "widened_non_anchored": non_anchored_periodic(ids),
        "ngram_degeneration": (ratio or 1.0) < NGRAM_DEGENERATION_THRESHOLD,
    }


def family_union(family: dict) -> bool:
    """final_tables.py union: 'widened non-anchored (E4b) | ngram' plus anchored widened."""
    return family["widened_anchored"] or family["widened_non_anchored"] or family["ngram_degeneration"]


def rate_block(hits: int, n: int) -> dict:
    rate, low, high = common.wilson_ci(hits, n)
    return {"hits": hits, "n": n, "rate": round(rate, 6), "wilson95_low": round(low, 6), "wilson95_high": round(high, 6)}


# ---------------------------------------------------------------- training side


def process_pkl(args):
    """Worker: frozen static family on every retained row of one dumped TrainingInputBatch.

    Probe-verified layout (2026-12-01): sequences/attention_mask [512, seq_w] (left-padded
    prompt+response); response_mask/loss_mask [512, W] aligned to the response window
    sequences[i][-W:] with W = metadata["response_length"] (scalar); prompt_exposure_keys[i]
    = [source_id, task_key]. No rewards persist, so rows are not outcome-gated here; the
    trainer telemetry carries the outcome-gated view.
    """
    prefix, step = args
    url = f"{prefix}/global_step_{step}_training_input.pkl"
    fs, _ = common.filesystem_for(url)
    with fs.open(url, "rb") as handle:
        batch = common.load_training_input_pickle(handle)

    keys = {
        name: common.resolve_key(batch, **spec)
        for name, spec in {
            "sequences": dict(must_contain=("sequence",)),
            "attention_mask": dict(must_contain=("attention", "mask")),
            "response_mask": dict(must_contain=("response", "mask"), exclude=("loss",)),
            "loss_mask": dict(must_contain=("loss", "mask")),
        }.items()
    }
    missing = [name for name in ("sequences", "attention_mask", "response_mask", "loss_mask") if keys.get(name) is None]
    if missing:
        raise ValueError(
            f"step {step}: could not resolve required tensors {missing}; "
            f"tensor keys={sorted(k for k in batch if batch[k] is not None)}; "
            f"metadata keys={sorted((batch.metadata or {}).keys())}"
        )
    metadata = batch.metadata or {}
    window_width = int(metadata["response_length"])
    pad_size = int(metadata.get("pad_size") or 0)
    exposure_keys = _optional_none(metadata.get("prompt_exposure_keys")) or []

    n = batch.batch_size
    keep = n - pad_size
    rows = []
    lengths = []
    for index in range(keep):
        seq = batch[keys["sequences"]][index].tolist()
        response_mask_row = batch[keys["response_mask"]][index].tolist()
        loss_row = batch[keys["loss_mask"]][index].tolist()
        window_start = len(seq) - window_width
        response_positions = [j for j, value in enumerate(response_mask_row) if value]
        ids = [seq[window_start + j] for j in response_positions]
        loss_values = [loss_row[j] for j in response_positions]
        loss_tokens = sum(1 for value in loss_values if value)
        lengths.append(len(ids))
        exposure = exposure_keys[index] if index < len(exposure_keys) else None
        family = static_family(ids, None)  # frozen parity: mask = 1 (eval-style)
        family_real_mask = static_family(ids, loss_values)
        rows.append(
            {
                "step": step,
                "source": str(exposure[0]) if isinstance(exposure, (list, tuple)) and exposure else "",
                "loss_tokens": loss_tokens,
                "len": len(ids),
                "family": family,
                "family_real_mask": family_real_mask,
            }
        )
    census = {
        "step": step,
        "rows": len(lengths),
        "pad_rows": pad_size,
        "mean_len": float(np.mean(lengths)) if lengths else 0.0,
        "p95_len": float(np.percentile(lengths, 95)) if lengths else 0.0,
    }
    return census, rows


def process_pkl_safe(args):
    """Collect step failures so one anomalous step does not discard the pool's work."""
    try:
        census, rows = process_pkl(args)
        return census, rows, None
    except Exception as error:
        step = args[1]
        return {"step": step}, [], f"step {step}: {type(error).__name__}: {error}"


def training_side(arm_key: str) -> dict:
    """Frozen static family over ALL retained rows at the compare horizon.

    Rewards are not persisted in the training input, so rows are not outcome-gated
    here; fully-masked rows are reported separately and the trainer's own telemetry
    carries the outcome-gated view.
    """
    arm = runs_cfg.ARMS[arm_key]
    steps = arm["compare_pkl_steps"]
    tasks_args = [(arm["train_pkl_prefix"], step) for step in steps]
    with mp.get_context("spawn").Pool(processes=8) as pool:
        outputs = pool.map(process_pkl_safe, tasks_args)
    errors = [error for _, _, error in outputs if error]
    if errors:
        raise ValueError(f"{len(errors)}/{len(steps)} training-input steps failed to parse; first: {errors[0]}")
    censuses = [out[0] for out in outputs]
    rows = [row for out in outputs for row in out[1]]

    fired_mask1 = sum(1 for row in rows if family_union(row["family"]))
    fired_real = sum(1 for row in rows if family_union(row["family_real_mask"]))
    fully_masked = sum(1 for row in rows if row["loss_tokens"] == 0)
    trainable = len(rows) - fully_masked
    fired_mask1_trainable = sum(1 for row in rows if row["loss_tokens"] > 0 and family_union(row["family"]))
    fired_real_trainable = sum(1 for row in rows if row["loss_tokens"] > 0 and family_union(row["family_real_mask"]))
    lengths = [row["len"] for row in rows]
    result = {
        "steps": [census["step"] for census in censuses],
        "n_steps": len(censuses),
        "rows": len(rows),
        "fully_masked_rows": fully_masked,
        "outcome_gating": "not possible from the training input (no rewards persisted); "
        "trainer telemetry provides loop_incidence_correct and *_pass_fp",
        "static_family_union": {
            "all_rows": {"mask1": rate_block(fired_mask1, len(rows)), "real_mask": rate_block(fired_real, len(rows))},
            "trainable_rows": {
                "mask1": rate_block(fired_mask1_trainable, trainable),
                "real_mask": rate_block(fired_real_trainable, trainable),
            },
        },
        "response_tokens": {
            "mean": float(np.mean(lengths)) if lengths else 0.0,
            "p95": float(np.percentile(lengths, 95)) if lengths else 0.0,
            "max": int(max(lengths)) if lengths else 0,
        },
        "per_step_loop_family_mask1": [{"step": step, "rate": round(rate, 6)} for step, rate in per_step_rates(rows)],
        "censuses": censuses,
    }
    return result


def per_step_rates(rows: list[dict]) -> list[tuple[int, float]]:
    by_step: dict[int, tuple[int, int]] = {}
    for row in rows:
        total, fired = by_step.get(row["step"], (0, 0))
        fired += family_union(row["family"])
        by_step[row["step"]] = (total + 1, fired)
    return [(step, fired / total) for step, (total, fired) in sorted(by_step.items())]


# ---------------------------------------------------------------- micro210 side


def micro210_side(arm_key: str) -> dict:
    arm = runs_cfg.ARMS[arm_key]
    fs, _ = common.filesystem_for(arm["micro210_finestore"])
    records, n_parts = load_micro210_records(fs, arm["micro210_finestore"])

    by_family: dict[str, dict[str, list]] = defaultdict(lambda: {"pass": [], "fail": [], "infra": []})
    scores = []
    for record in records:
        verification = record.get("verification") or {}
        score = record.get("score")
        score_scalar = float(verification.get("score") or 0.0) if isinstance(score, list) else float(score or 0.0)
        exception = record.get("exception_type")
        treatment = record.get("error_treatment")
        if treatment == "mask" or (exception or "") in {"TaskMachineError", "VerifierRuntimeError"}:
            cls = "infra"
        elif score_scalar > 0:
            cls = "pass"
        else:
            cls = "fail"
        if record.get("identity_disposition") != "task_spec":
            cls = "non_spec"
        if cls in ("pass", "fail"):
            scores.append(score_scalar)
        ids = [int(v) for v in (record.get("response_token_ids") or [])]
        stop = str(record.get("stop_reason") or "")
        messages = record.get("messages") or []
        pairs = episode_pairs(messages) if messages else []
        family = static_family(ids, None)
        entry = {
            "family_union": family_union(family),
            "e1_chain": e1_near_duplicate(pairs, E1_THETA),
            "timeout": stop == TIMEOUT_STOP,
            "length_stop": stop == LENGTH_STOP,
            "s1": stop == S1_STOP,
            "over_cap": len(ids) >= PER_TURN_CAP,
            "turns": sum(1 for message in messages if message.get("role") == "assistant"),
            "turn_cap": sum(1 for message in messages if message.get("role") == "assistant") >= MAX_TURNS,
            "uid": str(record.get("uid")),
        }
        benchmark = str(record.get("benchmark_file") or record.get("data_source") or "unknown")
        by_family[benchmark][cls].append(entry)

    result = {
        "finestore_parts": n_parts,
        "records": len(records),
        "raw_trace_score_mean": float(np.mean(scores)) if scores else None,
        "n_scored_records": len(scores),
        "sealed_canonical_score": arm["micro210_score"],
        "sealed_scored_attempts": arm["micro210_scored"],
        "families": {},
    }
    for benchmark, classes in sorted(by_family.items()):
        result["families"][benchmark] = {
            cls: {
                "n": len(entries),
                "static_family_union": rate_block(sum(1 for e in entries if e["family_union"]), len(entries)),
                "near_dup_chain_e1": rate_block(sum(1 for e in entries if e["e1_chain"]), len(entries)),
                "timeout_stop": rate_block(sum(1 for e in entries if e["timeout"]), len(entries)),
                "length_stop": rate_block(sum(1 for e in entries if e["length_stop"]), len(entries)),
                "s1_repeat_stall": rate_block(sum(1 for e in entries if e["s1"]), len(entries)),
                "over_token_cap": rate_block(sum(1 for e in entries if e["over_cap"]), len(entries)),
                "at_turn_cap": rate_block(sum(1 for e in entries if e["turn_cap"]), len(entries)),
            }
            for cls, entries in sorted(classes.items())
            if entries
        }
    return result


def md_table(results: dict) -> str:
    lines = ["# .744 shaped vs .735 unshaped — loop-incidence comparison", ""]

    lines += ["## Micro210 side (frozen detectors, per benchmark family)", ""]
    for arm_key in results["micro210"]:
        arm = runs_cfg.ARMS[arm_key]
        micro = results["micro210"][arm_key]
        lines += [
            f"### {arm['label']} — sealed canonical Micro210 {arm['micro210_score']} ({arm['micro210_scored']}); "
            f"trace records analyzed: {micro['records']}",
            "",
        ]
        lines += [
            "| benchmark family | outcome | n | static family union | E1 near-dup chain | timeout | length |"
            " S1 repeat_stall | >=24,576 tok | >=128 turns |",
            "|---|---|---:|---|---|---|---|---|---|---|",
        ]
        for benchmark, classes in micro["families"].items():
            for cls, stats in classes.items():

                def cell(block):
                    return f"{block['hits']}/{block['n']} ({block['rate']:.1%})"

                cells = [
                    benchmark,
                    cls,
                    str(stats["n"]),
                    cell(stats["static_family_union"]),
                    cell(stats["near_dup_chain_e1"]),
                    cell(stats["timeout_stop"]),
                    cell(stats["length_stop"]),
                    cell(stats["s1_repeat_stall"]),
                    cell(stats["over_token_cap"]),
                    cell(stats["at_turn_cap"]),
                ]
                lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## Training side (retained rollouts, full rows, compare horizon)", ""]
    lines += [
        "| arm | steps | rows | fully masked | static family (all rows) | static family (trainable rows) |"
        " mean len | p95 len |",
        "|---|---|---:|---:|---|---|---:|---:|",
    ]
    for arm_key, train in results["train"].items():
        arm = runs_cfg.ARMS[arm_key]

        def ci(block):
            rate = f"{block['hits']}/{block['n']} ({block['rate']:.2%})"
            bounds = f"[{block['wilson95_low']:.2%}, {block['wilson95_high']:.2%}]"
            return f"{rate} {bounds}"

        all_rows = train["static_family_union"]["all_rows"]["mask1"]
        trainable = train["static_family_union"]["trainable_rows"]["mask1"]
        cells = [
            arm["label"],
            f"{train['steps'][0]}-{train['steps'][-1]}",
            str(train["rows"]),
            str(train["fully_masked_rows"]),
            ci(all_rows),
            ci(trainable),
            f"{train['response_tokens']['mean']:.0f}",
            f"{train['response_tokens']['p95']:.0f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines += [
        "Training rows persist no rewards, so this table is not outcome-gated; the trainer telemetry below",
        "provides the outcome-gated view (loop_incidence_correct = static loop incidence on outcome>0 trajectories).",
        "",
    ]

    if "telemetry" in results:
        lines += ["## Trainer telemetry (per-step fire rates and stops, full population)", ""]
        lines += ["| metric | .744 (6-50) | .735 (1-50) | .735 (1-150) |", "|---|---|---|---|"]
        for metric, values in results["telemetry"].items():
            dash = "-"
            cells = [metric, values.get("744_cmp", dash), values.get("735_cmp", dash), values.get("735_full", dash)]
            lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
        lines.append("")

    lines += [
        "## Caveats",
        "",
        "- Single run per arm; no seed replication.",
        "- .744 is a full-state resume of .741 from native step 5 (its first own step is 6).",
        "- .735 comparison restricted to steps 1-50 to match .744's horizon; .735's full run continued to 150.",
        "- Training rows persist no rewards, so the training-side static family is not outcome-gated;"
        " outcome-gated views come from trainer telemetry (loop_incidence_correct, *_pass_fp).",
        "- Static family = frozen final_tables composition (tail-loop widened anchored + non-anchored periodic"
        " + 8-gram<0.5 union); near-duplicate chain = extensions E1 at theta 0.8. Detector code is byte-identical"
        " to the frozen replay (SHA256SUMS in the job bundle).",
        "",
    ]
    return "\n".join(lines)


def telemetry_from_json(path: str) -> dict:
    """Merge the bundled finelog per-step aggregates (bounded SQL, metadata only)."""
    rows_by_arm: dict[str, dict[int, dict[str, float]]] = {"744": defaultdict(dict), "735": defaultdict(dict)}
    with open(path) as handle:
        for row in json.load(handle):
            arm = "744" if "shape1" in row["run_id"] else "735"
            rows_by_arm[arm][int(row["step"])][row["metric"].split("/")[-1]] = float(row["value"])

    def aggregate(arm: str, steps: range) -> dict:
        data = {step: metrics for step, metrics in rows_by_arm[arm].items() if step in steps}
        out = {}
        total = 512 * len(data)
        for name in (
            "loop_penalty_incidence",
            "non_termination_incidence",
            "loop_incidence",
            "loop_incidence_correct",
            "loop_penalty_pass_fp",
            "non_termination_pass_fp",
            "repeat_stall",
            "total_turn_timeout",
            "length",
            "stop",
            "error",
            "max_turns",
        ):
            values = [metrics[name] for metrics in data.values() if name in metrics]
            if not values:
                continue
            if name in ("repeat_stall", "total_turn_timeout", "length", "stop", "error", "max_turns"):
                out[name] = round(sum(values) / total, 6)  # share of all rows
            else:
                out[name] = round(sum(values) / len(values), 6)  # mean per-step rate
        means = [metrics["response_tokens_mean"] for metrics in data.values() if "response_tokens_mean" in metrics]
        if means:
            out["response_tokens_mean_of_means"] = round(sum(means) / len(means), 1)
        return out

    return {
        "744_cmp": aggregate("744", range(6, 51)),
        "735_cmp": aggregate("735", range(1, 51)),
        "735_full": aggregate("735", range(1, 151)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", default="744,735")
    parser.add_argument(
        "--telemetry-json",
        default=str(Path(__file__).resolve().parent / "train-telemetry-perstep.json"),
        help="per-step finelog aggregate rows (bundled copy of the hub query)",
    )
    parser.add_argument("--skip-training", action="store_true")
    args = parser.parse_args()

    out_fs, _ = common.filesystem_for(runs_cfg.OUT_ROOT)
    report_url = f"{runs_cfg.OUT_ROOT}/compare/{STAMP}"
    arms = args.arms.split(",")

    results: dict = {"frozen_files": frozen_file_hashes()}
    results["micro210"] = {arm: micro210_side(arm) for arm in arms}
    if not args.skip_training:
        results["train"] = {arm: training_side(arm) for arm in arms}
    if args.telemetry_json:
        results["telemetry"] = telemetry_from_json(args.telemetry_json)

    out_fs.makedirs(f"{report_url}", exist_ok=True)
    common.write_json_report(out_fs, f"{report_url}/loop-compare-results.json", results)
    with out_fs.open(f"{report_url}/loop-compare.md", "wb") as handle:
        handle.write(md_table(results).encode())

    print(md_table(results))
    logger.info("results written to %s", report_url)


if __name__ == "__main__":
    sys.exit(main())
