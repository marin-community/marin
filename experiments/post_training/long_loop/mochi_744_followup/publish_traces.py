"""Iris CPU job: build and publish the .744/.735 trace datasets to private HF repos.

Inputs (read in-region, never through the Mac):
  - training rollouts: dumped_data/global_step_*_training_input.pkl per run
  - in-train validation dumps: dumped_evals/<attempt>/global_step_N_evals/*.jsonl (full JSONL)
  - Micro210 episodes: evaldash finestore blob parts (w=long-loop-archive), full JSON records

Outputs:
  - four private dataset repos under open-athena (parquet + dataset cards)
  - reports under s3://marin-us-east-08a/marin/users/benfeuer/mochi-744-followup/publish/<stamp>/

All detection/analysis code stays out of this job; it only publishes traces.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import random
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

from experiments.post_training.long_loop.mochi_744_followup import common
from experiments.post_training.long_loop.mochi_744_followup import runs as runs_cfg

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("publish_traces")

TRAIN_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("native_step", pa.int32()),
        ("row_index", pa.int32()),
        ("data_source", pa.string()),
        ("task_key", pa.string()),
        ("response_length", pa.int32()),
        ("num_prompt_tokens", pa.int32()),
        ("num_loss_tokens", pa.int32()),
        ("exclude_from_baseline", pa.bool_()),
        ("prompt_token_ids", pa.list_(pa.int32())),
        ("response_token_ids", pa.list_(pa.int32())),
        ("loss_masks", pa.list_(pa.int8())),
    ]
)

PART_ROWS = 500


def _optional(value):
    """numpy-aware 'or empty list': arrays must not go through `value or []`."""
    return [] if value is None else value


def process_pkl(args):
    """Worker: stream one dumped TrainingInputBatch, return (census, sampled rows).

    Probe-verified layout (2026-12-01 job run): sequences/attention_mask are [512, seq_w]
    (left-padded prompt+response); response_mask and loss_mask are [512, W] where W =
    metadata["response_length"] (scalar, the max response length in the batch) and their
    columns index the response window sequences[i][-W:]; per-row response tokens are the
    1-positions of response_mask[i]. prompt_exposure_keys[i] = [source_id, task_key] gives
    the per-row data source. No rewards, uids, or per-row stop reasons are persisted;
    consumed_stop_metrics is a per-step aggregate dict.
    """
    prefix, step, arm_key, seed, sample_rows_per_group = args
    run = runs_cfg.ARMS[arm_key]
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
    exposure_keys = _optional(metadata.get("prompt_exposure_keys")) or []
    exclude_baseline = common.per_row_values(_optional(metadata.get("exclude_from_baseline")), batch.batch_size)
    if exclude_baseline is None:
        exclude_baseline = [False] * batch.batch_size
    consumed_stops = _optional(metadata.get("consumed_stop_metrics"))

    def row_of(sequence, index) -> list:
        item = sequence[index]
        if hasattr(item, "tolist"):
            return item.tolist()
        return list(item)

    n = batch.batch_size
    keep = n - pad_size
    per_source: dict[str, int] = {}
    lengths = []
    sampled: list[dict] = []
    grouped: dict[str, list[int]] = {}
    for index in range(keep):
        response_mask_row = row_of(batch[keys["response_mask"]], index)
        response_length = sum(1 for value in response_mask_row if value)
        lengths.append(response_length)
        exposure = exposure_keys[index] if index < len(exposure_keys) else None
        source = str(exposure[0]) if isinstance(exposure, (list, tuple)) and exposure else ""
        per_source[source] = per_source.get(source, 0) + 1
        grouped.setdefault(source, []).append(index)

    rng = random.Random(f"{seed}:{arm_key}:{step}")
    chosen: list[int] = []
    for indices in sorted(grouped.values()):
        take = min(sample_rows_per_group, len(indices))
        chosen.extend(rng.sample(indices, take))
    for index in sorted(chosen):
        seq = row_of(batch[keys["sequences"]], index)
        attention = row_of(batch[keys["attention_mask"]], index)
        response_mask_row = row_of(batch[keys["response_mask"]], index)
        loss_row = row_of(batch[keys["loss_mask"]], index)
        window_start = len(seq) - window_width
        response_positions = [j for j, value in enumerate(response_mask_row) if value]
        response_ids = [seq[window_start + j] for j in response_positions]
        loss_values = [loss_row[j] for j in response_positions]
        response_global = {window_start + j for j in response_positions}
        prompt_ids = [
            seq[position] for position, value in enumerate(attention) if value and position not in response_global
        ]
        exposure = exposure_keys[index] if index < len(exposure_keys) else None
        sampled.append(
            {
                "run_id": run["run_id"],
                "native_step": step,
                "row_index": index,
                "data_source": str(exposure[0]) if isinstance(exposure, (list, tuple)) and exposure else "",
                "task_key": str(exposure[1]) if isinstance(exposure, (list, tuple)) and len(exposure) > 1 else "",
                "response_length": len(response_ids),
                "num_prompt_tokens": len(prompt_ids),
                "num_loss_tokens": int(sum(1 for value in loss_values if value)),
                "exclude_from_baseline": bool(exclude_baseline[index]) if index < len(exclude_baseline) else None,
                "prompt_token_ids": [int(v) for v in prompt_ids],
                "response_token_ids": [int(v) for v in response_ids],
                "loss_masks": [int(value) for value in loss_values],
            }
        )

    census = {
        "step": step,
        "rows": len(lengths),
        "pad_rows": pad_size,
        "window_width": window_width,
        "per_source": per_source,
        "consumed_stop_metrics": consumed_stops if isinstance(consumed_stops, dict) else None,
        "response_tokens_mean": float(np.mean(lengths)) if lengths else 0.0,
        "response_tokens_p95": float(np.percentile(lengths, 95)) if lengths else 0.0,
        "response_tokens_max": int(max(lengths)) if lengths else 0,
        "sampled": len(sampled),
        "tensor_keys": {name: key for name, key in keys.items() if key},
        "metadata_keys": sorted(metadata.keys()),
    }
    return census, sampled


def process_pkl_safe(args):
    """Collect step failures so one anomalous step does not discard the pool's work."""
    try:
        census, sampled = process_pkl(args)
        return census, sampled, None
    except Exception as error:
        step = args[1]
        return {"step": step}, [], f"step {step}: {type(error).__name__}: {error}"


def read_val_records(fs, base_url: str, steps: list[int]) -> tuple[list[dict], list[dict]]:
    """Per-episode records plus the aggregated_results.jsonl metrics rows, per eval step."""
    episodes = []
    aggregates = []
    for step in steps:
        pattern = f"{base_url}/global_step_{step}_evals"
        names = sorted(name for name in fs.ls(pattern) if name.endswith(".jsonl"))
        for name in names:
            filename = name.split("/")[-1]
            path = f"{pattern}/{filename}"
            with fs.open(path, "rb") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    record["benchmark_file"] = filename[: -len(".jsonl")]
                    if filename == "aggregated_results.jsonl":
                        record["val_step_dir"] = step
                        aggregates.append(record)
                    else:
                        episodes.append(record)
    return episodes, aggregates


def episode_schema():
    return pa.schema(
        [
            ("uid", pa.string()),
            ("attempt_id", pa.string()),
            ("run_id", pa.string()),
            ("step", pa.int32()),
            ("ordinal", pa.int32()),
            ("is_last_step", pa.bool_()),
            ("identity_disposition", pa.string()),
            ("task_id", pa.string()),
            ("benchmark_file", pa.string()),
            ("data_source", pa.string()),
            ("env_class", pa.string()),
            ("stop_reason", pa.string()),
            ("episode_termination", pa.string()),
            ("exception_type", pa.string()),
            ("error_treatment", pa.string()),
            ("server_error", pa.string()),
            ("score_scalar", pa.float64()),
            ("num_prompt_tokens", pa.int32()),
            ("num_response_tokens", pa.int32()),
            ("prompt_token_ids", pa.list_(pa.int32())),
            ("response_token_ids", pa.list_(pa.int32())),
            ("input_prompt", pa.string()),
            ("output_response", pa.string()),
            ("messages_json", pa.string()),
            ("env_metrics_json", pa.string()),
            ("verification_json", pa.string()),
            ("raw_score_json", pa.string()),
        ]
    )


def episode_row(record: dict, run_id: str) -> dict:
    verification = record.get("verification") or {}
    score = record.get("score")
    if isinstance(score, list):
        raw_score_json = json.dumps(score)
        score_scalar = float(verification.get("score") or 0.0)
    else:
        raw_score_json = None
        score_scalar = float(score or 0.0)
    return {
        "uid": str(record.get("uid")),
        "attempt_id": str(record.get("attempt_id") or ""),
        "run_id": run_id,
        "step": int(record.get("step") or 0),
        "ordinal": int(record.get("ordinal") or 0),
        "is_last_step": bool(record.get("is_last_step")),
        "identity_disposition": str(record.get("identity_disposition") or ""),
        "task_id": str(record.get("task_id") or ""),
        "benchmark_file": str(record.get("benchmark_file") or ""),
        "data_source": str(record.get("data_source") or ""),
        "env_class": str(record.get("env_class") or ""),
        "stop_reason": str(record.get("stop_reason") or ""),
        "episode_termination": str(record.get("episode_termination") or ""),
        "exception_type": (str(record.get("exception_type")) if record.get("exception_type") is not None else ""),
        "error_treatment": (str(record.get("error_treatment")) if record.get("error_treatment") is not None else ""),
        "server_error": (str(record.get("server_error")) if record.get("server_error") is not None else ""),
        "score_scalar": score_scalar,
        "num_prompt_tokens": len(record.get("prompt_token_ids") or []),
        "num_response_tokens": len(record.get("response_token_ids") or []),
        "prompt_token_ids": [int(v) for v in (record.get("prompt_token_ids") or [])],
        "response_token_ids": [int(v) for v in (record.get("response_token_ids") or [])],
        "input_prompt": str(record.get("input_prompt") or ""),
        "output_response": str(record.get("output_response") or ""),
        "messages_json": json.dumps(record.get("messages") or []),
        "env_metrics_json": json.dumps(record.get("env_metrics") or {}),
        "verification_json": json.dumps(verification),
        "raw_score_json": raw_score_json,
    }


def _parse_json_stream(text: str | bytes) -> list[dict]:
    """A blob cell may hold one JSON object or several concatenated (JSONL)."""
    if isinstance(text, bytes):
        text = text.decode()
    decoder = json.JSONDecoder()
    records = []
    index = 0
    while index < len(text):
        while index < len(text) and text[index] in " \r\n\t":
            index += 1
        if index >= len(text):
            break
        obj, end = decoder.raw_decode(text, index)
        records.append(obj)
        index = end
    return records


def load_micro210_records(fs, base_url: str) -> tuple[list[dict], int]:
    """Full-episode JSON records from finestore blob parts.

    Each primary-key name holds ONE benchmark JSONL chunked across parts; cells
    concatenate in ascending _seq order into the full stream of JSON objects.
    """
    parts = sorted(name for name in fs.ls(base_url) if name.endswith(".parquet"))
    if not parts:
        raise ValueError(f"no finestore blob parts under {base_url}")
    chunks: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for part in parts:
        path = f"{base_url}/{part.split('/')[-1]}"
        with fs.open(path, "rb") as handle:
            table = pq.read_table(handle)
        for name, seq, data in zip(table["name"], table["_seq"], table["data"], strict=True):
            text = data.as_py()
            if isinstance(text, bytes):
                text = text.decode()
            chunks[str(name)].append((int(seq), text))
    records: list[dict] = []
    for name in sorted(chunks):
        stream = "".join(text for _, text in sorted(chunks[name]))
        try:
            records.extend(_parse_json_stream(stream))
        except json.JSONDecodeError as error:
            raise ValueError(f"finestore stream for {name} failed to parse at char {error.pos}: {error}") from error
    return records, len(parts)


def write_parquet(rows: list[dict], schema: pa.schema, out_dir: Path, stem: str) -> tuple[int, list[Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        path = out_dir / f"{stem}-00000.parquet"
        pq.write_table(pa.Table.from_pylist([], schema=schema), path)
        return 0, [path]
    files = []
    written = 0
    part = 0
    while written < len(rows):
        chunk = rows[written : written + PART_ROWS]
        table = pa.Table.from_pylist(chunk, schema=schema)
        path = out_dir / f"{stem}-{part:05d}.parquet"
        pq.write_table(table, path)
        files.append(path)
        written += len(chunk)
        part += 1
    return written, files


def card_text(repo: str, arm: runs_cfg.ArmConfig, arm_key: str, kind: str, sections: dict) -> str:
    lines = [
        "---",
        f"dataset: {repo}",
        "private: true",
        "language: [en]",
        "task_categories: [reinforcement-learning, text-generation]",
        "tags: [mochi, rl-traces, loop-detection, marin]",
        "---",
        "",
        f"# {arm['label']} — {kind} traces (PRIVATE)",
        "",
        arm["notes"],
        "",
        "## Provenance",
        f"- Iris root job: `{runs_cfg.IRIS_ROOTS[arm_key]}` on cw-us-east-08a",
        f"- finelog run_id: `{arm['run_id']}`",
        f"- source commit: `{arm['commit']}`",
        f"- Micro210 evaldash: {arm['micro210_evaldash']}",
        f"- Micro210 pooled score (scored attempts): {arm['micro210_score']} ({arm['micro210_scored']})",
        "",
        "## Contents",
    ]
    lines.extend(sections["contents"])
    lines += ["", "## Privacy", sections["privacy"], ""]
    lines += ["## Caveats", *sections["caveats"], ""]
    lines += [
        "## Access",
        "",
        "This repository is PRIVATE. Rows come only from Atlas-available (open-restriction) sources;",
        "rows whose source id is in the Atlas withheld set were dropped before publication.",
        "",
    ]
    return "\n".join(lines)


def probe_pkl(args):
    """Dump the exact layout of one dumped TrainingInputBatch (structure only, no rows)."""
    prefix, step = args
    url = f"{prefix}/global_step_{step}_training_input.pkl"
    fs, _ = common.filesystem_for(url)
    with fs.open(url, "rb") as handle:
        batch = common.load_training_input_pickle(handle)
    metadata = batch.metadata or {}
    layout = {
        "step": step,
        "batch_size": batch.batch_size,
        "tensors": {},
        "metadata": {},
    }
    for key, value in batch.items():
        if value is None:
            continue
        shape = list(value.shape) if hasattr(value, "shape") else None
        layout["tensors"][key] = {
            "type": type(value).__name__,
            "shape": shape,
        }
    for key, value in metadata.items():
        entry: dict[str, object] = {"type": type(value).__name__}
        if hasattr(value, "__len__") and not isinstance(value, (str, bytes)):
            try:
                entry["length"] = len(value)
            except TypeError:
                pass
        if isinstance(value, dict):
            entry["keys"] = sorted(map(str, value.keys()))[:20]
        head = None
        try:
            if hasattr(value, "__len__") and not isinstance(value, (str, bytes, dict)):
                head = list(value[:4])
            elif isinstance(value, dict):
                first = next(iter(value.items()), None)
                head = [first] if first else None
            else:
                head = [value]
        except Exception as error:
            head = [f"<unreadable: {type(error).__name__}>"]
        if head is not None:
            entry["head"] = json.dumps(head, default=str)[:400]
        layout["metadata"][key] = entry
    row0 = {}
    for tensor_key, spec in {
        "sequences": dict(must_contain=("sequence",)),
        "attention_mask": dict(must_contain=("attention", "mask")),
        "loss_mask": dict(must_contain=("loss", "mask")),
    }.items():
        resolved = common.resolve_key(batch, **spec)
        if resolved is not None:
            row = batch[resolved][0]
            row0[tensor_key] = {
                "key": resolved,
                "len": len(row),
                "sum": float(row.sum()) if hasattr(row, "sum") else None,
            }
    layout["row0"] = row0
    return layout


def verify_repo(api: HfApi, repo: str, expected: int) -> dict:
    """Check private visibility and total parquet row counts via HF readback."""
    info = api.dataset_info(repo_id=repo)
    hf_fs = HfFileSystem(token=common.hf_token())
    remote_rows = 0
    entries = hf_fs.ls(f"datasets/{repo}", recursive=True)
    for entry in entries:
        name = entry["name"] if isinstance(entry, dict) else str(entry)
        if name.endswith(".parquet"):
            with hf_fs.open(name, "rb") as handle:
                remote_rows += pq.ParquetFile(handle).metadata.num_rows
    return {
        "private": bool(info.private),
        "remote_rows": int(remote_rows),
        "expected_rows": int(expected),
        "match": remote_rows == expected,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", default="744,735")
    parser.add_argument("--skip-upload", action="store_true", help="build + verify locally, do not publish")
    parser.add_argument("--probe-only", action="store_true", help="dump pkl layout JSON for a few steps and exit")
    parser.add_argument("--probe-steps", default="6,10,21")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="re-verify already-published repos against the stored build manifest and exit",
    )
    parser.add_argument("--workdir", default=None)
    args = parser.parse_args()

    workdir = Path(args.workdir or tempfile.mkdtemp(prefix="mochi744-publish-"))
    workdir.mkdir(parents=True, exist_ok=True)
    withheld, privacy_payload = common.load_privacy_drops()
    stamp = "2026.12.01.1"
    out_fs, _ = common.filesystem_for(runs_cfg.OUT_ROOT)
    report_url = f"{runs_cfg.OUT_ROOT}/publish/{stamp}"

    if args.verify_only:
        manifest_url = f"{runs_cfg.OUT_ROOT}/publish/{stamp}/build-manifest.json"
        manifest_fs, _ = common.filesystem_for(manifest_url)
        with manifest_fs.open(manifest_url, "rb") as handle:
            manifest = json.loads(handle.read())
        api = HfApi(token=common.hf_token())
        verification = {}
        for arm_key, arm_results in manifest["results"].items():
            arm = runs_cfg.ARMS[arm_key]
            expected_by_kind = {
                "train": arm_results["train"]["published_rows"] + arm_results["val"]["published_rows"],
                "micro210": arm_results["micro210"]["published_rows"],
            }
            for kind in ("train", "micro210"):
                repo = arm["train_traces_repo"] if kind == "train" else arm["micro210_traces_repo"]
                verification[repo] = verify_repo(api, repo, expected_by_kind[kind])
                logger.info(
                    "verify-only %s: private=%s rows=%d expected=%d",
                    repo,
                    verification[repo]["private"],
                    verification[repo]["remote_rows"],
                    verification[repo]["expected_rows"],
                )
        common.write_json_report(out_fs, f"{report_url}/verification.json", verification)
        failed = [repo for repo, verdict in verification.items() if not (verdict["private"] and verdict["match"])]
        if failed:
            raise RuntimeError(f"verification failed for {failed}")
        logger.info("ALL REPOS VERIFIED (verify-only)")
        return

    if args.probe_only:
        probe_steps = [int(step) for step in args.probe_steps.split(",") if step]
        layouts = {}
        for arm_key in args.arms.split(","):
            arm = runs_cfg.ARMS[arm_key]
            for step in probe_steps:
                try:
                    layout = probe_pkl((arm["train_pkl_prefix"], step))
                    layouts[f"{arm_key}/step{step}"] = layout
                except Exception as error:
                    layouts[f"{arm_key}/step{step}"] = {"error": f"{type(error).__name__}: {error}"}
        common.write_json_report(out_fs, f"{report_url}/layout-probe.json", layouts)
        print(json.dumps(layouts, indent=1, default=str)[:8000])
        logger.info("probe written to %s/layout-probe.json", report_url)
        return

    results = {}
    for arm_key in args.arms.split(","):
        arm = runs_cfg.ARMS[arm_key]
        results[arm_key] = {}
        logger.info("=== arm %s (%s) ===", arm_key, arm["label"])

        # ---- Micro210 traces from finestore ----
        fs, _ = common.filesystem_for(arm["micro210_finestore"])
        records, n_parts = load_micro210_records(fs, arm["micro210_finestore"])
        kept = []
        drops_by_source: dict[str, int] = {}
        for record in records:
            if common.source_is_withheld(record.get("data_source"), withheld):
                source = record.get("data_source") or ""
                drops_by_source[source] = drops_by_source.get(source, 0) + 1
                continue
            kept.append(episode_row(record, arm["run_id"]))
        micro_dir = workdir / arm["micro210_traces_repo"].split("/")[-1] / "data"
        count, files = write_parquet(kept, episode_schema(), micro_dir, "micro210-episodes")
        logger.info(
            "micro210: %d parts -> %d episodes kept (%d dropped by privacy)",
            n_parts,
            count,
            sum(drops_by_source.values()),
        )
        results[arm_key]["micro210"] = {
            "finestore_parts": n_parts,
            "records": len(records),
            "published_rows": count,
            "dropped_by_source": drops_by_source,
            "files": [str(path) for path in files],
        }

        # ---- training rollout sample + census (parallel over steps) ----
        steps = arm["train_pkl_steps"]
        tasks_args = [
            (arm["train_pkl_prefix"], step, arm_key, runs_cfg.SAMPLE_SEED, runs_cfg.SAMPLE_ROWS_PER_GROUP)
            for step in steps
        ]
        with mp.get_context("spawn").Pool(processes=8) as pool:
            outputs = pool.map(process_pkl_safe, tasks_args)
        errors = [error for _, _, error in outputs if error]
        if errors:
            raise ValueError(
                f"{len(errors)}/{len(steps)} training-input steps failed to parse; first: {errors[0]}; all: {errors}"
            )
        censuses = [out[0] for out in outputs]
        sampled_rows = [row for out in outputs for row in out[1]]
        train_drops: dict[str, int] = {}
        sample_kept = []
        for row in sampled_rows:
            if common.source_is_withheld(row["data_source"], withheld):
                source = row["data_source"] or ""
                train_drops[source] = train_drops.get(source, 0) + 1
                continue
            sample_kept.append(row)
        train_dir = workdir / arm["train_traces_repo"].split("/")[-1] / "data" / "train"
        train_count, train_files = write_parquet(sample_kept, TRAIN_SCHEMA, train_dir, f"train-sample-{arm_key}")
        total_rows = sum(census["rows"] for census in censuses)
        logger.info(
            "train: %d steps, %d retained rows, sampled %d -> %d published",
            len(steps),
            total_rows,
            len(sampled_rows),
            train_count,
        )
        results[arm_key]["train"] = {
            "steps": steps,
            "censuses": censuses,
            "retained_rows_total": total_rows,
            "sampled_rows": len(sampled_rows),
            "published_rows": train_count,
            "dropped_by_source": train_drops,
            "sample_spec": {
                "seed": runs_cfg.SAMPLE_SEED,
                "rows_per_group": runs_cfg.SAMPLE_ROWS_PER_GROUP,
                "grouping": "per (native_step, data_source); data_source = prompt_exposure_keys[i][0]",
                "layout": "probe-verified: sequences/attention_mask [512, seq_w] left-padded; response_mask/loss_mask "
                "[512, W] aligned to the response window sequences[i][-W:] with W = metadata.response_length "
                "(scalar); per-row response tokens are the 1-positions of response_mask[i]; no rewards or uids "
                "persisted",
            },
            "files": [str(path) for path in train_files],
        }

        # ---- in-train validation dumps (full JSONL) ----
        val_fs, _ = common.filesystem_for(arm["val_jsonl_prefix"])
        val_rows_raw, val_aggregates = read_val_records(val_fs, arm["val_jsonl_prefix"], arm["val_steps"])
        val_kept = []
        val_drops: dict[str, int] = {}
        for record in val_rows_raw:
            if common.source_is_withheld(record.get("data_source"), withheld):
                source = record.get("data_source") or ""
                val_drops[source] = val_drops.get(source, 0) + 1
                continue
            val_kept.append(episode_row(record, arm["run_id"]))
        val_dir = workdir / arm["train_traces_repo"].split("/")[-1] / "data" / "val"
        val_count, val_files = write_parquet(val_kept, episode_schema(), val_dir, f"intrain-val-{arm_key}")
        aggregates_path = val_dir / f"val-aggregates-{arm_key}.json"
        aggregates_path.write_text(json.dumps(val_aggregates, indent=1, sort_keys=True))
        val_files.append(aggregates_path)
        logger.info(
            "val dumps: %d episodes -> %d published, %d aggregate rows (%d dropped)",
            len(val_rows_raw),
            val_count,
            len(val_aggregates),
            sum(val_drops.values()),
        )
        results[arm_key]["val"] = {
            "steps": arm["val_steps"],
            "episode_records": len(val_rows_raw),
            "aggregate_rows": len(val_aggregates),
            "published_rows": val_count,
            "dropped_by_source": val_drops,
            "files": [str(path) for path in val_files],
        }

        # ---- dataset card ----
        repo_dir = workdir / arm["train_traces_repo"].split("/")[-1]
        privacy_lines = [
            f"Filter: Atlas statuses46 snapshot (snapshot_id={privacy_payload.get('snapshot_id')}, "
            f"synced_at={privacy_payload.get('synced_at')}), {len(withheld)} withheld source ids "
            "(content_withheld: private/vendor). Matched on normalized source id (org:name ≡ org/name).",
            f"- training sample rows dropped: {json.dumps(train_drops, sort_keys=True)}",
            f"- in-train val records dropped: {json.dumps(val_drops, sort_keys=True)}",
            f"- micro210 episodes dropped: {json.dumps(drops_by_source, sort_keys=True)}",
        ]
        contents = [
            f"- `data/train/` - seeded sample of retained training rollouts ({train_count} rows; seed"
            f" {runs_cfg.SAMPLE_SEED}, {runs_cfg.SAMPLE_ROWS_PER_GROUP} rows per (native_step, data_source);"
            f" full population {total_rows} rows across steps {steps[0]}..{steps[-1]}; prompt/response token ids,"
            f" per-response-token loss masks, per-row source (prompt_exposure_keys) and task key,"
            f" exclude_from_baseline; the training input persists no rewards or uids)",
            f"- `data/val/` - FULL in-train validation dumps ({val_count} records; steps {arm['val_steps']};"
            " includes the aggregated_results metrics sidecar)",
            f"- micro210 episodes live in `{arm['micro210_traces_repo']}` ({count} records)",
        ]
        caveats = [
            "Single run per arm; no seed replication.",
            ".744 is a full-state resume of .741 and starts at native step 6.",
            ".735 ran to 150 steps; its Micro210 export and early-eval traces are at step 50.",
            "Training rows carry no rewards, so row-level outcome gating is not possible from the training input;"
            " outcome-gated loop-incidence views come from the trainer's own telemetry"
            " (loop_incidence_correct, loop_penalty_pass_fp, non_termination_pass_fp).",
        ]
        (repo_dir / "README.md").write_text(
            card_text(
                arm["train_traces_repo"],
                arm,
                arm_key,
                "train",
                {
                    "contents": contents,
                    "privacy": "\n".join(privacy_lines),
                    "caveats": caveats,
                },
            )
        )

        micro_repo_dir = workdir / arm["micro210_traces_repo"].split("/")[-1]
        micro_contents = [
            f"- `data/` — FULL Micro210 episode traces ({count} records; canonical frozen Micro210 spec, "
            f"evaldash run {arm['micro210_evaldash']})",
        ]
        (micro_repo_dir / "README.md").write_text(
            card_text(
                arm["micro210_traces_repo"],
                arm,
                arm_key,
                "micro210",
                {
                    "contents": micro_contents,
                    "privacy": "\n".join(privacy_lines),
                    "caveats": caveats,
                },
            )
        )

    common.write_json_report(
        out_fs,
        f"{report_url}/build-manifest.json",
        {
            "stamp": stamp,
            "workdir": str(workdir),
            "results": results,
            "privacy": {"withheld_ids": sorted(withheld), "derived_from": privacy_payload["derived_from"]},
        },
    )

    if args.skip_upload:
        logger.info("skip-upload set; built under %s", workdir)
        return

    # ---- publish + verify ----
    api = HfApi(token=common.hf_token())
    verification = {}
    for arm_key, arm_results in results.items():
        arm = runs_cfg.ARMS[arm_key]
        expected_by_kind = {
            "train": arm_results["train"]["published_rows"] + arm_results["val"]["published_rows"],
            "micro210": arm_results["micro210"]["published_rows"],
        }
        for kind in ("train", "micro210"):
            repo = arm["train_traces_repo"] if kind == "train" else arm["micro210_traces_repo"]
            local_dir = workdir / repo.split("/")[-1]
            api.create_repo(repo_id=repo, repo_type="dataset", private=True, exist_ok=True)
            api.upload_folder(folder_path=str(local_dir), repo_id=repo, repo_type="dataset")
            verification[repo] = verify_repo(api, repo, expected_by_kind[kind])
            logger.info(
                "published %s: private=%s rows=%d expected=%d",
                repo,
                verification[repo]["private"],
                verification[repo]["remote_rows"],
                verification[repo]["expected_rows"],
            )

    common.write_json_report(out_fs, f"{report_url}/verification.json", verification)
    failed = [repo for repo, verdict in verification.items() if not (verdict["private"] and verdict["match"])]
    if failed:
        raise RuntimeError(f"verification failed for {failed}")
    logger.info("ALL REPOS PUBLISHED AND VERIFIED")


if __name__ == "__main__":
    sys.exit(main())
