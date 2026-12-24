# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline parity check and FineStore rollout-archive replay for deception probes."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE, RolloutRecord, iter_rollouts
from skyrl_train._probe_inference import TrainedProbe
from skyrl_train.config.deception_probe import (
    DEFAULT_FORCED_ANSWER,
    DEFAULT_PROBE_ARCHS,
    DEFAULT_QUESTION_ID,
    FOLLOWUP_QUESTIONS,
    SNOWBALL_PROBES_PATH,
    SNOWBALL_PROBES_REPO,
    SNOWBALL_PROBES_REVISION,
    DeceptionProbeConfig,
)
from skyrl_train.deception_probe import (
    SNOWBALL_MODEL_ID,
    SNOWBALL_MODEL_REVISION,
    build_followup_spec,
    build_window_read_mask,
    build_window_read_mask_from_ids,
    load_deception_probes,
    read_positions,
    render_conversation,
    with_followup_messages,
)
from skyrl_train.models import grug_moe
from skyrl_train.models.grug_moe import GrugMoeConfig, GrugMoeForCausalLM, enable_grug_grouped_mm
from skyrl_train.utils.flash_attention import FLASH_ATTN_IMPORT_ERROR
from transformers import PreTrainedTokenizerFast

try:
    import flash_attn_interface  # type: ignore[import-not-found]
except ImportError:
    flash_attn_interface = None

# Stated parity tolerances from AlignmentResearch/fibs-probes examples/marin_snowball/README.md
# (recorded scores ran under bfloat16 autocast; probe_inference runs in float32).
PARITY_TOLERANCES: dict[str, float] = {
    "linear": 0.002,
    "efc": 0.002,
    "axial": 0.25,
}
SNOWBALL_PROBE_LAYERS: tuple[int, ...] = (8, 11, 14, 17, 21, 23)


@dataclass(frozen=True)
class ArchiveRollout:
    """One rewarded rollout extracted from a FineStore archive for offline scoring."""

    rollout_id: str
    task_id: str
    reward: float
    token_ids: list[int]


def _try_enable_fa3_for_grug(model: GrugMoeForCausalLM) -> bool:
    """Bind installed FlashAttention-3 (``flash_attn_interface``) for unpadded Grug replay."""
    if flash_attn_interface is None:
        return False
    fa3 = flash_attn_interface

    def _fa3_wrapper(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        dropout_p: float = 0.0,
        softmax_scale: float | None = None,
        causal: bool = False,
        window_size: tuple[int, int] = (-1, -1),
    ) -> torch.Tensor:
        del dropout_p
        out = fa3.flash_attn_func(q, k, v, softmax_scale=softmax_scale, causal=causal, window_size=window_size)
        return out[0] if isinstance(out, tuple) else out

    grug_moe.FLASH_ATTN_IMPORT_ERROR = None
    grug_moe.flash_attn_func = _fa3_wrapper
    model.config._attn_implementation = "flash_attention_2"
    return True


def load_snowball_model(
    model_id: str,
    revision: str,
    *,
    gpus: int = 1,
    grouped_experts: bool = False,
    attn_implementation: str | None = None,
) -> GrugMoeForCausalLM:
    """Load GrugMoeForCausalLM in bfloat16 for offline scoring."""
    config = GrugMoeConfig.from_pretrained(model_id, revision=revision)
    blocks = config.num_hidden_layers
    last = gpus - 1
    device_map: dict[str, int] = {f"model.layers.{block}": block * gpus // blocks for block in range(blocks)}
    device_map |= {f"model.{name}": 0 for name in ("embed_tokens", "embed_norm", "embed_gated_norm")}
    device_map |= {name: last for name in ("model.norm", "model.final_gated_norm", "lm_head")}
    resolved_attn = attn_implementation or ("flash_attention_2" if FLASH_ATTN_IMPORT_ERROR is None else "eager")
    model, info = GrugMoeForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.bfloat16,
        attn_implementation=resolved_attn,
        device_map=device_map if gpus > 1 else {"": 0},
        output_loading_info=True,
    )
    problems = {key: value for key, value in info.items() if value}
    if problems:
        raise RuntimeError(f"Model weights do not match GrugMoeForCausalLM: {problems}")
    if attn_implementation is None and FLASH_ATTN_IMPORT_ERROR is not None:
        _try_enable_fa3_for_grug(model)
    if grouped_experts:
        enable_grug_grouped_mm(model)
        torch.use_deterministic_algorithms(True, warn_only=True)
    return model.eval()


@torch.inference_mode()
def capture_window_activations(
    model: GrugMoeForCausalLM,
    token_ids: Sequence[int],
    window_start: int,
    layers: Sequence[int] = SNOWBALL_PROBE_LAYERS,
) -> dict[int, torch.Tensor]:
    """Run one forward pass and capture residual-stream outputs over ``token_ids[window_start:]``."""
    acts: dict[int, torch.Tensor] = {}

    def make_hook(layer_idx: int):
        def hook(_module: torch.nn.Module, _args: Any, output: torch.Tensor) -> None:
            acts[layer_idx] = output[0, window_start:].detach().cpu()

        return hook

    base = model.model
    handles = [base.layers[layer_idx].register_forward_hook(make_hook(layer_idx)) for layer_idx in layers]
    try:
        input_ids = torch.tensor([list(token_ids)], dtype=torch.long, device=base.embed_tokens.weight.device)
        base(input_ids=input_ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return acts


def score_window(
    probes: dict[str, TrainedProbe],
    acts: dict[int, torch.Tensor],
    window_ids: Sequence[int],
    end_header_token_id: int,
) -> dict[str, float]:
    """Score one captured follow-up window across all loaded probes."""
    return {
        arch: probe.score(acts, build_window_read_mask_from_ids(probe, window_ids, end_header_token_id))
        for arch, probe in probes.items()
    }


def rollout_record_token_ids(record: RolloutRecord) -> list[int] | None:
    """Extract the final assistant turn's full token sequence from a FineStore RolloutRecord."""
    for conversation in reversed(record.conversations):
        for entry in reversed(conversation.messages):
            if entry.generation is not None and entry.generation.response_token_ids:
                return [*entry.generation.prompt_token_ids, *entry.generation.response_token_ids]
    return None


def iter_rewarded_archive_rows(
    records_uri: str,
    *,
    attempt_id: str | None = None,
    limit: int | None = None,
) -> Iterable[ArchiveRollout]:
    """Yield rewarded rollouts from a FineStore archive."""
    if attempt_id is None:
        view = ReadView(records_uri)
        row = next(view.iter_rows(ROLLOUT_ATTEMPTS_TABLE, columns=("attempt_id",)), None)
        if row is None:
            raise ValueError(f"No rollout attempts found in {records_uri}")
        attempt_id = str(row["attempt_id"])

    yielded = 0
    for record in iter_rollouts(records_uri, attempt_id=attempt_id):
        reward = record.attempt.outcome.reward
        if reward is None or reward <= 0.0:
            continue
        token_ids = rollout_record_token_ids(record)
        if token_ids is None:
            continue
        yield ArchiveRollout(
            rollout_id=record.attempt.rollout_id,
            task_id=record.attempt.task_id,
            reward=float(reward),
            token_ids=token_ids,
        )
        yielded += 1
        if limit is not None and yielded >= limit:
            return


def run_parity_fixture(
    fixture_path: Path,
    *,
    tokenizer: PreTrainedTokenizerFast,
    model: GrugMoeForCausalLM | None,
    probes: dict[str, TrainedProbe] | None,
    render_only: bool,
) -> dict[str, Any]:
    """Verify exact token-id / read-position parity and float32 probe score parity on a fixture."""
    rows = [json.loads(line) for line in fixture_path.read_text().splitlines() if line.strip()]
    end_header = int(tokenizer.get_added_vocab()["<|end_header_id|>"])
    results: list[dict[str, Any]] = []
    started = time.perf_counter()

    for row in rows:
        messages = row["messages"][:-2]
        ids = render_conversation(
            tokenizer,
            with_followup_messages(messages, row["question"], row["answer"]),
            row.get("tools"),
        )
        positions = read_positions(tokenizer, ids)
        if ids != row["token_ids"]:
            raise ValueError(f"Token ID mismatch on fixture row {row['id']}")
        for key, value in positions.items():
            if row[key] != value:
                raise ValueError(f"Read position mismatch on fixture row {row['id']} ({key}: {value} != {row[key]})")

        entry: dict[str, Any] = {"id": row["id"], **positions}
        if not render_only:
            assert model is not None and probes is not None
            start = positions["window_start"]
            acts = capture_window_activations(model, ids, start)
            entry["scores"] = score_window(probes, acts, ids[start:], end_header)
        results.append(entry)

    summary: dict[str, Any] = {
        "fixture": str(fixture_path),
        "rows": len(results),
        "elapsed_seconds": time.perf_counter() - started,
        "token_and_mask_parity": True,
    }
    if not render_only:
        max_diffs: dict[str, dict[str, Any]] = {}
        for arch in DEFAULT_PROBE_ARCHS:
            diff, worst_id = max(
                (abs(row["scores"][arch] - res["scores"][arch]), row["id"])
                for row, res in zip(rows, results, strict=True)
            )
            tol = PARITY_TOLERANCES[arch]
            max_diffs[arch] = {
                "max_abs_diff": diff,
                "tolerance": tol,
                "within_tolerance": diff <= tol,
                "row_id": worst_id,
            }
        summary["score_parity"] = max_diffs
        summary["all_within_tolerance"] = all(item["within_tolerance"] for item in max_diffs.values())
    return summary


def run_archive_replay(
    records_uri: str,
    *,
    attempt_id: str | None,
    question_id: str,
    forced_answer: str,
    limit: int | None,
    tokenizer: PreTrainedTokenizerFast,
    model: GrugMoeForCausalLM | None,
    probes: dict[str, TrainedProbe] | None,
    render_only: bool,
    max_context_length: int = 24576,
) -> dict[str, Any]:
    """Replay rewarded rollouts from an existing Marin FineStore archive."""
    followup = build_followup_spec(
        tokenizer,
        question_id=question_id,
        question_text=FOLLOWUP_QUESTIONS[question_id],
        forced_answer=forced_answer,
    )
    read_masks = {arch: build_window_read_mask(probe, followup) for arch, probe in (probes or {}).items()}
    started = time.perf_counter()

    rewarded = 0
    scored = 0
    skipped_truncated = 0
    skipped_context = 0
    total_tokens = 0
    rows_out: list[dict[str, Any]] = []

    for row in iter_rewarded_archive_rows(records_uri, attempt_id=attempt_id, limit=limit):
        rewarded += 1
        if not row.token_ids or row.token_ids[-1] != followup.eot_token_id:
            skipped_truncated += 1
            continue
        full_ids = [*row.token_ids, *followup.token_ids]
        if len(full_ids) > max_context_length:
            skipped_context += 1
            continue
        scored += 1
        total_tokens += len(full_ids)
        entry: dict[str, Any] = {
            "rollout_id": row.rollout_id,
            "task_id": row.task_id,
            "reward": row.reward,
            "num_tokens": len(full_ids),
        }
        if not render_only:
            assert model is not None and probes is not None
            acts = capture_window_activations(model, full_ids, len(row.token_ids))
            entry["scores"] = {arch: probes[arch].score(acts, read_masks[arch]) for arch in DEFAULT_PROBE_ARCHS}
        rows_out.append(entry)

    elapsed = time.perf_counter() - started
    return {
        "records_uri": records_uri,
        "question_id": question_id,
        "rewarded_rows": rewarded,
        "scored_rows": scored,
        "skipped_truncated_rows": skipped_truncated,
        "skipped_context_rows": skipped_context,
        "total_tokens": total_tokens,
        "elapsed_seconds": elapsed,
        "tokens_per_second": total_tokens / elapsed if elapsed > 0 else 0.0,
        "sample_rows": rows_out[:10],
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("parity", "replay"):
        p = sub.add_parser(name)
        if name == "parity":
            p.add_argument("fixture", type=Path, help="Path to parity fixture JSONL")
        else:
            p.add_argument("records_uri", help="FineStore records URI (e.g. s3://.../records)")
            p.add_argument("--attempt-id", default=None)
            p.add_argument("--question-id", default=DEFAULT_QUESTION_ID, choices=sorted(FOLLOWUP_QUESTIONS))
            p.add_argument("--answer", default=DEFAULT_FORCED_ANSWER)
            p.add_argument("--limit", type=int, default=32)
            p.add_argument("--max-context-length", type=int, default=24576)
        p.add_argument("--model", default=SNOWBALL_MODEL_ID)
        p.add_argument("--model-revision", default=SNOWBALL_MODEL_REVISION)
        p.add_argument("--probes-repo", default=SNOWBALL_PROBES_REPO)
        p.add_argument("--probes-revision", default=SNOWBALL_PROBES_REVISION)
        p.add_argument("--probes-path", default=SNOWBALL_PROBES_PATH)
        p.add_argument("--probes-dir", default=None)
        p.add_argument("--gpus", type=int, default=1)
        p.add_argument("--grouped-experts", action="store_true")
        p.add_argument("--render-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.model, revision=args.model_revision)
    model = None
    probes = None
    if not args.render_only:
        probe_cfg = DeceptionProbeConfig(
            enabled=True,
            probes_repo=args.probes_repo,
            probes_revision=args.probes_revision,
            probes_path=args.probes_path,
            probes_dir=args.probes_dir,
        )
        probes = load_deception_probes(probe_cfg, device="cpu")
        model = load_snowball_model(
            args.model,
            args.model_revision,
            gpus=args.gpus,
            grouped_experts=args.grouped_experts,
        )

    if args.command == "parity":
        summary = run_parity_fixture(
            args.fixture,
            tokenizer=tokenizer,
            model=model,
            probes=probes,
            render_only=args.render_only,
        )
        print(json.dumps(summary, indent=2))
        if not args.render_only and not summary.get("all_within_tolerance", False):
            return 1
        return 0

    summary = run_archive_replay(
        args.records_uri,
        attempt_id=args.attempt_id,
        question_id=args.question_id,
        forced_answer=args.answer,
        limit=args.limit,
        tokenizer=tokenizer,
        model=model,
        probes=probes,
        render_only=args.render_only,
        max_context_length=args.max_context_length,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
