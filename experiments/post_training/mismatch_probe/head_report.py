# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared analysis of the LM-head precision arms on frozen probe tokens.

The Snowball and Mochi head probes run the same five arms (BF16 baseline,
BF16 repeat, FP32 serving only, FP32 learner only, FP32 in both) over the
same collected responses and captured routes. This module holds the archive
checks, scoring and repeat contrasts for those probes.
"""

from __future__ import annotations

import hashlib
import json
from typing import NamedTuple

import click
import numpy as np

from experiments.post_training.mismatch_probe.launch import (
    BF16_BASELINE_ARM,
    BF16_REPEAT_ARM,
    BOTH_FP32_ARM,
    FP32_HEAD_DTYPE,
    HEAD_DTYPE_KEY,
    HEAD_PRECISION,
    HF_OVERRIDES_KEY,
    MEGATRON_FP32_ARM,
    ROUTER_REPLAY_MODE,
    VLLM_FP32_ARM,
)
from experiments.post_training.mismatch_probe.metrics import comparison_metrics, prompt_cluster_bootstrap
from experiments.post_training.mismatch_probe.report import (
    ArchiveData,
    _comparison_rows,
    _finite_json,
    _rescore_scoring,
    _route_counts,
    _trainer_scoring,
    load_archive,
)

REPLAY = _trainer_scoring(0, ROUTER_REPLAY_MODE)
SERVING = _rescore_scoring(0)
# Maximum binary-KL support examples recorded per repeat contrast.
SUPPORT_EXAMPLE_CAP = 10
METRICS = (
    "tokens",
    "abs_mean",
    "abs_p99",
    "k3",
    "chosen_token_binary_kl",
    "chosen_token_binary_kl_infinite_tokens",
    "chosen_token_binary_kl_finite_mean",
)


class FrozenIdentity(NamedTuple):
    """Fields two arm archives must match to be directly comparable."""

    checkpoint_path: str
    runtime_commit: str
    probe_hash: str
    tokenizer_fingerprint: str
    starting_global_step: int
    hardware_json: str
    sample_ids: list[str]
    native_order: list[int]
    padded_rows: int
    native_micro_batch_size: int


class BinaryKLSupportExample(NamedTuple):
    """One token where the repeat put all probability mass on the chosen token.

    A zero repeat log-prob means the chosen token holds the entire
    distribution, so the reference's mass on other tokens makes the binary
    KL infinite.
    """

    sample_id: str
    response_position: int
    token_id: int
    baseline_logprob: float
    repeat_logprob: float

    def as_report(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "response_position": self.response_position,
            "token_id": self.token_id,
            "baseline_logprob": self.baseline_logprob,
            "repeat_logprob": self.repeat_logprob,
        }


def frozen_identity(archive: ArchiveData) -> FrozenIdentity:
    manifest = archive.manifest
    batch = json.loads(manifest.batch_layout_json)
    return FrozenIdentity(
        checkpoint_path=manifest.checkpoint_path,
        runtime_commit=manifest.runtime_commit,
        probe_hash=manifest.probe_hash,
        tokenizer_fingerprint=manifest.tokenizer_fingerprint,
        starting_global_step=manifest.starting_global_step,
        hardware_json=manifest.hardware_json,
        sample_ids=batch["sample_ids"],
        native_order=batch["native_order"],
        padded_rows=batch["padded_rows"],
        native_micro_batch_size=batch["native_micro_batch_size"],
    )


def route_hash(archive: ArchiveData) -> str:
    digest = hashlib.sha256()
    for row in archive.probes:
        if row.routed_experts is None:
            raise ValueError(f"Missing captured routes for {row.sample_id}")
        metadata = (row.sample_id, row.routed_experts_shape, row.routed_experts_dtype, row.route_valid_mask)
        digest.update(json.dumps(metadata).encode())
        digest.update(row.routed_experts)
    return digest.hexdigest()


def absolute_gap_sums(archive: ArchiveData) -> np.ndarray:
    rows = _comparison_rows(archive.probes, archive.scores, REPLAY, SERVING)
    return np.asarray(
        [
            np.abs(np.asarray(target, dtype=np.float64) - reference)[mask].sum()
            for target, reference, mask in zip(rows.target, rows.reference, rows.masks, strict=True)
        ]
    )


def repeat_metrics(baseline: ArchiveData, repeat: ArchiveData, scoring: str) -> dict:
    original_rows = [baseline.scores[scoring][row.sample_id].logprobs for row in baseline.probes]
    repeat_rows = [repeat.scores[scoring][row.sample_id].logprobs for row in baseline.probes]
    scores = comparison_metrics(repeat_rows, original_rows, [row.loss_mask for row in baseline.probes])
    summary = {metric: scores[metric] for metric in METRICS}
    if scores["chosen_token_binary_kl_infinite_tokens"]:
        support_examples = []
        for row, original_scores, repeat_scores in zip(baseline.probes, original_rows, repeat_rows, strict=True):
            for position, (original, repeated, valid) in enumerate(
                zip(original_scores, repeat_scores, row.loss_mask, strict=True)
            ):
                # The reference assigns mass to other tokens and the target assigns none.
                if valid and original < 0.0 and repeated == 0.0:
                    support_examples.append(
                        BinaryKLSupportExample(
                            sample_id=row.sample_id,
                            response_position=position,
                            token_id=row.vllm_output_ids[position],
                            baseline_logprob=original,
                            repeat_logprob=repeated,
                        )
                    )
            if len(support_examples) >= SUPPORT_EXAMPLE_CAP:
                break
        summary["binary_kl_support_examples"] = [
            example.as_report() for example in support_examples[:SUPPORT_EXAMPLE_CAP]
        ]
    return summary


def _check_frozen_identity(baseline: ArchiveData, archive: ArchiveData, arm: str) -> None:
    if frozen_identity(archive) != frozen_identity(baseline) or route_hash(archive) != route_hash(baseline):
        raise ValueError(f"{arm} does not use the same checkpoint, runtime, layout, tokens and captured routes")


def _check_reuse(baseline: ArchiveData, archive: ArchiveData, arm: str) -> None:
    if arm != BF16_BASELINE_ARM and archive.manifest.source_probe_archive != baseline.manifest.archive:
        raise ValueError(f"{arm} did not reuse the BF16 collector archive")


def _check_scoring_only(archive: ArchiveData, arm: str) -> None:
    if archive.manifest.scored_updates != [0] or archive.manifest.optimizer_steps_per_update != 0:
        raise ValueError(f"{arm} is not a scoring-only run")


def _check_token_ids(archive: ArchiveData, arm: str) -> None:
    if any(
        row.prompt_token_ids != row.trainer_prompt_ids or row.vllm_output_ids != row.trainer_input_ids
        for row in archive.probes
    ):
        raise ValueError(f"{arm} has different token IDs in the trainer and vLLM")


def _check_head_flags(archive: ArchiveData, arm: str) -> None:
    config = json.loads(archive.manifest.config_json)
    engine_kwargs = config["generator"]["engine_init_kwargs"]
    precision = HEAD_PRECISION[arm]
    if precision.serving_fp32:
        # Only FP32-serving arms carry the dtype override; a missing or
        # renamed key must fail loudly, not default to BF16.
        overrides = engine_kwargs.get(HF_OVERRIDES_KEY, {})
        if HEAD_DTYPE_KEY not in overrides:
            raise ValueError(f"{arm} recorded no serving head dtype")
        if overrides[HEAD_DTYPE_KEY] != FP32_HEAD_DTYPE:
            raise ValueError(f"{arm} recorded the wrong head precision flags")
    elif HF_OVERRIDES_KEY in engine_kwargs and HEAD_DTYPE_KEY in engine_kwargs[HF_OVERRIDES_KEY]:
        # BF16-serving arms must not carry a stray dtype override.
        raise ValueError(f"{arm} recorded a serving head dtype the arm does not use")
    megatron_config = config["trainer"]["policy"]["megatron_config"]
    if "fp32_lm_head" not in megatron_config:
        raise ValueError(f"{arm} recorded no learner head flag")
    if megatron_config["fp32_lm_head"] != precision.learner_fp32:
        raise ValueError(f"{arm} recorded the wrong head precision flags")


def _check_routes(archive: ArchiveData, arm: str) -> None:
    counts, matches = _route_counts(archive.probes, archive.scores[REPLAY])
    if counts.sum() == 0 or counts.sum() != matches.sum():
        raise ValueError(f"{arm} did not replay all captured routes on valid loss tokens")


def arm_metrics(archive: ArchiveData) -> dict:
    timing = json.loads(archive.manifest.timing_json)
    scores = _comparison_rows(archive.probes, archive.scores, REPLAY, SERVING).metrics(list(range(len(archive.probes))))
    counts, _ = _route_counts(archive.probes, archive.scores[REPLAY])
    layout = json.loads(archive.manifest.batch_layout_json)
    return {
        "archive": archive.manifest.archive,
        "config_sha256": hashlib.sha256(archive.manifest.config_json.encode()).hexdigest(),
        "replayed_route_rows": int(counts.sum()),
        "masked_group_count": len(layout.get("masked_groups") or []),
        **{metric: scores[metric] for metric in METRICS},
        "serve_scored_tokens_per_second": scores["tokens"] / timing[f"{SERVING}/seconds"],
        "trainer_scored_tokens_per_second": scores["tokens"] / timing[f"{REPLAY}/seconds"],
    }


def summarize(archives: dict[str, ArchiveData]) -> dict:
    """Score each arm's serve-vs-trainer gap and bootstrap the reductions.

    Each arm is checked for reuse of the BF16 collector archive, update-0-only
    scoring, identical tokens and captured routes, and the head precision
    flags its arm name claims. The BF16 repeat's reduction is measured
    against the original BF16 run; FP32 arms are measured against the average
    of the BF16 baseline and repeat runs.
    """
    baseline = archives[BF16_BASELINE_ARM]
    result = {"probe_hash": baseline.manifest.probe_hash, "route_hash": route_hash(baseline), "arms": {}}
    for arm, archive in archives.items():
        _check_frozen_identity(baseline, archive, arm)
        _check_reuse(baseline, archive, arm)
        _check_scoring_only(archive, arm)
        _check_token_ids(archive, arm)
        _check_head_flags(archive, arm)
        _check_routes(archive, arm)
        result["arms"][arm] = arm_metrics(archive)
    repeat = archives[BF16_REPEAT_ARM]
    result["bf16_repeat"] = {
        "serve": repeat_metrics(baseline, repeat, SERVING),
        "trainer": repeat_metrics(baseline, repeat, REPLAY),
    }
    if BOTH_FP32_ARM in archives:
        result["fp32_repeat"] = {
            "serve": repeat_metrics(archives[VLLM_FP32_ARM], archives[BOTH_FP32_ARM], SERVING),
            "trainer": repeat_metrics(archives[MEGATRON_FP32_ARM], archives[BOTH_FP32_ARM], REPLAY),
        }

    baseline_sums = absolute_gap_sums(baseline)
    repeat_sums = absolute_gap_sums(repeat)
    averaged_sums = (baseline_sums + repeat_sums) / 2
    token_counts = np.asarray([sum(row.loss_mask) for row in baseline.probes])
    prompt_ids = [row.prompt_id for row in baseline.probes]
    # Fully-masked groups carry no scored token: the paired bootstrap must
    # cluster only over prompts that contribute to the gap at all.
    scored = [prompt for prompt, count in zip(prompt_ids, token_counts, strict=True) if count > 0]
    scored_rows = [index for index, count in enumerate(token_counts) if count > 0]
    result["paired_mean_gap_reduction"] = {}
    for arm, archive in archives.items():
        if arm == BF16_BASELINE_ARM:
            continue
        # Positive means a smaller train-serve gap. Use the original BF16
        # run as reference for the repeat contrast and both controls for FP32.
        reduction = baseline_sums - repeat_sums if arm == BF16_REPEAT_ARM else averaged_sums - absolute_gap_sums(archive)

        def paired_reduction(positions: list[int], reduction: np.ndarray = reduction) -> dict[str, float]:
            rows = [scored_rows[position] for position in positions]
            return {"nats": float(reduction[rows].sum() / token_counts[rows].sum())}

        paired = prompt_cluster_bootstrap(scored, paired_reduction, seed=baseline.manifest.bootstrap_seed)
        if "nats" not in paired.intervals:
            # A missing interval means every bootstrap draw was non-finite;
            # record that loudly instead of writing a null CI.
            raise ValueError(f"{arm} has no finite paired-gap bootstrap draws")
        result["paired_mean_gap_reduction"][arm] = {
            "nats": paired.point["nats"],
            "prompt_bootstrap_ci95": paired.intervals["nats"],
        }
    return _finite_json(result)


@click.command(help=__doc__)
@click.argument("archives", nargs=len(HEAD_PRECISION))
def main(archives: tuple[str, ...]) -> None:
    """Read archives in BF16, BF16 repeat, vLLM FP32, Megatron FP32, both FP32 order."""
    loaded = {arm: load_archive(uri) for arm, uri in zip(HEAD_PRECISION, archives, strict=True)}
    click.echo(json.dumps(summarize(loaded), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
