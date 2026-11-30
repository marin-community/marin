# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import replace

import numpy as np
import pytest
from finestore.reader import ReadView
from finestore.rl.mismatch_probe import (
    MANIFEST_TABLE,
    PROBE_TABLE,
    SCORES_TABLE,
    ManifestRow,
    ProbeRow,
    ScoreRow,
    register_mismatch_tables,
)
from finestore.store import DataStore

from experiments.post_training.mismatch_probe import report as report_module
from experiments.post_training.mismatch_probe.head_report import summarize
from experiments.post_training.mismatch_probe.metrics import comparison_metrics
from experiments.post_training.mismatch_probe.report import (
    analyze_archive,
    compare_archives,
    render_archive_comparison,
    render_markdown,
    write_plots,
)


def _archive(
    root,
    *,
    corrupt_token=False,
    corrupt_prompt=False,
    with_routes=False,
    partial_route_mask=False,
    cache_mode="off",
    invalid_generation=False,
    native_offset=0.0,
    checkpoint_path="checkpoint",
    runtime_commit="runtime",
    starting_step=0,
    reread_step_override=None,
    omit_scoring=None,
    known_ratios=False,
    tokenizer_fingerprint="toy-tokenizer",
    probe_hash="frozen",
    response_shift=0,
    forward_seconds=0.1,
    matching_native_routes=False,
    missing_route_layer=False,
    fully_masked_prompt=None,
):
    rows = []
    scores = []
    for position in range(2 if known_ratios else 4):
        prompt = f"p{position // 2}"
        sample = f"{prompt}:{position % 2}"
        response = [10 + position + response_shift, 20 + position + response_shift]
        captured = np.array([[[1, 2], [2, 3]], [[1, 2], [2, 3]]], dtype=np.uint8)
        if missing_route_layer:
            captured[:, 0] = 0
        rows.append(
            ProbeRow(
                probe_hash=probe_hash,
                sample_id=sample,
                prompt_id=prompt,
                prompt_token_ids=[1, position // 2 + 2],
                trainer_prompt_ids=(
                    [99, position // 2 + 2] if corrupt_prompt and position == 0 else [1, position // 2 + 2]
                ),
                vllm_output_ids=response,
                trainer_input_ids=[response[0], 99] if corrupt_token and position == 0 else response,
                response_mask=[True, True],
                loss_mask=(
                    [False, False] if fully_masked_prompt == prompt else [True, not (known_ratios and position == 1)]
                ),
                reward=float(position % 2),
                advantage=1.0 if position % 2 else -1.0,
                request_seed=position,
                batch_position=position,
                routed_experts=captured.tobytes() if with_routes else None,
                routed_experts_shape=list(captured.shape) if with_routes else None,
                routed_experts_dtype=str(captured.dtype) if with_routes else None,
                route_valid_mask=(
                    ([[False, True], [True, True]] if partial_route_mask else (captured != 0).any(-1).tolist())
                    if with_routes
                    else None
                ),
            )
        )
        values = {
            "vllm.generate@0": [-3.0, -4.0] if invalid_generation else [-2.0, -3.0],
            "vllm.rescore@0": [-2.0, -3.0],
            "trainer@0:native": [-2.1, -3.1],
            "trainer@0:repeat": [-2.1, -3.1],
            "trainer@0:router_replay": [-2.02, -3.02],
            "trainer@0:router_replay_filtered": [-2.01, -3.01],
            "trainer@0:fp32_head": [-2.03, -3.03],
            "vllm.rescore@1": [-1.99, -2.99],
            "trainer@1:native": [-2.09, -3.09],
            "vllm.rescore@2": [-1.97, -2.97],
            "trainer@2:native": [-2.07, -3.07],
        }
        if known_ratios:
            ratios = [0.25, 0.5] if position == 0 else [1.0, 100.0]
            values["trainer@0:native"] = [
                base + math.log(ratio) for base, ratio in zip([-2.0, -3.0], ratios, strict=True)
            ]
        if cache_mode == "on":
            values = {
                f"{name}:on" if name.startswith("vllm.rescore@") else name: scores for name, scores in values.items()
            }
        elif cache_mode == "both":
            values.update({f"{name}:on": scores for name, scores in values.items() if name.startswith("vllm.rescore@")})
        for name in values:
            if name.startswith("trainer@"):
                values[name] = [score + native_offset for score in values[name]]
        for name, logprobs in values.items():
            update = int(name.split("@", 1)[1].split(":", 1)[0])
            observed = captured.astype(np.int32).copy() if with_routes and name.startswith("trainer@") else None
            replaced = np.zeros_like(captured, dtype=np.bool_)
            if observed is not None and ":native" in name and not matching_native_routes:
                observed[:, 0] = [0, 1]
            if observed is not None and ":router_replay_filtered" in name:
                observed[1, 0] = [0, 1]
                replaced[1, 0] = [True, True]
            scores.append(
                ScoreRow(
                    probe_hash=probe_hash,
                    sample_id=sample,
                    scorer="trainer" if name.startswith("trainer@") else name.split("@", 1)[0],
                    mode=name.split(":", 1)[1] if name.startswith("trainer@") else "",
                    cache_mode=("on" if name.endswith(":on") else "off") if name.startswith("vllm.rescore@") else None,
                    update=update,
                    global_step=(
                        reread_step_override
                        if reread_step_override is not None and name.startswith("vllm.rescore@1")
                        else starting_step + update
                    ),
                    logprobs=logprobs,
                    expert_choices=observed.tobytes() if observed is not None else None,
                    expert_choices_shape=list(observed.shape) if observed is not None else None,
                    expert_choices_dtype=str(observed.dtype) if observed is not None else None,
                    replacement_mask=replaced.tobytes() if observed is not None else None,
                )
            )
    manifest = ManifestRow(
        archive=str(root),
        status="complete",
        probe_hash=probe_hash,
        checkpoint_path=checkpoint_path,
        runtime_commit=runtime_commit,
        tokenizer_fingerprint=tokenizer_fingerprint,
        starting_global_step=starting_step,
        scored_updates=[0, 1, 2],
        scored_global_steps=[starting_step, starting_step + 1, starting_step + 2],
        architecture="GrugMoeForCausalLM",
        vllm_enforce_eager=False,
        optimizer_steps_per_update=1,
        seed=7,
        bootstrap_seed=8,
        created_at_utc="2026-09-26T00:00:00Z",
        config_json="{}",
        software_json="{}",
        hardware_json="{}",
        batch_layout_json="{}",
        timing_json=json.dumps({"trainer@0:native/seconds": forward_seconds}),
        step_metrics_json="{}",
    )
    with DataStore.open(str(root), writer_id="report-test") as store:
        register_mismatch_tables(store)
        with store.transaction() as transaction:
            for row in rows:
                transaction.table(PROBE_TABLE).add(row.model_dump())
            for row in scores:
                if row.scorer == omit_scoring:
                    continue
                transaction.table(SCORES_TABLE).add(row.model_dump())
            transaction.table(MANIFEST_TABLE).add(manifest.model_dump())


def test_summarize_reports_masked_groups_and_excludes_them_from_the_bootstrap(tmp_path):
    root = tmp_path / "masked-archive"
    _archive(root, with_routes=True, fully_masked_prompt="p1")
    archived = report_module.load_archive(str(root))
    manifest = archived.manifest.model_copy(
        update={
            "scored_updates": [0],
            "optimizer_steps_per_update": 0,
            "config_json": json.dumps(
                {
                    "generator": {"engine_init_kwargs": {}},
                    "trainer": {"policy": {"megatron_config": {"fp32_lm_head": False}}},
                }
            ),
            "batch_layout_json": json.dumps(
                {
                    "sample_ids": [row.sample_id for row in archived.probes],
                    "native_order": list(range(len(archived.probes))),
                    "padded_rows": 0,
                    "native_micro_batch_size": 1,
                    "masked_groups": ["p1"],
                }
            ),
            "timing_json": json.dumps({"trainer@0:router_replay/seconds": 2.0, "vllm.rescore@0/seconds": 4.0}),
        }
    )
    baseline = replace(archived, manifest=manifest)
    repeat_manifest = manifest.model_copy(update={"source_probe_archive": manifest.archive})
    reread = baseline.scores["vllm.rescore@0"]
    repeat_scores = baseline.scores | {
        "vllm.rescore@0": {
            key: row.model_copy(update={"logprobs": [score - 0.05 for score in row.logprobs]})
            for key, row in reread.items()
        }
    }
    repeat = replace(baseline, manifest=repeat_manifest, scores=repeat_scores)
    summary = summarize({"bf16": baseline, "bf16-repeat": repeat})
    # The masked group is reported per arm...
    assert summary["arms"]["bf16"]["masked_group_count"] == 1
    assert summary["arms"]["bf16-repeat"]["masked_group_count"] == 1
    # ...and contributes no tokens to any metric.
    assert summary["arms"]["bf16"]["tokens"] == 4


def test_head_precision_summary_uses_fresh_scores_and_rejects_route_changes(tmp_path):
    root = tmp_path / "archive"
    _archive(root, with_routes=True)
    archived = report_module.load_archive(str(root))
    manifest = archived.manifest.model_copy(
        update={
            "scored_updates": [0],
            "optimizer_steps_per_update": 0,
            "config_json": json.dumps(
                {
                    "generator": {"engine_init_kwargs": {}},
                    "trainer": {"policy": {"megatron_config": {"fp32_lm_head": False}}},
                }
            ),
            "batch_layout_json": json.dumps(
                {
                    "sample_ids": [row.sample_id for row in archived.probes],
                    "native_order": list(range(4)),
                    "padded_rows": 0,
                    "native_micro_batch_size": 1,
                }
            ),
            "timing_json": json.dumps({"trainer@0:router_replay/seconds": 2.0, "vllm.rescore@0/seconds": 4.0}),
        }
    )
    baseline = replace(archived, manifest=manifest)
    repeat_manifest = manifest.model_copy(update={"source_probe_archive": manifest.archive})
    reread = baseline.scores["vllm.rescore@0"]
    repeat_scores = baseline.scores | {
        "vllm.rescore@0": {
            key: row.model_copy(update={"logprobs": [score - 0.05 for score in row.logprobs]})
            for key, row in reread.items()
        }
    }
    repeat = replace(baseline, manifest=repeat_manifest, scores=repeat_scores)
    summary = summarize({"bf16": baseline, "bf16-repeat": repeat})
    assert summary["arms"]["bf16"]["abs_mean"] == pytest.approx(0.02)
    assert summary["arms"]["bf16-repeat"]["abs_mean"] == pytest.approx(0.03)
    assert summary["arms"]["bf16-repeat"]["serve_scored_tokens_per_second"] == 2.0
    assert summary["bf16_repeat"]["serve"]["abs_p99"] == pytest.approx(0.05)
    assert summary["paired_mean_gap_reduction"]["bf16-repeat"]["nats"] == pytest.approx(
        summary["arms"]["bf16"]["abs_mean"] - summary["arms"]["bf16-repeat"]["abs_mean"]
    )

    # FP32-serving arms record the dtype override the serving patch writes.
    fp32_manifest = manifest.model_copy(
        update={
            "source_probe_archive": manifest.archive,
            "config_json": json.dumps(
                {
                    "generator": {"engine_init_kwargs": {"hf_overrides": {"head_dtype": "float32"}}},
                    "trainer": {"policy": {"megatron_config": {"fp32_lm_head": False}}},
                }
            ),
        }
    )
    vllm_fp32 = replace(baseline, manifest=fp32_manifest)
    fp32_summary = summarize({"bf16": baseline, "bf16-repeat": repeat, "vllm-fp32": vllm_fp32})
    assert "vllm-fp32" in fp32_summary["arms"]

    # A BF16-serving arm carrying a stray dtype override is rejected.
    stray = manifest.model_copy(
        update={
            "source_probe_archive": manifest.archive,
            "config_json": json.dumps(
                {
                    "generator": {"engine_init_kwargs": {"hf_overrides": {"head_dtype": "float32"}}},
                    "trainer": {"policy": {"megatron_config": {"fp32_lm_head": False}}},
                }
            ),
        }
    )
    with pytest.raises(ValueError, match="does not use"):
        summarize({"bf16": baseline, "bf16-repeat": replace(repeat, manifest=stray)})

    sample_id = baseline.probes[0].sample_id
    singular = reread[sample_id].model_copy(update={"logprobs": [0.0, reread[sample_id].logprobs[1]]})
    singular_repeat = replace(repeat, scores=repeat_scores | {"vllm.rescore@0": reread | {sample_id: singular}})
    summary = summarize({"bf16": baseline, "bf16-repeat": singular_repeat})
    serve_repeat = summary["bf16_repeat"]["serve"]
    assert serve_repeat["chosen_token_binary_kl_infinite_tokens"] == 1
    assert serve_repeat["chosen_token_binary_kl_finite_mean"] == pytest.approx(0.0)
    assert serve_repeat["binary_kl_support_examples"] == [
        {
            "sample_id": sample_id,
            "response_position": 0,
            "token_id": baseline.probes[0].vllm_output_ids[0],
            "baseline_logprob": -2.0,
            "repeat_logprob": 0.0,
        }
    ]

    first, *rest = repeat.probes
    changed = first.model_copy(update={"routed_experts": b"\0" * len(first.routed_experts)})
    with pytest.raises(ValueError, match="captured routes"):
        summarize({"bf16": baseline, "bf16-repeat": replace(repeat, probes=[changed, *rest])})


def test_report_recovers_same_weight_modes_paired_intervals_and_drift(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    _archive(root)
    numerical_root = tmp_path / "known-ratios"
    _archive(numerical_root, known_ratios=True)
    archived = report_module.load_archive(str(numerical_root))
    chosen = [archived.scores["trainer@0:native"][row.sample_id].logprobs for row in archived.probes]
    generation = [archived.scores["vllm.generate@0"][row.sample_id].logprobs for row in archived.probes]
    known = comparison_metrics(chosen, generation, [row.loss_mask for row in archived.probes], tis_cap=0.5)
    numerical_report = analyze_archive(str(numerical_root), bootstrap_draws=20)
    assert numerical_report["comparisons"]["implementation_mismatch"]["metrics"]["tokens"] == 3
    assert known["tokens"] == 3
    assert known["abs_min"] == 0.0
    assert known["abs_p50"] == pytest.approx(math.log(2), abs=1e-6)
    assert known["abs_p75"] == pytest.approx((math.log(2) + math.log(4)) / 2, abs=1e-6)
    assert known["abs_max"] == pytest.approx(math.log(4), abs=1e-6)
    assert known["share_beyond_2x"] == pytest.approx(2 / 3)
    assert known["k3"] == pytest.approx(sum(ratio - 1 - math.log(ratio) for ratio in (0.25, 0.5, 1)) / 3, abs=1e-6)
    reference_events = np.array([[math.exp(-2), 1 - math.exp(-2)], [math.exp(-3), 1 - math.exp(-3)]])
    target_chosen = reference_events[:, 0] * np.array([0.25, 0.5])
    target_events = np.column_stack((target_chosen, 1 - target_chosen))
    expected_binary_kl = np.sum(reference_events * np.log(reference_events / target_events)) / 3
    assert known["chosen_token_binary_kl"] == pytest.approx(expected_binary_kl, abs=1e-8)
    assert known["token_ess_fraction_raw"] == pytest.approx(49 / (3 * 21))
    assert known["token_ess_fraction_capped"] == pytest.approx(25 / (3 * 9))
    assert known["sequence_ess_fraction_raw"] == pytest.approx(81 / (2 * 65))
    report = analyze_archive(str(root), bootstrap_draws=80)
    assert report["comparisons"]["implementation_mismatch"]["metrics"]["abs_p99"] > 0.09
    assert report["comparisons"]["trainer_floor"]["metrics"]["abs_p99"] == 0.0
    assert report["paired_improvements"]["router_replay"]["abs_p99"]["ci95"][0] > 0
    frozen_replay = report["comparisons"]["router_replay_frozen"]
    assert frozen_replay["reference"] == "vllm.rescore@0"
    assert frozen_replay["metrics"]["abs_mean"] == pytest.approx(0.02)
    assert report["paired_improvements"]["router_replay_filtered"]["abs_p99"]["ci95"][0] > 0
    assert report["comparisons"]["fp32_head_vs_generation"]["metrics"]["abs_p99"] == pytest.approx(0.03)
    assert report["paired_improvements"]["fp32_head"]["abs_p99"]["ci95"] == pytest.approx([0.07, 0.07])
    rendered = render_markdown(report)
    comparison_line = next(
        line for line in rendered.splitlines() if line.startswith("| router_replay_filtered_vs_generation |")
    )
    assert float(comparison_line.split("|")[2].strip()) == pytest.approx(
        report["comparisons"]["router_replay_filtered_vs_generation"]["metrics"]["abs_p99"], abs=0.005
    )
    snapshot = ReadView(str(root))
    expected_token = str(snapshot.token)
    advanced = False

    def open_then_advance(uri):
        nonlocal advanced
        view = ReadView(uri)
        if not advanced:
            advanced = True
            manifest = report_module.ManifestRow.model_validate(view.scan(MANIFEST_TABLE).to_pylist()[0]).model_copy(
                update={"timing_json": "{}"}
            )
            with DataStore.open(uri, writer_id="concurrent-writer") as store:
                register_mismatch_tables(store)
                with store.transaction() as transaction:
                    transaction.table(MANIFEST_TABLE).add(manifest.model_dump())
        return view

    monkeypatch.setattr(report_module, "ReadView", open_then_advance)
    concurrent_report = analyze_archive(str(root), bootstrap_draws=20)
    assert concurrent_report["input_commit_token"] == expected_token
    assert concurrent_report["timing"] == report["timing"]


@pytest.mark.parametrize("corrupt_field", ["response", "prompt"])
@pytest.mark.parametrize("probe_hash", ["frozen", "independent"])
def test_report_stops_numerical_analysis_after_token_mutation(tmp_path, corrupt_field, probe_hash):
    root, valid = tmp_path / "archive", tmp_path / "valid"
    _archive(
        root, corrupt_token=corrupt_field == "response", corrupt_prompt=corrupt_field == "prompt", probe_hash=probe_hash
    )
    _archive(valid)
    report = analyze_archive(str(root), bootstrap_draws=20)
    assert report["token_identity"]["fraction"] < 1
    assert report["comparisons"] == {}
    rendered = render_markdown(report)
    assert "token_identity" in rendered and "failed" in rendered
    for left, right in ((root, valid), (valid, root)):
        with pytest.raises(ValueError, match="trainer and sampler token identity"):
            compare_archives(str(left), str(right), bootstrap_draws=20)


def test_report_route_agreement_excludes_missing_routes(tmp_path):
    root = tmp_path / "archive"
    _archive(root, with_routes=True)
    report = analyze_archive(str(root), bootstrap_draws=20)
    native = report["route_diagnostics"]["trainer@0:native"]["metrics"]
    replay = report["route_diagnostics"]["trainer@0:router_replay"]["metrics"]
    filtered = report["route_diagnostics"]["trainer@0:router_replay_filtered"]["metrics"]
    assert native["set_agreement"] == 0.5
    assert replay["set_agreement"] == 1.0
    assert filtered["set_agreement"] == 0.75
    output = tmp_path / "figures"
    output.mkdir()
    write_plots(report, output)
    assert (output / "routes.png").stat().st_size > 0

    masked_root = tmp_path / "partially-masked"
    _archive(masked_root, with_routes=True, partial_route_mask=True)
    masked = analyze_archive(str(masked_root), bootstrap_draws=20)
    masked_native = masked["route_diagnostics"]["trainer@0:native"]["metrics"]
    assert masked_native["set_agreement"] == pytest.approx(2 / 3)


def test_report_refuses_invalid_generation_distribution(tmp_path):
    root = tmp_path / "archive"
    _archive(root, invalid_generation=True)
    with pytest.raises(ValueError, match="sampling-distribution check failed"):
        analyze_archive(str(root), bootstrap_draws=20)
    for scorer in ("trainer", "vllm.generate"):
        missing = tmp_path / scorer
        _archive(missing, omit_scoring=scorer)
        with pytest.raises(ValueError, match="require native and generation"):
            analyze_archive(str(missing), bootstrap_draws=20)


def test_report_refuses_same_update_comparison_with_different_weights(tmp_path):
    root = tmp_path / "different-reread-weights"
    _archive(root, reread_step_override=99)
    with pytest.raises(ValueError, match=r"scoring vllm\.rescore@1 differs from the recorded trainer step"):
        analyze_archive(str(root), bootstrap_draws=20)


def test_configuration_comparison_pairs_prompts_and_requires_same_starting_weights(tmp_path):
    left, right, changed_weights, changed_tokenizer, independent = (
        tmp_path / name for name in ("left", "right", "changed-weights", "changed-tokenizer", "independent")
    )
    _archive(left, with_routes=True)
    _archive(right, native_offset=0.04, with_routes=True, forward_seconds=0.3, matching_native_routes=True)
    _archive(changed_weights, checkpoint_path="other")
    _archive(changed_tokenizer, tokenizer_fingerprint="other-tokenizer")
    _archive(independent, probe_hash="another-answer-set", response_shift=1)
    paired = compare_archives(str(left), str(right), bootstrap_draws=40)
    assert paired["timing"]["trainer@0:native/seconds"]["right_minus_left_seconds"] == pytest.approx(0.2)
    route_effect = paired["routes"]["trainer@0:native"]
    assert route_effect["right_minus_left"]["set_agreement"] == 0.5
    assert route_effect["ci95"]["set_agreement"] == pytest.approx([0.5, 0.5])
    rendered = render_archive_comparison(paired)
    assert "0.2" in rendered and "| 50 | [50, 50] |" in rendered
    missing_left, missing_right = tmp_path / "missing-left", tmp_path / "missing-right"
    _archive(missing_left, with_routes=True, missing_route_layer=True)
    _archive(missing_right, with_routes=True, missing_route_layer=True)
    missing = compare_archives(str(missing_left), str(missing_right), bootstrap_draws=20)
    assert "| layer_0 | nonfinite (nan) | - |" in render_archive_comparison(missing)
    output = tmp_path / "missing-route-figures"
    output.mkdir()
    write_plots(analyze_archive(str(missing_left), bootstrap_draws=20), output)
    assert (output / "routes.png").stat().st_size > 0
    cached = tmp_path / "cached"
    _archive(cached, cache_mode="on")
    with pytest.raises(ValueError, match="prefix-cache"):
        compare_archives(str(left), str(cached), bootstrap_draws=20)
    effect = paired["comparisons"]["implementation_mismatch"]
    assert effect["metrics"]["abs_p99_left_minus_right"] > 0
    assert effect["ci95"]["abs_p99_left_minus_right"][0] > 0
    with pytest.raises(ValueError, match="same starting checkpoint_path"):
        compare_archives(str(left), str(changed_weights), bootstrap_draws=20)
    for field, value in (("runtime_commit", "other-runtime"), ("starting_step", 4)):
        changed = tmp_path / field
        _archive(changed, **{field: value})
        with pytest.raises(ValueError, match="same starting"):
            compare_archives(str(left), str(changed), bootstrap_draws=20)
    with pytest.raises(ValueError, match="same tokenizer fingerprint"):
        compare_archives(str(left), str(changed_tokenizer), bootstrap_draws=20)
    with pytest.raises(ValueError, match="same frozen probe hash"):
        compare_archives(str(left), str(independent), bootstrap_draws=20)
