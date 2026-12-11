# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the dataset release: `data/<config>/<table>.csv|parquet`, `MANIFEST.json` and `figures_tables.csv`.

`uv run python -m experiments.domain_phase_mix.release.export_dataset [--out release_build] [--private-dir DIR]`

`build_tables` runs every exporter once, and `public_names.publish` renames the values that keep internal names; the
record of those renames goes to `--aliases`, by default the repository's `public_name_aliases.csv`. `write` replaces
the build's data folder, writes each table (Parquet for the
`fits` tables, the StarCoder dense grid and the trajectories; CSV with pandas' shortest round-trip float repr for the
rest, so every value is bit-identical to the exported one), writes figures_tables.csv without the builder column
that only the repository's copy keeps, and writes the public manifest: the build's commit, per table its config,
path, format, rows, columns, bytes, SHA-256, where its observation ids (W&B run ids) come from (`keying`) and notes,
and the cross-table consistency problems. SOURCES.json (every table's absolute source paths) goes to the private
directory, which must lie outside the build; the public manifest names no source files. The command exits
non-zero, after writing the manifest, when two tables disagree about a run.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from experiments.domain_phase_mix.release import checks, context, naming, paths, public_names
from experiments.domain_phase_mix.release.configs import (
    domain_sweeps,
    fits,
    heldout,
    ladder,
    large_scale,
    partition_tasks,
    starcoder,
    swarm_llama,
    swarm_qwen3,
    validation,
)

FIGURES_TABLES = paths.REPO / "experiments/domain_phase_mix/release/figures_tables.csv"
FIGURES_INDEX_COLUMNS = ["label", "kind", "file", "configs"]  # published; `builder` names our internal scripts
MANIFEST = "MANIFEST.json"
SOURCES = "SOURCES.json"  # private
# Configs whose tables share one folder: every `starcoder_*`, `fits_*` and `domain_sweeps_*` table.
SHARED_FOLDERS = ("starcoder", "fits", "domain_sweeps")
PARQUET_TABLES = ("starcoder_dense_grid", "starcoder_trajectories")  # and every `fits_*` table
# The exporter behind each config, whose `required_sources()` are the config's sources; `run_sets` has none.
EXPORTER = {
    "partition": partition_tasks,
    "tasks": partition_tasks,
    "swarm_qwen3_360m_1p6b": swarm_qwen3,
    "swarm_llama_160m_1p2b": swarm_llama,
    "swarm_llama_200m_6b": swarm_llama,
    "heldout": heldout,
    "validation_3e18": validation,
    "ladder": ladder,
    "ladder_accuracy": ladder,
    "ladder_compute_equivalence": ladder,
    "ladder_unimax_cap_sweep": ladder,
    "starcoder": starcoder,
    "domain_sweeps": domain_sweeps,
    "fits": fits,
    "large_scale": large_scale,
}

NO_IDS = "The table has no observation ids."
# Where each table's observation ids, W&B run ids, come from; one training run has one id wherever it appears.
KEYING = {
    "partition": NO_IDS,
    "tasks": NO_IDS,
    "swarm_qwen3_360m_1p6b": (
        "Each run's W&B run id: its training run name with its six-hex-digit hash. The 42 phase-constant fit rows (3 "
        "baselines, 39 deletions) take the id of the two-phase swarm's run that trained the mixture in both phases."
    ),
    "swarm_llama_160m_1p2b": "Each run's W&B run id: its training run name with its six-hex-digit hash.",
    "swarm_llama_200m_6b": "Each run's W&B run id: its training run name with its six-hex-digit hash.",
    "heldout": (
        "Each run's W&B run id: the training run name with its six-hex-digit hash that the registry, a validation "
        "launch or the scale-transfer launch records, or for the 134 Llama 200M runs of the registry, which records "
        "none for them, the id read from W&B. 20 of those ids keep only the last 54 characters of the run name."
    ),
    "validation_3e18": (
        "Each run's W&B run id: its training run name with its six-hex-digit hash, from its evaluation-metrics path or "
        "its launch's record of run names."
    ),
    "ladder": (
        "Each run's W&B run id: its training run name with its six-hex-digit hash; the 3e18 copies keep the ids of "
        "their validation_3e18 and swarm_qwen3_360m_1p6b rows."
    ),
    "ladder_accuracy": "The ladder's ids of the four scored 1e21 runs.",
    "ladder_compute_equivalence": NO_IDS,
    "ladder_unimax_cap_sweep": NO_IDS,
    "starcoder_observations": (
        "Each atlas run's W&B run id: its training run name, after the prefix c2v4c_ for the 78 coupled "
        "learning-rate-onset runs, whose launch put it before every W&B run id."
    ),
    "starcoder_curve_membership": "The starcoder_observations ids of each curve's runs.",
    "starcoder_curves": NO_IDS,
    "starcoder_fit_parameters": NO_IDS,
    "starcoder_dense_grid": NO_IDS,
    "starcoder_diagonal": "Each run's W&B run id, its training run name.",
    "starcoder_epoch_matching": "Each run's W&B run id, its training run name.",
    "starcoder_epoch_matching_grid": (
        "The table has no observation ids; arm and starcoder_weight name the starcoder_epoch_matching runs at each "
        "trained weight."
    ),
    "starcoder_curricula": NO_IDS,
    "starcoder_curricula_matched_nd": NO_IDS,
    "starcoder_curricula_matched_nd_confirmation": "The W&B run ids of each pair's two runs.",
    "starcoder_transition": (
        "Each run's W&B run id: its training run name, or for a gradient-conflict run gcfv9_ and its trajectory id."
    ),
    "starcoder_ramp_designs": "The W&B run ids of each ramp run, its abrupt source run and its tied comparator.",
    "starcoder_trajectories": (
        "Each run's W&B run id: its training run name, or for a gradient-conflict run gcfv9_ and its trajectory id."
    ),
    "starcoder_repeat_noise": "Each run's W&B run id: its training run name with its six-hex-digit hash.",
    "domain_sweeps": "Each run's W&B run id: its training run name, to which these launches append no hash.",
    "domain_sweeps_olmix_fits": NO_IDS,
    "fits_task_parameters": NO_IDS,
    "fits_swarm_predictions": "The ids of the fit rows of swarm_qwen3_360m_1p6b.",
    "fits_heldout_predictions": "The heldout ids of every held-out run at each predicted registry coordinate.",
    "fits_reliability": NO_IDS,
    "fits_learning_curves": NO_IDS,
    "fits_proposal_predictions": "The validation_3e18 ids of every run of each predicted proposal's mixture.",
    "fits_path_predictions": (
        "The table has no observation ids; start_mixture_id, end_mixture_id and midpoint_mixture_id name the mixtures "
        "of each path's validation_3e18 runs."
    ),
    "fits_olmix_task_laws": NO_IDS,
    "fits_surrogate_benchmark": NO_IDS,
    "fits_harm_curve_selection": (
        "The table has no observation ids; selected_exposure_id names each selected mixture by the exposure_id of its "
        "frozen runs of the row's swarm in heldout."
    ),
    "fits_model_predictions": (
        "A swarm run's id is its swarm_qwen3_360m_1p6b id; a held-out row has none and names its mixture by the "
        "exposure_id of its frozen Qwen3 360M/1.6B runs in heldout."
    ),
    "large_scale": NO_IDS,
    "run_sets": "The ids of the run tables.",
}
NOTES = {
    "swarm_qwen3_360m_1p6b": [
        "The ten proportional repeats (design_kind repeat, fit_inclusion false) pair their OlmoBaseEval Easy and "
        "Uncheatable components by run letter: one source indexes the runs by letter, the other by run name, and the "
        "noise panel's pooled Uncheatable BPB of each letter confirms the pairing.",
        "The ten proportional repeats are also rows of the ladder's 3e18 rung.",
    ],
    "swarm_llama_160m_1p2b": [
        "The 39 single-bucket deletions (design_kind deletion) are fit rows here and frozen held-out runs in heldout, "
        "under the same observation ids; pool the two tables by observation_id.",
        "The records this release was built from hold no launch manifest of the deletions, so their seeds are null.",
    ],
    "swarm_llama_200m_6b": [
        "The proportional fit row (run_label baseline_proportional) keeps its own run's values. The parity panel "
        "behind the swarm's fits, and the July packet copied from it, replaced them by the mean of 11 proportional "
        "runs: the ten repeats here and the two-phase swarm's proportional run, which this release omits.",
        "The stratified baseline is a two-phase swarm run whose launch left no manifest among the records this "
        "release was built from, so its seeds are null.",
    ],
    "heldout": [
        "The 39 Llama 160M single-bucket deletions are also fit rows of swarm_llama_160m_1p2b, and 117 Qwen3 runs "
        "(the 116 expanded-cohort validation runs and the UniMax-8 seed-0 run) are also rows of validation_3e18; each "
        "such run has one observation id and equal BPB, weights, pool fractions and seeds in both tables (labels may "
        "differ).",
        "Ten frozen archive runs, in four exposure groups, are deterministic re-trainings: their aggregates are "
        "bit-identical within each group.",
        "649 of the 937 runs (459 Qwen3, 134 Llama 200M and 56 Llama 160M runs) have all 58 per-task values.",
        "One archived Llama 160M run, which the registry scores by its pooled Uncheatable aggregate only, takes its "
        "seven Uncheatable components and its data seed from its W&B run summary and config; it logged no OlmoBaseEval "
        "Easy metrics, so those values are null.",
        "The 134 Llama 200M runs of the registry take their W&B run ids and seeds from W&B, read on 2026-10-15, as the "
        "registry records neither. The 17 of them that the registry records without Uncheatable values take their "
        "seven Uncheatable components from their W&B run summaries.",
        "Four Qwen3 runs, which the registry scores by their pooled Uncheatable aggregate only and whose W&B logging "
        "stopped at step 2000 or 1000, take their seven Uncheatable components from the final evaluation that each run "
        "saved at step 3006; their bpb__uncheatable lies within 4.9e-8 of the recorded aggregate.",
        "The scale_transfer cohort holds eight runs that train the four Uncheatable proposals of validation_3e18 "
        "(MARINER's, Olmix's at cap 4 and KL 0.05, and tuned and released RegMix's) at both Llama settings, with the "
        "same weights in both phases. proposal_method is each proposal's validation_3e18 variant, and mixture_id "
        "equals that proposal's validation_3e18 rows'. The runs have Uncheatable values only, and their launch records "
        "no trainer seed.",
        "proposal_objective uses the public objective names: none for the UniMax-8 baseline (epoch cap 8, as in "
        "validation_3e18), uncheatable_and_obe_easy for designs built for both objectives, and other where the "
        "registry's run names name no objective; the registry's Llama runs leave it null.",
    ],
    "validation_3e18": [
        "UniMax-8 trainer seeds 1 and 2 carry recorded aggregates only; their per-task values are not among the "
        "records this release was built from.",
        "117 runs are also rows of heldout, and the ladder's 3e18 rung copies 15: trainer seeds 0 to 2 of MARINER's "
        "and of the matched Olmix proposals for each objective, and the UniMax-8 repeats.",
    ],
    "ladder": [
        "The 3e18 rung copies 15 validation_3e18 rows and the ten proportional repeats of swarm_qwen3_360m_1p6b "
        "under their observation ids, and adds the June proportional run, which no other table holds; the scaling "
        "figure averages these runs at 3e18.",
        "UniMax-8 trainer seeds 1 and 2 at 3e18 carry recorded aggregates only. The proportional and UniMax-8 runs "
        "at 2e19 and 3e20 have Uncheatable components only: their Uncheatable aggregate is recomputed and their "
        "OlmoBaseEval Easy mean is the recorded one (components_available false).",
    ],
    "ladder_unimax_cap_sweep": [
        "The UniMax cap sweep's runs at caps 1, 4 and 12, at the 3e18 rung's model size and token count; its cap-8 "
        "and proportional runs are ladder rows. The runs take their seven Uncheatable components from their W&B run "
        "summaries; the data seed in each run's W&B config equals the one its launch recorded.",
    ],
    "starcoder_epoch_matching": [
        "The unmatched proxy's two runs at StarCoder weight 0 are also the weight-0 point of each matched subset's "
        "curve, since a run without StarCoder does not depend on the subset; they appear once, with a null "
        "subset_seed.",
        "The two weight-0 runs of trainer seed 20260910 are also FineMath's weight-0 rows of domain_sweeps under the "
        "same observation ids. Its paloma_bpb, from a later evaluation of the same final checkpoints, differs from "
        "programming_languages_bpb by at most 1.3e-6.",
        "Every run, of each arm, drew its Nemotron-CC text from the same pool of 1,777,309 sequences of 2,048 tokens "
        "(web_pool_tokens), so a run's web epochs are (1 - starcoder_weight) x train_tokens / web_pool_tokens.",
    ],
    "starcoder_epoch_matching_grid": [
        "The sweep trained 12 of the design's 21 StarCoder weights; the other nine (0.05, 0.15, 0.2, 0.25, 0.35, 0.45, "
        "0.75, 0.85 and 0.95) have an allocation but no run. The two proxies share one allocation, since they train the "
        "same model for the same steps at the same weights and differ only in the StarCoder pool.",
    ],
    "domain_sweeps": [
        "These models use the TinyLlama tokenizer named in `tokenizer`, not the tokenizer of the tasks table, which "
        "describes the paper's swarms.",
        "FineMath's two weight-0 runs are also rows of starcoder_epoch_matching under the same observation ids. Their "
        "paloma_bpb here, from a later evaluation of the same final checkpoints, differs from that table's "
        "programming_languages_bpb by at most 1.3e-6.",
    ],
    "fits_task_parameters": [
        "The qwen3_360m_1p6b rows are the paper's reference fit; the llama_160m_1p2b and llama_200m_6b rows refit "
        "MARINER with mixture-selection on those swarms' fit rows, with anchors from each swarm's ten proportional "
        "repeats and the reference fit's inner-fold rule.",
    ],
    "fits_swarm_predictions": [
        "In-sample fitted values of the reference fit, which trained on these runs. fits_model_predictions holds five "
        "models' out-of-fold predictions of the two objectives; fits_learning_curves and fits_reliability hold "
        "out-of-fold metrics.",
    ],
    "fits_learning_curves": [
        "The out-of-fold predictions behind these metrics are not exported.",
        "The sedova_oof study fits Sedova et al.'s law with per-bucket parameters (model sedova, as in "
        "fits_surrogate_benchmark) on the subsets and folds of the mariner_regmix_oof study, out of fold only. Its "
        "source averages every column of a fold_mean row over the draw's five folds; this table gives its fold_mean "
        "rows the other studies' form: n is the total over the folds, and calibration_intercept, n_basin and n_failed "
        "are null.",
    ],
    "fits_surrogate_benchmark": [
        "MARINER with another harm curve adds a suffix to MARINER's model name: _log_harm (logarithmic, s(E) - s(0)), "
        "_bounded_exp_harm (1 - exp(-H(E))), _bounded_rational_harm (H(E) / (1 + H(E))), _tied_inflection (the "
        "harm's inflection at four times the benefit's half-saturation epochs), _no_threshold_harm (log(1 + E)^2), "
        "and _repeat_power_1, _repeat_power_1p5 and _repeat_power_2 ((E - 1)_+ to that power, divided by its root "
        "mean square over the fitted runs) and _repeat_power_2_unscaled.",
        "shukor_additive, sedova, infolaw, camel and autoscale are published mixing laws reduced to one model size "
        "and token budget and fitted per task with a Huber loss (delta 0.02 BPB): Shukor et al.'s additive law, "
        "Sedova et al.'s law with per-bucket parameters, InfoLaw with a free information density per bucket, CAMEL "
        "with three latent domains, and AutoScale's per-domain law.",
        "The harm-curve and mixing-law rows come from screens that score the same runs in the same folds as the "
        "other rows; each harm-curve screen's refit of MARINER reproduces MARINER's row within 1e-12.",
    ],
    "fits_harm_curve_selection": [
        "Each full-swarm fit selects the candidate with the lowest predicted objective; regret_bpb is the selected "
        "mixture's measured BPB minus the lowest measured BPB among the swarm's candidates, whose number is "
        "candidates.",
        "A candidate is a frozen held-out mixture of the swarm with every component of the objective in the held-out "
        "registry that the selection read. That registry lacks the Uncheatable components that heldout takes from W&B "
        "summaries and final evaluation files, so the Uncheatable candidates leave out 4 Qwen3 360M/1.6B, 17 Llama "
        "200M/6B and 1 Llama 160M/1.2B frozen mixtures that heldout holds complete.",
        "A mixture's measured BPB is the mean over its runs of the objective computed from components with the "
        "swarm's own weights. On the two Llama swarms these weight the Uncheatable corpora by the archived swarms' "
        "byte shares, so a measured Uncheatable value there differs from the mean of heldout's bpb__uncheatable by up "
        "to 1e-4; every other measured value equals heldout's mean.",
    ],
    "fits_model_predictions": [
        "In-sample predictions come from each model's fit to the whole swarm and out-of-fold predictions from five "
        "mixture-blocked folds of one fold assignment (fold), at the swarm's 279 fit runs other than the proportional "
        "anchor, which every fit includes and no set scores. Held-out predictions come from the whole-swarm fit, at "
        "the mixtures of the frozen held-out set measured on each objective.",
        "A swarm run's measured_bpb equals its bpb__<objective> in swarm_qwen3_360m_1p6b within 1.2e-15. A held-out "
        "mixture's is the mean over its frozen runs, which every set scores once: it equals the mean of heldout's "
        "bpb__<objective> over the runs of that exposure_id within 1.6e-7, since the held-out registry averages each "
        "run's recorded Uncheatable aggregate.",
        "The below-swarm set holds the held-out mixtures whose measured_bpb is lower than the lowest of the swarm's "
        "out-of-fold rows. The figures' grey bands are plus and minus 0.000804 BPB on Uncheatable and 0.00458 on "
        "OlmoBaseEval Easy: the root mean square of 25 standard deviations, those of the runs of each of the 24 "
        "frozen held-out mixtures trained more than once and that of the ten proportional repeats.",
        "The out-of-fold predictions reproduce fits_surrogate_benchmark's RMSE within 1e-7 (it scores each run's "
        "recorded Uncheatable aggregate) and its Spearman correlation within 1e-12, or 2e-4 for the two RegMix "
        "models, whose many tied tree predictions reorder when their aggregates change by one ulp.",
    ],
    "large_scale": [
        "The three anchors of the forecast in marin-community/marin#6044, each trained on the 67B run's optimized "
        "two-phase mixture and on proportional mixing in the 67B run's recipe, and the 67B run's final checkpoint. "
        "target_bpb is the mean of HumanEval (10-shot) and GSM8K (5-shot) BPB on the tasks' reference solutions.",
        "Parameter counts and tokens are those of the forecast's record, rounded to three significant digits. An "
        "anchor's train_tokens and compute_flops scale the record's values at its 80% checkpoint by its final step "
        "over that step; the 67B run's scale 1.19e23 FLOPs at 8.02T tokens to its 9.97T tokens.",
        "Both arms' laws, law_e + law_a * compute_flops ** -law_alpha, share the floor law_e, set so that the "
        "optimized law passes through the 67B run's target_bpb; law_a and law_alpha are least squares on "
        "log(target_bpb - law_e) over each arm's three anchors. On optimized rows, proportional_compute_to_match is "
        "the compute at which the proportional law reaches the row's target_bpb, and multiplier is that compute over "
        "compute_flops.",
    ],
    "fits_path_predictions": [
        "A path's mixture at position s is (1 - s) times its start mixture's weights plus s times its end mixture's. "
        "Olmix's proposals have a fourth validation_3e18 run, olmix_cap_kl_sweep's retraining of the same mixture; "
        "Figure 24 draws the three matched_olmix runs at each Olmix endpoint.",
    ],
}
RELEASE_NOTES = [
    "observation_id is a training run's W&B run id in the public project marin-community/marin, whose logs are at "
    "wandb.ai/marin-community/marin/runs/<observation_id>. Where a run's W&B logging stopped before training ended, "
    "the tables hold the final evaluation the run saved. One training run has one id in every table that holds it, "
    "and run_sets lists its memberships, so pool tables by observation_id.",
    "mixture_id hashes a row's weights rounded to 1e-9; exposure_id hashes its weights, pool fractions and the "
    "partition revision.",
    "bpb__uncheatable (the seven Uncheatable corpora weighted by the tasks table's aggregate_weight, the paper's fixed "
    "byte shares) and bpb__obe_easy (the mean of the 51 OlmoBaseEval Easy tasks) are computed from a run's components "
    "whenever it has all of that objective's components, and otherwise are the aggregate its source recorded under "
    "the same weights, or null where the source recorded none under those weights.",
    "figures_tables.csv lists the paper's 31 figures and 22 tables, the file name of each figure in the paper's "
    "source, and the configs each one reads: deferred marks two-phase data this release omits, and constant marks "
    "configuration constants typed into the paper.",
]


def config_of(table: str) -> str:
    for config in SHARED_FOLDERS:
        if table == config or table.startswith(f"{config}_"):
            return config
    return table


def table_format(table: str) -> str:
    return "parquet" if table.startswith("fits_") or table in PARQUET_TABLES else "csv"


def build_tables(ctx: context.ExportContext) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Every release table under its public names, and the aliases of the values `public_names.publish` renamed.

    Each exporter runs once, and `fits` reuses the held-out and validation tables; `run_sets` follows the renames.
    """
    tables: dict[str, pd.DataFrame] = {}
    for exporter in (partition_tasks, swarm_qwen3, swarm_llama, heldout, validation):
        _add(tables, exporter.export(ctx))
    ladder_tables = ladder.export(ctx)
    ladder_tables["ladder"] = ladder.with_3e18_rows(
        ladder_tables["ladder"], tables["validation_3e18"], tables["swarm_qwen3_360m_1p6b"]
    )
    _add(tables, ladder_tables)
    _add(tables, starcoder.export())
    _add(tables, domain_sweeps.export())
    _add(tables, fits.export(ctx, heldout_table=tables["heldout"], validation_table=tables["validation_3e18"]))
    _add(tables, large_scale.export())
    tables, aliases = public_names.publish(tables)
    _add(tables, {"run_sets": checks.run_sets(tables)})
    return tables, aliases


def _add(tables: dict[str, pd.DataFrame], exported: dict[str, pd.DataFrame]) -> None:
    clash = sorted(tables.keys() & exported.keys())
    if clash:
        raise ValueError(f"two exporters write {clash}")
    tables.update(exported)


def _sources(table: str) -> list[Path]:
    exporter = EXPORTER.get(config_of(table))
    return sorted(exporter.required_sources()) if exporter else []


def _notes(table: str, df: pd.DataFrame) -> list[str]:
    notes = list(NOTES.get(table, []))
    if "components_available" in df:
        notes.append(_aggregate_counts(df))
    return notes


def _aggregate_counts(df: pd.DataFrame) -> str:
    """How many rows of a run table compute each aggregate from their components, take it from their source's record,
    or leave it null."""
    counts = []
    for objective, weights in naming.task_weights().items():
        computed = df[[f"bpb__{t}" for t in weights]].notna().all(axis=1)
        present = df[f"bpb__{objective}"].notna()
        counts.append(
            f"bpb__{objective} is computed from components in {computed.sum()} rows, recorded in "
            f"{(present & ~computed).sum()} and null in {(~present).sum()}"
        )
    return f"Aggregates: {'; '.join(counts)}."


def _write_table(df: pd.DataFrame, path: Path, form: str) -> None:
    if form == "parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)  # pandas' default float repr round-trips every value exactly


def _commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=paths.REPO, check=True
    ).stdout.strip()


def _require_private_outside(out: Path, private_dir: Path) -> None:
    """SOURCES.json, which holds absolute local paths, must never land in the build, which is uploaded."""
    if private_dir.resolve().is_relative_to(out.resolve()):
        raise ValueError(f"the private directory {private_dir} is inside the build {out}")


def _write_figures_index(path: Path) -> None:
    index = pd.read_csv(FIGURES_TABLES, dtype=str, keep_default_na=False)
    index[FIGURES_INDEX_COLUMNS].to_csv(path, index=False, lineterminator="\n")


def write(tables: dict[str, pd.DataFrame], out: Path, private_dir: Path) -> dict:
    """Write the build under `out` and SOURCES.json under `private_dir`; return the manifest.

    The data folder is replaced only when a previous build's MANIFEST.json sits beside it, so the export never
    deletes a folder it did not write.
    """
    _require_private_outside(out, private_dir)
    undocumented = sorted(set(tables) - set(KEYING))
    if undocumented:
        raise ValueError(f"tables without a keying sentence: {undocumented}")
    data = out / "data"
    if data.exists():
        if not (out / MANIFEST).exists():
            raise ValueError(f"{data} has no {MANIFEST} beside it, so the export did not write it; not replacing it")
        shutil.rmtree(data)
    out.mkdir(parents=True, exist_ok=True)
    commit, built_at = _commit(), datetime.now(UTC).isoformat(timespec="seconds")
    manifest = {
        "commit": commit,
        "built_at": built_at,
        "notes": RELEASE_NOTES,
        "tables": [],
    }
    private = {
        "commit": commit,
        "built_at": built_at,
        "context": [str(p) for p in context.required_sources()],
        "tables": {},
    }
    for name, df in tables.items():
        config, form = config_of(name), table_format(name)
        path = data / config / f"{name}.{form}"
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_table(df, path, form)
        sources = _sources(name)
        manifest["tables"].append(
            {
                "config": config,
                "table": name,
                "path": path.relative_to(out).as_posix(),
                "format": form,
                "rows": len(df),
                "columns": [str(c) for c in df.columns],
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "keying": KEYING[name],
                "notes": _notes(name, df),
            }
        )
        private["tables"][name] = [str(p) for p in sources]
    _write_figures_index(out / FIGURES_TABLES.name)
    manifest["consistency_problems"] = checks.consistency(tables)
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    private_dir.mkdir(parents=True, exist_ok=True)
    (private_dir / SOURCES).write_text(json.dumps(private, indent=1) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=paths.BUILD)
    parser.add_argument("--private-dir", type=Path, default=paths.PRIVATE)
    parser.add_argument(
        "--aliases", type=Path, default=public_names.ALIASES, help="the internal record of the renamed values"
    )
    args = parser.parse_args(argv)
    _require_private_outside(args.out, args.private_dir)  # before the export runs
    tables, aliases = build_tables(context.build())
    manifest = write(tables, args.out, args.private_dir)
    public_names.write_aliases(aliases, args.aliases)
    problems = manifest["consistency_problems"]
    total = sum(t["bytes"] for t in manifest["tables"])
    print(f"wrote {len(manifest['tables'])} tables ({total / 1e6:.1f} MB) to {args.out}; {len(problems)} problems")
    if problems:
        raise SystemExit("\n".join(problems[:50]))


if __name__ == "__main__":
    main()
