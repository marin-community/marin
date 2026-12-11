# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Derived tables: MARINER's fitted parameters and predictions, reliability, learning curves, proposal predictions.

The orchestrator writes every table as Parquet. Runs are referenced by observation id, keyed as the run tables key the
same runs; tasks by the paper's task ids (`naming.task_public`); objectives as `obe_easy` (OlmoBaseEval Easy) and
`uncheatable`, and the subsets some proposals optimized as `obe_easy_qa15`, `obe_easy_snr5`, `uncheatable_worsened`, ...

- `fits_task_parameters`: MARINER's fits to the three swarms, one row per swarm, objective and task, with parameters
  named by the paper's symbols: benefit rate `rho` and Weibull power `kappa`, harm threshold `tau`, ridge weight
  `gamma`, floor multiplier `nu`, floor `phi`, then the inner cross-validated RMSE and the rule behind its inner folds
  (`inner_folds`). mixture-selection names them `rate`, `power`, `threshold`, `ridge`, `kappa` and `floor`. The Qwen3
  360M/1.6B rows are the reference fit (mixture-selection's `reference_task_fits.csv`), whose fold table holds the
  folds that rule recomputes; no source holds fits to the archived swarms, so `regenerate_mixture_selection_data.py`
  refits them with mixture-selection on each swarm's fit rows, with anchors from its ten proportional repeats, and
  commits them as `archived_swarm_fits.csv`.
- `fits_swarm_predictions`: the reference fit's per-task predictions at the swarm's 280 fit mixtures. The fit trained on
  these runs, so these are in-sample fitted values, not out-of-fold predictions: mixture-selection's self-test compares
  them with `fit.predict_tasks(swarm.weights)` of the full fit. The bundle names each run by its training run name
  without the hash; `swarm_qwen3.observation_ids` gives the run's W&B run id. `fits_model_predictions` holds five
  models' out-of-fold predictions of the two objectives.
- `fits_heldout_predictions`: the reference fit's per-task predictions at the held-out mixtures of mixture-selection's
  bank (247 OlmoBaseEval Easy and 408 Uncheatable mixtures of the Qwen3 held-out registry), which are the MARINER
  predictions of the held-out analysis figures. The bank keys each prediction by registry coordinate (one exposure);
  every held-out run at that coordinate carries it, keyed by `heldout.observation_ids`.
- `fits_reliability`: per-task signal-to-noise ratios and the out-of-fold fit quality of MARINER, Olmix and tuned RegMix
  over ten fold assignments of the 279 scored swarm mixtures (`table9_reliability_mariner_20260908`, the source of the
  appendix's SNR and fit tables). `source_table` names the block: OlmoBaseEval Easy components, its collapsed tasks, or
  the Uncheatable corpora; aggregate rows and collapsed tasks have no `task_id`.
- `fits_learning_curves`: the per-draw metrics of every surrogate at every swarm size from four learning-curve studies
  (`study`), with `target` as the objective and per-task strata as task ids. A selection from the held-out bank names
  the selected mixture by `selected_exposure_id`, the `heldout` table's exposure id of that registry coordinate. The
  fourth study, `sedova_oof`, fits Sedova et al.'s law extended to every bucket (`sedova`) on the main study's subsets
  and folds, out of fold only. Its source averages every column of a `fold_mean` row over the draw's five folds; the
  export writes those rows as the other studies do (FOLD_MEAN_NULL), with `n` the folds' total.
- `fits_proposal_predictions`: the predictions that the validation launches' folders record for trained proposals, at
  the trained (runtime-rounded) mixtures: the proposing model's own (`own_prediction`) and, where a folder compares
  models, every other model's. A prediction belongs to its proposal's mixture, so every `validation_3e18` run of that
  mixture carries it, under that table's observation id, launch and variant. `predictor` names models as the learning
  curves do (`mariner`, `olmix`, `quadratic`, `spline`, `regmix` for the tuned LightGBM trees, `regmix_official` for the
  released recipe and `regmix_official_components` for its per-component diagnostic, `krr`, `mariner_cvx`,
  `mariner_add`, `mariner_pbt`, `mariner_mk1`); MARINER's development variants keep their registry names. The
  epoch-cap and KL sweep recorded Olmix's predictions at continuous optima only, and no folder records predictions for
  the native Olmix proposals, the QA-subset proposals (relative to MARINER only), the best swarm run or UniMax-8; those
  runs have no rows. Figure 7's inputs (CROSS_PREDICTIONS) hold all 32 predictions among four models and their
  proposals, MARINER's, the matched Olmix policy's, the spline's and tuned RegMix's, on both objectives, from the
  full-swarm fits that the path-midpoint launch froze. They add the 12 that no launch recorded: Olmix's predictions of
  the other three proposals and the other three models' predictions of Olmix's. The other 20 agree with the launches'
  within 5e-15.
- `fits_path_predictions`: the curves of Figure 20. On each objective, a path joins MARINER's proposal to one of five
  baselines' proposals (`path`: `olmix`, `quadratic`, `spline`, `regmix`, `krr`) through the mixtures w(s) = (1 - s)
  w_MARINER + s w_baseline at 61 positions s from 0 to 1, and carries MARINER's and that baseline's predictions at each
  (PATHS; the midpoint launch's frozen fits reproduce all 1,220 within 2.2e-16). `start_mixture_id` and
  `end_mixture_id` name the two proposals' mixtures and `midpoint_mixture_id` the sampler-rounded 50% blend that the
  midpoint launch trained, all three as `validation_3e18` names them (PATH_MIXTURES). The predictions at the endpoints
  equal `fits_proposal_predictions`' and those at s = 0.5 the midpoint launch's frozen predictions at the exact blend,
  within AGREEMENT.
- `fits_olmix_task_laws`: the matched Olmix baseline's per-task log-linear laws on the Qwen3 swarm, one row per
  objective and task: BPB(w) = exp(log_c) + exp(sum over buckets b of coef__b * w_b), fitted to the 280 fit runs with
  a Huber loss (delta 0.01; `huber_loss` is the fit's loss) (`delphi_matched_olmix_3e18_20260908/laws_*.json`). The
  matched Olmix proposals minimized their aggregate under the `tasks` objective weights, and the held-out analysis
  evaluates single laws at held-out mixtures for Olmix's per-task predictions. The JSON lists coefficients in the
  folder's bucket order, which its `solutions.csv` records.
- `fits_surrogate_benchmark`: the out-of-fold comparison of appendix table tab:a-ablations-full on all three swarms: per
  model, swarm and objective, the RMSE, MAE, Spearman correlation, calibration, selection regret and basin metrics over
  five mixture-blocked folds of one fold assignment, which score every fit row but the proportional anchor. `model`
  keeps the observatory's registry name: MARINER is `weibull_softplus_unscaled@kappa_floor_link_flat15_nocap` and its
  variants add a suffix (`_raw_epoch_hinge` is the fully convex objective, `_kappa1` the exponential benefit,
  `_repeat_benefit` the benefit shifted by one epoch); the additive form is `weibull_softplus_unscaled`; `_exposure`
  models read materialized epochs; `lightgbm_regmix` is tuned RegMix. Each model comes from the observatory run that
  the paper's table reports (SURROGATE_BENCHMARK). The table's harm-curve and published-law rows come from three screens
  that score the same rows in the same folds through the observatory's certify protocol (SCREENS): two of them refit
  MARINER as a control, which must reproduce its benchmark row. Their models take public names in
  `public_names.MODELS`: MARINER with another harm curve adds a suffix to MARINER's name, and the five published mixing
  laws, each reduced to one model size and token budget, are `shukor_additive`, `sedova` (per-bucket parameters, as in
  `fits_learning_curves`), `infolaw` (a free information density per bucket), `camel` (three latent domains) and
  `autoscale` (the per-domain law).
- `fits_harm_curve_selection`: the paper's tab:a-harm-screen, the selections of MARINER's and seven harm curves'
  full-swarm fits on each swarm's frozen held-out set (HARM_SELECTION): each fit picks the candidate mixture with the
  lowest predicted objective, and `regret_bpb` is its measured BPB minus the candidates' lowest. A candidate is a frozen
  held-out mixture with every component of the objective in the registry that the screen read; `selected_exposure_id`
  is the selected mixture's exposure id in `heldout`. Measured BPB is a mixture's mean over its runs of the objective
  computed from components with the swarm's panel weights: the Llama swarms' panels weight the Uncheatable corpora by
  the archived swarms' legacy byte shares, so their Uncheatable values differ from `heldout`'s fixed-share means by up to
  LEGACY_SHARE_GAP; every other value equals `heldout`'s mean. The registry lacks the components that this release took
  from W&B summaries and final evaluation files (`heldout`), so the candidates leave out four Qwen3, 17 Llama 200M and
  one Llama 160M frozen mixtures that `heldout` holds complete for Uncheatable.
- `fits_model_predictions`: the predicted and measured objective of figures fig:fit-quality and fig:a-fit-insample and
  table tab:a-fit-quality (`plot_fit_quality_scatter_20261209.py`) on the Qwen3 swarm, for MARINER, Olmix, tuned and
  released RegMix and the natural cubic spline (PREDICTION_MODELS, under their benchmark names): in-sample predictions
  of each model's fit to the whole swarm and out-of-fold predictions (the observatory's five mixture-blocked folds,
  whose `fold` the rows give) at the 279 fit runs other than the proportional anchor, which every fit includes and no
  set scores, and the whole-swarm fit's predictions at the frozen held-out set's mixtures (425 Uncheatable, 264
  OlmoBaseEval Easy). Swarm rows name their run by `observation_id`; a held-out row names its mixture by `exposure_id`,
  and its measured BPB is the registry's mean over the mixture's frozen runs, which every figure and the table score
  once. Predictions aggregate the components' predictions with the objective's weights, in the script's order. The
  whole-swarm fits are the script's refits, stored as per-component shards, except the spline's, which is the September
  observatory run's (the script refits only the other four). The rows reproduce the script's table (FIT_QUALITY_TABLE),
  and their out-of-fold predictions reproduce `fits_surrogate_benchmark`'s RMSE and Spearman correlation.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.domain_phase_mix.release import keys, naming, paths, tables
from experiments.domain_phase_mix.release.configs import heldout, swarm_qwen3, validation
from experiments.domain_phase_mix.release.context import ExportContext
from experiments.domain_phase_mix.release.regenerate_mixture_selection_data import (
    ARCHIVED_FITS,
    INNER_FOLDS,
    TASK_PARAMETERS,
)

SWARM = "qwen3_360m_1p6b"
# mixture-selection's parameter names -> the paper's symbols. Its `kappa` is the floor multiplier nu; the paper's kappa
# is its Weibull `power`.
PAPER_SYMBOLS = {"rate": "rho", "power": "kappa", "threshold": "tau", "ridge": "gamma", "kappa": "nu", "floor": "phi"}
PANEL = {swarm: panel for panel, swarm in heldout.SWARM.items()}[SWARM]  # the held-out registry's name of the swarm
MIXSEL_OBJECTIVES = ("table9", "uncheatable")  # mixture-selection's names, which name its files
DATA = paths.MIXSEL / "data"
TASK_FITS = DATA / "reference_task_fits.csv"
SWARM_RUNS = DATA / "swarm_weights.csv"
SWARM_PREDICTIONS = "reference_swarm_predictions"
BANK_PREDICTIONS = "reference_bank_predictions"
BANK = "heldout_bank"
RELIABILITY = paths.RO / "table9_reliability_mariner_20260908"
# Source table -> spelling of the metric its `component` column names (the collapsed-task table has no components).
RELIABILITY_TABLES = {
    "snr_fit_components_delphi": "table9/{}/bpb",
    "snr_fit_tasks_delphi": None,
    "snr_fit_uncheatable_delphi": "eval/uncheatable_eval/{}/bpb",
}
LEARNING_CURVES = {
    "mariner_regmix_oof": paths.RO / "learning_curve_mariner_delphi_3e18_20260908/regmix_oof_20260924/metrics_long.csv",
    "pbt": paths.RO / "learning_curve_pbt_delphi_3e18_20260929/metrics_long.csv",
    "extra": paths.RO / "learning_curve_extra_delphi_3e18_20261006/metrics_long.csv",
    "sedova_oof": paths.RO / "learning_curve_mariner_delphi_3e18_20260908/sedova_oof_jit_20261210/metrics_long.csv",
}
COMPONENT_MEAN = "component_mean"  # the per-task evaluation's stratum that averages the tasks
# The study whose `fold_mean` rows average every column over the draw's folds. The other studies'
# (`learning_curve_metrics_20260905`) give `n` the folds' total and leave these columns null.
FOLD_MEAN_AVERAGED = "sedova_oof"
FOLD_MEAN_NULL = ("calibration_intercept", "n_basin", "n_failed")
DRAW = ["target", "model", "k", "draw"]

# Proposal predictions. Runtime materializations record the proposing surrogate's prediction at each trained policy.
MATERIALIZATIONS = [
    paths.RO / f"{folder}/runtime_materialization/candidate_mapping.csv"
    for folder in (
        "delphi_link_validation_3e18_20260906",
        "delphi_link_hub_validation_3e18_20260906",
        "delphi_coupling_validation_3e18_20260906",
        "delphi_kappa_floor_validation_3e18_20260907",
        "delphi_kappa_floor_validation_kl05_3e18_20260907",
        "delphi_kappa_floor_flat15_validation_3e18_20260907",
        "delphi_corrected_screen_20260908/materialized_flat15_nocap",  # the frozen procedure's candidates
    )
]
MARINER_SURROGATE = "weibull_softplus_unscaled@kappa_floor_link_flat15_nocap"  # the frozen procedure
COUPLED_POLICY = r"(?P<model>wspu_coupled)_(?:uncheatable|table9)_cap\d+_(?P<kappa>kappa[0-9p]+)_kl0"
# Folders comparing proposals: cross_predictions_<objective>.csv holds every model's (column) prediction of every
# model's proposal (row); the candidate ids name each proposal's model.
COMPARISONS = [
    paths.RO / "delphi_comparator_proposals_3e18_20260909",
    paths.RO / "delphi_convex_additive_proposals_3e18_20260914",
    paths.RO / "delphi_per_bucket_threshold_proposals_3e18_20260924",
]
COMPARISON_FILES = ("candidate_weights.csv", "cross_predictions_uncheatable.csv", "cross_predictions_table9.csv")
COMPARISON_CANDIDATE = r"cmp_(?P<objective>u|t9)_(?P<code>[a-z0-9]+)_cap\d+"
MODEL_CODES = {
    "mariner": "mariner",
    "quad": "quadratic",
    "spline": "spline",
    "lgbm": "regmix",  # LightGBM tuned as RegMix
    "krr": "krr",  # Hellinger kernel ridge
    "olmix": "olmix",
    "mk1": "mariner_mk1",  # MARINER with Weibull power 1 (an exponential benefit)
    "cvx": "mariner_cvx",  # fully convex objective
    "add": "mariner_add",  # additive response
    "pbt": "mariner_pbt",  # per-bucket thresholds
}
# The frozen MARINER proposals, which the comparisons call `mariner` (their own predictions agree with the frozen
# materialization's, which checks the pairing).
FROZEN_MARINER = {"uncheatable": "lwspu_u_snc_cap06", "table9": "lwspu_t9_snc_cap08"}
KL_ABLATION = paths.RO / "delphi_kl_ablation_3e18_20260908"
KL_FILES = ("policy_summary.csv", "kl_ablation_summary.csv")
MATCHED_OLMIX_DIR = paths.RO / "delphi_matched_olmix_3e18_20260908"
MATCHED_OLMIX = MATCHED_OLMIX_DIR / "summary.json"
OLMIX_LAWS = [MATCHED_OLMIX_DIR / f"laws_{name}.json" for name in MIXSEL_OBJECTIVES]
OLMIX_SOLUTIONS = MATCHED_OLMIX_DIR / "solutions.csv"  # bucket order of the laws' coefficients
OLMIX_LAW_FIELDS = {"component", "log_c", "coefficients", "huber_loss"}
OLMIX_SUBSET = paths.RO / "delphi_olmix_subset_optima_3e18_20260929/summary.json"
REGMIX_ARGMIN = paths.RO / "regmix_tuned_argmin_3e18_20260930/summary.json"
SNR_SUBSET = paths.RO / "delphi_table9_snr_subset_3e18_20260928/subset_validation.csv"
MIDPOINTS = paths.RO / "delphi_path_midpoints_3e18_20260912/prediction_freeze/midpoint_predictions.csv"
# Figure 20's path predictions (`plot_comparator_proposal_diagnostics_20260909.py` wrote them), and the midpoint launch's
# record of each path's endpoint weights (`mariner_weight`, `baseline_weight`) and trained midpoint (`runtime_weight`).
PATHS = paths.RO / "delphi_path_midpoints_3e18_20260912/figure10_path_reference.csv"
PATH_MIXTURES = paths.RO / "delphi_path_midpoints_3e18_20260912/exact_midpoints.csv"
PATH_POSITIONS = np.linspace(0.0, 1.0, 61)  # 0.5 among them exactly
PATH_ROLES = {"start": "mariner_weight", "end": "baseline_weight", "midpoint": "runtime_weight"}
# Figure 7's inputs: each of four models' predictions of each one's trained proposal on both objectives, from the
# full-swarm fits that the midpoint launch froze, and the proposals' measured runs, which name each proposal's candidate
# (collect_proposal_cross_predictions_20261024.py writes both).
CROSS_PREDICTIONS = paths.RO / "proposal_cross_predictions_20261024"
CROSS_PREDICTION_FILES = ("cross_predictions.csv", "measured_runs.csv")
REGMIX_REFERENCE = paths.RO / "regmix_official_rerun_20260913"
REGMIX_REFERENCE_FILES = ("candidate_weights.csv", "cross_predictions.csv")
# The rerun's predictors: the released recipe's objective head and its per-component diagnostic, the tuned trees
# (`prior_only` keeps them and changes only the sampler) and MARINER.
REGMIX_REFERENCE_PREDICTORS = {
    "official_objective": "regmix_official",
    "official_components": "regmix_official_components",
    "prior_only": "regmix",
    "mariner": "mariner",
}
THREE_COMPONENT = paths.RO / "delphi_three_component_optimum_3e18_20260908"
THREE_COMPONENT_FILES = (
    "mixtures_for_prediction.csv",
    "candidate_weights.csv",
    "predictions_uncheatable_worsened.csv",
    "predictions_uncheatable.csv",
)
FACTORIAL = paths.RO / "factorial_vs_mariner_20260928/predicted_vs_measured.csv"
AGREEMENT = 1e-12  # two folders' predictions of one proposal by one model
# The models of appendix table tab:a-ablations-full and the single-phase observatory run whose aggregate metrics the
# table reports for each. Runs of 2026-09-08 and later re-fit MARINER, Olmix, the linear model and the comparators bit
# for bit; earlier runs of the additive response, Olmix and the linear model, and the first two 2026-09-16 runs of the
# convex per-bucket models, report other values.
OBSERVATORY = "single_phase_observatory_{}/aggregate_metrics.csv"
MARINER_VARIANT = MARINER_SURROGATE + "{}"  # MARINER and its variants
SURROGATE_BENCHMARK = {
    MARINER_VARIANT.format(""): "comparators_20260908",
    MARINER_VARIANT.format("_kappa1"): "comparators_20260908",
    MARINER_VARIANT.format("_repeat_benefit"): "repeat_benefit_20261025",
    MARINER_VARIANT.format("_per_bucket_shape"): "shape_sharing_20260908",
    MARINER_VARIANT.format("_per_bucket_threshold"): "per_bucket_partial_20260908",
    MARINER_VARIANT.format("_per_bucket_rate"): "per_bucket_partial_20260908",
    MARINER_VARIANT.format("_per_bucket_power"): "per_bucket_partial_20260908",
    MARINER_VARIANT.format("_fine_threshold"): "fine_threshold_20260908",
    MARINER_VARIANT.format("_signed_head"): "mariner_ablations_20260908",
    "weibull_softplus_unscaled": "mariner_ablations_20260908",
    MARINER_VARIANT.format("_raw_epoch_hinge"): "convex_harm_20260914",
    MARINER_VARIANT.format("_raw_epoch_harm"): "convex_harm_20260914",
    MARINER_VARIANT.format("_raw_epoch_hinge_per_bucket_threshold"): "convex_per_bucket_20260916c",
    MARINER_VARIANT.format("_raw_epoch_hinge_per_bucket_shape"): "convex_per_bucket_20260916c",
    MARINER_VARIANT.format("_no_harm"): "mariner_ablations_20260908",
    MARINER_VARIANT.format("_row_scrambled_harm"): "mariner_ablations_20260908",
    MARINER_VARIANT.format("_weight_coordinate"): "mariner_ablations_20260908",
    MARINER_VARIANT.format("_permuted_inventory"): "mariner_ablations_20260908",
    MARINER_VARIANT.format("_common_inventory"): "mariner_ablations_20260908",
    MARINER_VARIANT.format("_outcome_permutation"): "mariner_ablations_20260908",
    "olmix_loglinear_taskwise": "coordinate_rows_20260908",
    "olmix_loglinear_taskwise_exposure": "coordinate_rows_20260908",
    "linear_weight": "coordinate_rows_20260908",
    "linear_exposure": "coordinate_rows_20260908",
    "quadratic_log_epoch@kappa_floor_link_flat15_nocap": "comparators_20260908",
    "spline_log_epoch@kappa_floor_link_flat15_nocap": "comparators_20260908",
    "hellinger_krr": "comparators_20260908",
    "lightgbm_regmix": "comparators_20260908",
    "lightgbm_regmix_released": "regmix_released_20260926",
}
BENCHMARK_METRICS = [
    "rmse",
    "mae",
    "spearman",
    "calibration_intercept",
    "calibration_slope",
    "regret_at_1",
    "regret_at_top_k",
    "selection_optimism",
    "basin_rmse",
    "basin_spearman",
]
# The screens behind tab:a-ablations-full's harm-curve and published-law rows, each with the models it adds; all three
# score the observatory's certify folds (`screen_mariner_harm_forms_20260917`). The harm-curve screens refit MARINER as a
# control (SCREEN_CONTROLS). `public_names.MODELS` renames every model.
SCREENS = {
    "mariner_harm_screen_20260917/fixed_basis/report_certify": (
        "hs17_log1",
        "hs17_bounded_exp_c1",
        "hs17_bounded_rat_c1",
        "hs17_coupled_c4",
    ),
    "mariner_published_harm_forms_20261208/screen/report_certify": (
        "pf1208_log_quadratic",
        "pf1208_repeat_power_p1",
        "pf1208_repeat_power_p15",
        "pf1208_repeat_power_p2",
        "pf1208_repeat_power_p2_unscaled",
    ),
    "related_work_mixing_laws_20261210/screen/report_certify": (
        "rw1210_shukor_additive",
        "rw1210_sedova_multibucket",
        "rw1210_infolaw_free_density",
        "rw1210_camel_k3",
        "rw1210_autoscale_amplitudes",
    ),
}
SCREEN_CONTROLS = {
    "mariner_harm_screen_20260917/fixed_basis/report_certify": "hs17_mariner",
    "mariner_published_harm_forms_20261208/screen/report_certify": "pf1208_mariner",
}
SCREEN_FILES = ("aggregate_metrics.csv", "aggregate_fold_metrics.csv")
CONTROL_AGREEMENT = 1e-12  # a screen's MARINER control against the benchmark's MARINER row; they differ by 7.6e-15
FOLD = ["panel", "target", "repeat", "fold"]

# tab:a-harm-screen: the selections of MARINER's and seven harm curves' full-swarm fits on each swarm's frozen held-out
# set, by `summarize_harm_curve_frozen_selection_20261208.py`. Measured values use each panel's weights; the Llama
# panels' legacy Uncheatable byte shares move a mixture's Uncheatable value by up to 9.3e-5 from the fixed shares.
HARM_SELECTION = paths.RO / "mariner_published_harm_forms_20261208/frozen_selection.csv"
LEGACY_SHARE_PANELS = ("60m_39bucket", "300m_39bucket")
LEGACY_SHARE_GAP = 1e-4
# Frozen held-out mixtures that `heldout` holds complete for Uncheatable but the screen's registry does not: the four
# Qwen3 runs scored from their final evaluation files, the 17 Llama 200M runs scored from their W&B summaries, and the
# archived Llama 160M run whose components come from its W&B summary.
UNCHEATABLE_COMPLETED = {"delphi_3e18_39bucket": 4, "300m_39bucket": 17, "60m_39bucket": 1}

# fig:fit-quality, fig:a-fit-insample and tab:a-fit-quality (`plot_fit_quality_scatter_20261209.py`). Each model's
# observatory run with its out-of-fold predictions (`component_predictions.csv`), and the folder of the shards of its
# fit to the whole swarm: the script's refits, or the spline's September fit, which tab:a-ablations-full and its trained
# proposals use.
OBSERVATORY_RUN = "single_phase_observatory_{}"
FIT_QUALITY = paths.RO / "fit_quality_scatter_20261209"
FIT_QUALITY_TABLE = FIT_QUALITY / "fit_quality_table.csv"
PREDICTION_MODELS = {
    MARINER_SURROGATE: ("comparators_20260908", FIT_QUALITY),
    "olmix_loglinear_taskwise": ("mariner_ablations_20260908", FIT_QUALITY),
    "lightgbm_regmix": ("regmix_released_20260926", FIT_QUALITY),
    "lightgbm_regmix_released": ("regmix_released_20260926", FIT_QUALITY),
    "spline_log_epoch@kappa_floor_link_flat15_nocap": (
        "comparators_20260908",
        paths.RO / OBSERVATORY_RUN.format("comparators_20260908"),
    ),
}
FIT_QUALITY_LABELS = {  # the script's model names
    MARINER_SURROGATE: "MARINER",
    "olmix_loglinear_taskwise": "Olmix",
    "lightgbm_regmix": "RegMix (tuned)",
    "lightgbm_regmix_released": "RegMix (released)",
    "spline_log_epoch@kappa_floor_link_flat15_nocap": "Natural cubic spline",
}
FIT_QUALITY_SETS = {"in_sample": "In-sample", "oof": "Out of fold", "heldout": "Held-out set"}
BELOW_SWARM = "Below swarm"  # the held-out mixtures measured below the swarm's best fit run
COMPONENT_PREDICTION_COLUMNS = ["model", "panel", "target", "component", "repeat", "fold", "row_index", "run"]
HELDOUT_MEANS = {
    "uncheatable": ("uncheatable_n", "uncheatable_mean_bpb"),
    "table9": ("table9_macro_n", "table9_macro_mean_bpb"),
}
ANCHOR_ROW = 0  # the proportional anchor, which every fit includes and no set scores
# The tree models predict many tied values, so a one-ulp change of an aggregate reorders ties and moves a Spearman
# correlation: the script read the out-of-fold predictions with pandas' default float parser, which misreads some
# 17-digit values by one ulp (released RegMix's out-of-fold Uncheatable correlation moves by 9.8e-5), and the
# observatory summed the 51 OlmoBaseEval Easy components in another order (by up to 1.8e-4). Every other correlation
# agrees within 1e-12.
TIED_MODELS = ("lightgbm_regmix", "lightgbm_regmix_released")
TIE_TOLERANCE = 2e-4
# The benchmark scores the Uncheatable aggregate that each swarm run recorded, the figures the fixed-share sum of its
# components; the two differ by up to 1.6e-7 per run, and the out-of-fold RMSE by up to 8e-9.
BENCHMARK_RMSE_AGREEMENT = 1e-7


def required_sources() -> list[Path]:
    """The files the export reads itself; run on its own, it also runs the `heldout` and `validation` exporters."""
    data = [
        DATA / f"{stem}_{name}.csv" for stem in (SWARM_PREDICTIONS, BANK_PREDICTIONS, BANK) for name in MIXSEL_OBJECTIVES
    ]
    proposals = [
        *MATERIALIZATIONS,
        *(folder / name for folder in COMPARISONS for name in COMPARISON_FILES),
        *(KL_ABLATION / name for name in KL_FILES),
        MATCHED_OLMIX,
        *OLMIX_LAWS,
        OLMIX_SOLUTIONS,
        OLMIX_SUBSET,
        REGMIX_ARGMIN,
        SNR_SUBSET,
        MIDPOINTS,
        PATHS,
        PATH_MIXTURES,
        *(CROSS_PREDICTIONS / name for name in CROSS_PREDICTION_FILES),
        *(REGMIX_REFERENCE / name for name in REGMIX_REFERENCE_FILES),
        *(THREE_COMPONENT / name for name in THREE_COMPONENT_FILES),
        FACTORIAL,
    ]
    predictions = [
        FIT_QUALITY_TABLE,
        heldout.FROZEN / "heldout_coordinates.csv",
        *(paths.RO / OBSERVATORY_RUN.format(run) / "component_predictions.csv" for run, _ in PREDICTION_MODELS.values()),
        *(
            shard
            for model, (_, folder) in PREDICTION_MODELS.items()
            for target in MIXSEL_OBJECTIVES
            for shard in _shards(folder, model, target)
        ),
    ]
    return sorted(
        {
            TASK_FITS,
            ARCHIVED_FITS,
            SWARM_RUNS,
            swarm_qwen3.INVENTORY,
            *data,
            heldout.EXPANDED / "heldout_runs.csv",
            *(RELIABILITY / f"{table}.csv" for table in RELIABILITY_TABLES),
            *LEARNING_CURVES.values(),
            *proposals,
            *(paths.RO / OBSERVATORY.format(run) for run in SURROGATE_BENCHMARK.values()),
            *(paths.RO / folder / name for folder in SCREENS for name in SCREEN_FILES),
            HARM_SELECTION,
            *predictions,
        }
    )


def _shards(folder: Path, model: str, target: str) -> list[Path]:
    """The per-component shards of a model's fit to the whole Qwen3 swarm, in component order (`component_<index>_*`)."""
    return sorted((folder / "heldout_shards" / model / PANEL / target).glob("component_*.npz"))


def _csv(path: Path, **kwargs) -> pd.DataFrame:
    return tables.read_csv(paths.require(path), **kwargs)


def _json(path: Path) -> dict:
    return json.loads(paths.require(path).read_text())


def _task_parameters() -> pd.DataFrame:
    t = _csv(TASK_FITS)
    t["task_id"] = t.component.map(naming.task_public)
    t["objective"] = t.objective.map(naming.objective_public)
    t["swarm"] = SWARM
    t["inner_folds"] = INNER_FOLDS
    archived = _csv(ARCHIVED_FITS, comment="#")
    fits = pd.concat([t[TASK_PARAMETERS], archived[TASK_PARAMETERS]], ignore_index=True)
    return fits.rename(columns=PAPER_SYMBOLS)


def _long_tasks(wide: pd.DataFrame, key: str) -> pd.DataFrame:
    """Per-task predictions with one column per internal metric, as (key, task_id, predicted_bpb) rows.

    Every column but the key must name one of the paper's tasks; `naming.task_public` raises on any other.
    """
    tasks = {column: naming.task_public(column) for column in wide.columns.drop(key)}
    return wide.rename(columns=tasks).melt(id_vars=[key], var_name="task_id", value_name="predicted_bpb")


def _swarm_predictions() -> pd.DataFrame:
    """The reference fit's predictions at the swarm's fit runs, each keyed by its W&B run id."""
    runs = _csv(SWARM_RUNS, usecols=["run"]).run
    ids = swarm_qwen3.observation_ids()
    assert set(runs) <= set(ids.index), "every bundle run needs its W&B run id"
    frames = []
    for name in MIXSEL_OBJECTIVES:
        wide = _csv(DATA / f"{SWARM_PREDICTIONS}_{name}.csv")
        assert wide.run.is_unique and set(wide.run) == set(runs), f"{name}: predictions cover other runs than the swarm"
        long = _long_tasks(wide, key="run")
        long.insert(0, "objective", naming.objective_public(name))
        long.insert(1, "observation_id", long.pop("run").map(ids))
        frames.append(long)
    return pd.concat(frames, ignore_index=True)


def _heldout_runs(heldout_table: pd.DataFrame) -> pd.DataFrame:
    """Panel, coordinate, observation id, exposure id and cohort of each held-out run of the registry; a registry
    coordinate is one exposure."""
    runs = _csv(
        heldout.EXPANDED / "heldout_runs.csv", usecols=["panel", "row_id", "training_wandb_run_id", "coordinate_id"]
    )
    frame = pd.DataFrame(
        {
            "panel": runs.panel,
            "coordinate_id": runs.coordinate_id,
            "observation_id": heldout.observation_ids(runs),
        }
    )
    frame = frame.merge(
        heldout_table[["observation_id", "exposure_id", "cohort"]],
        on="observation_id",
        how="left",
        validate="one_to_one",
    )
    assert frame.exposure_id.notna().all(), "every held-out run of the registry is in the heldout table"
    assert (frame.groupby("coordinate_id").exposure_id.nunique() == 1).all(), "a coordinate spans several exposures"
    return frame


def _heldout_predictions(runs: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for name in MIXSEL_OBJECTIVES:
        run_count = _csv(DATA / f"{BANK}_{name}.csv", usecols=["coordinate_id", "run_count"]).set_index("coordinate_id")
        wide = _csv(DATA / f"{BANK_PREDICTIONS}_{name}.csv")
        assert wide.coordinate_id.is_unique and set(wide.coordinate_id) == set(run_count.index)
        per_run = runs[["coordinate_id", "observation_id"]].merge(
            wide, on="coordinate_id", how="inner", validate="many_to_one"
        )
        counts = per_run.coordinate_id.value_counts().reindex(run_count.index)
        assert (counts == run_count.run_count).all(), f"{name}: the bank counts other runs per mixture than the registry"
        long = _long_tasks(per_run.drop(columns="coordinate_id"), key="observation_id")
        long.insert(0, "objective", naming.objective_public(name))
        frames.append(long)
    return pd.concat(frames, ignore_index=True)


def _reliability() -> pd.DataFrame:
    frames = []
    for table, spelling in RELIABILITY_TABLES.items():
        f = _csv(RELIABILITY / f"{table}.csv")
        if spelling is not None:  # aggregate rows leave `component` empty
            task_id = f.pop("component").map(lambda c, s=spelling: naming.task_public(s.format(c)), na_action="ignore")
            f.insert(0, "task_id", task_id)
        f.insert(0, "source_table", table)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def _learning_curves(exposures: pd.Series) -> pd.DataFrame:
    """`exposures`: the exposure id of each held-out registry coordinate."""
    frames = []
    for study, path in LEARNING_CURVES.items():
        f = _csv(path)
        if study == FOLD_MEAN_AVERAGED:
            f = _fold_totals(f)
        f.insert(0, "study", study)
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df["target"] = df.target.map(naming.objective_public)
    per_task = (df.evaluation == "oof_component") & (df.stratum != COMPONENT_MEAN)
    df.loc[per_task, "stratum"] = df.stratum[per_task].map(naming.task_public)
    unknown = set(df.selected_coordinate_id.dropna()) - set(exposures.index)
    if unknown:
        raise ValueError(f"{len(unknown)} selected mixtures are not held-out registry coordinates")
    df["selected_coordinate_id"] = df.selected_coordinate_id.map(exposures)
    df = df.rename(columns={"selected_coordinate_id": "selected_exposure_id"})
    return df.astype({"n_basin": "Int64", "n_failed": "Int64", "basin_hit": "boolean"})


def _fold_totals(f: pd.DataFrame) -> pd.DataFrame:
    """A study's `fold_mean` rows as the other studies write them: `n` the draw's total over its folds, FOLD_MEAN_NULL
    null. Raises unless each such row averages the draw's fold rows in every column, so only those columns change."""
    folds = f[f.stratum == "fold"].groupby(DRAW)
    means = f.stratum == "fold_mean"
    keys = pd.MultiIndex.from_frame(f.loc[means, DRAW])
    numeric = [c for c in f.columns if c not in (*DRAW, "fold") and pd.api.types.is_numeric_dtype(f[c])]
    averaged = folds[numeric].mean().reindex(keys).to_numpy()
    if not np.allclose(f.loc[means, numeric].to_numpy(), averaged, rtol=0, atol=1e-12, equal_nan=True):
        raise ValueError("a fold_mean row of the study is not the mean of its draw's fold rows")
    out = f.copy()
    out.loc[means, "n"] = folds.n.sum().reindex(keys).to_numpy()
    out.loc[means, list(FOLD_MEAN_NULL)] = np.nan
    if not (out.n == out.n.round()).all():
        raise ValueError("the study counts fractional runs")
    return out.astype({"n": "int64"})


def _surrogate_benchmark() -> pd.DataFrame:
    """Each benchmarked model's out-of-fold metrics on the three swarms, from the observatory run that holds it."""
    frames = []
    for run in sorted(set(SURROGATE_BENCHMARK.values())):
        f = _csv(paths.RO / OBSERVATORY.format(run))
        models = [model for model, source in SURROGATE_BENCHMARK.items() if source == run]
        frames.append(f[f.model.isin(models) & f.panel.isin(heldout.SWARM) & f.target.isin(MIXSEL_OBJECTIVES)])
    table = pd.concat(frames, ignore_index=True)
    if not (table.repeats == 1).all():
        raise ValueError("the benchmark scores one fold assignment")
    table = pd.concat([table, _screen_rows(table[table.model == MARINER_SURROGATE])], ignore_index=True)
    models = len(SURROGATE_BENCHMARK) + sum(len(screened) for screened in SCREENS.values())
    if len(table) != 6 * models or table.duplicated(["model", "panel", "target"]).any():
        raise ValueError("every benchmarked model needs one row per swarm and objective")
    table["swarm"] = table.panel.map(heldout.SWARM)
    table["objective"] = table.target.map(naming.objective_public)
    return table[["model", "swarm", "objective", *BENCHMARK_METRICS]]


def _screen_rows(mariner: pd.DataFrame) -> pd.DataFrame:
    """The screens' models on the three swarms; `mariner` is the benchmark's MARINER rows.

    Raises unless each screen scores one fold assignment, each MARINER control reproduces `mariner` within
    CONTROL_AGREEMENT, and every screen's folds hold the same number of runs, which the controls tie to the benchmark's.
    """
    expected = mariner.set_index(["panel", "target"])[BENCHMARK_METRICS]
    frames, fold_sizes = [], {}
    for folder, models in SCREENS.items():
        metrics, folds = (_csv(paths.RO / folder / name) for name in SCREEN_FILES)
        metrics = metrics[metrics.panel.isin(heldout.SWARM) & metrics.target.isin(MIXSEL_OBJECTIVES)]
        if not (metrics.repeat == 0).all() or not set(models) <= set(metrics.model):
            raise ValueError(f"{folder}: the screen must score its models on one fold assignment")
        if folder in SCREEN_CONTROLS:
            control = metrics[metrics.model == SCREEN_CONTROLS[folder]].set_index(["panel", "target"])
            gap = (control[BENCHMARK_METRICS] - expected.reindex(control.index)).abs().to_numpy()
            if len(control) != len(expected) or not (gap <= CONTROL_AGREEMENT).all():
                raise ValueError(f"{folder}: the MARINER control does not reproduce the benchmark's MARINER")
        sizes = folds[folds.panel.isin(heldout.SWARM)].groupby(FOLD).n
        if sizes.nunique().gt(1).any():
            raise ValueError(f"{folder}: models of one fold score different runs")
        fold_sizes[folder] = sizes.first()
        frames.append(metrics[metrics.model.isin(models)])
    first, *rest = (sizes.to_dict() for sizes in fold_sizes.values())
    if any(sizes != first for sizes in rest):
        raise ValueError("the screens' folds hold different numbers of runs")
    return pd.concat(frames, ignore_index=True)


def _harm_curve_selection(runs: pd.DataFrame, heldout_table: pd.DataFrame) -> pd.DataFrame:
    """tab:a-harm-screen's selections, each selected mixture named by its `heldout` exposure id; `runs` is
    `_heldout_runs`' table.

    Raises unless each regret is the selected mixture's measured BPB minus the best candidate's, each selected mixture is
    a frozen held-out mixture of its swarm whose runs' mean objective in `heldout` is the measured value (within
    LEGACY_SHARE_GAP for the Llama panels' Uncheatable aggregate), and the candidates are the frozen mixtures of the
    swarm that `heldout` holds complete for the objective, less UNCHEATABLE_COMPLETED for Uncheatable.
    """
    selection = _csv(HARM_SELECTION)
    if not (selection.regret == selection.selected_measured - selection.best_measured).all():
        raise ValueError(f"{HARM_SELECTION.name}: a regret is not the selected minus the best measured BPB")
    values = heldout_table.drop(columns=["exposure_id", "cohort"])
    frozen = runs[runs.cohort == "frozen"].merge(values, on="observation_id", how="left", validate="one_to_one")
    exposures = frozen.drop_duplicates("coordinate_id").set_index("coordinate_id")
    unknown = set(selection.selected_id) - set(exposures.index)
    if unknown:
        raise ValueError(f"{HARM_SELECTION.name}: selected mixtures outside the frozen held-out set: {sorted(unknown)}")
    for (panel, target), rows in selection.groupby(["panel", "target"]):
        objective = naming.objective_public(target)
        swarm_runs = frozen[frozen.panel == panel]
        complete = swarm_runs[[f"bpb__{t}" for t in naming.task_weights()[objective]]].notna().all(axis=1)
        means = swarm_runs[complete].groupby("exposure_id")[f"bpb__{objective}"].mean()
        completed = UNCHEATABLE_COMPLETED[panel] if objective == "uncheatable" else 0
        if not (rows.n == len(means) - completed).all():
            raise ValueError(
                f"{panel} {target}: {rows.n.iloc[0]} candidates, not heldout's {len(means)} less {completed}"
            )
        tolerance = LEGACY_SHARE_GAP if panel in LEGACY_SHARE_PANELS and objective == "uncheatable" else 1e-12
        gap = (rows.selected_measured - rows.selected_id.map(exposures.exposure_id).map(means)).abs()
        if not (gap <= tolerance).all():
            raise ValueError(f"{panel} {target}: a selected mixture's measured BPB is not its heldout runs' mean")
    return pd.DataFrame(
        {
            "model": selection.model,
            "swarm": selection.panel.map(heldout.SWARM),
            "objective": selection.target.map(naming.objective_public),
            "candidates": selection.n,
            "selected_exposure_id": selection.selected_id.map(exposures.exposure_id),
            "selected_measured_bpb": selection.selected_measured,
            "best_measured_bpb": selection.best_measured,
            "regret_bpb": selection.regret,
        }
    )


def _component_predictions(run: str) -> pd.DataFrame:
    """An observatory run's out-of-fold predictions of each component of the Qwen3 swarm's fit runs."""
    table = _csv(
        paths.RO / OBSERVATORY_RUN.format(run) / "component_predictions.csv",
        usecols=[*COMPONENT_PREDICTION_COLUMNS, "observed", "prediction"],
    )
    return table[(table.panel == PANEL) & (table.repeat == 0)]


def _whole_swarm_fit(folder: Path, model: str, target: str) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """A model's fit to the whole swarm: its components in shard order, and each component's in-sample predictions
    (indexed by the panel's rows) and held-out predictions (indexed by registry coordinate)."""
    components, fitted, predicted, coordinates = [], {}, {}, None
    for path in _shards(folder, model, target):
        with np.load(paths.require(path)) as payload:
            if str(payload["status"]) != "ok" or str(payload["model_id"]) != model:
                raise ValueError(f"{path}: not a finished fit of {model}")
            component = str(payload["component"])
            components.append(component)
            fitted[component], predicted[component] = payload["fit_prediction"], payload["prediction"]
            shard_coordinates = payload["coordinate_id"].astype(str)
        if coordinates is not None and not np.array_equal(coordinates, shard_coordinates):
            raise ValueError(f"{path}: the components of {model} predict different held-out mixtures")
        coordinates = shard_coordinates
    rows = {len(values) for values in fitted.values()}
    if len(rows) != 1:
        raise ValueError(f"{model} {target}: the components' fits predict different numbers of swarm runs")
    # As the script builds them, so that each aggregate is its sum, bit for bit.
    return components, pd.DataFrame(fitted, index=range(rows.pop())), pd.DataFrame(predicted, index=coordinates)


def _model_predictions(runs: pd.DataFrame, heldout_table: pd.DataFrame, ctx: ExportContext) -> pd.DataFrame:
    """The predicted and measured objective of fig:fit-quality, fig:a-fit-insample and tab:a-fit-quality: one row per
    model, evaluation, objective and scored swarm run or held-out mixture. `runs` is `_heldout_runs`' table.

    Raises unless every model scores the same runs with the same folds and measured values, the held-out mixtures are the
    frozen registry's, whose run counts and means `heldout` reproduces within `tables.FIXED_RULE_TOLERANCE`, and the
    rows reproduce FIT_QUALITY_TABLE.
    """
    ids = swarm_qwen3.observation_ids()
    coordinates = _csv(heldout.FROZEN / "heldout_coordinates.csv")
    coordinates = coordinates[coordinates.panel == PANEL]
    frozen = runs[(runs.panel == PANEL) & (runs.cohort == "frozen")].merge(
        heldout_table[["observation_id", "bpb__uncheatable", "bpb__obe_easy"]], on="observation_id", how="left"
    )
    exposures = frozen.drop_duplicates("coordinate_id").set_index("coordinate_id").exposure_id
    out_of_fold: dict[str, pd.DataFrame] = {}
    frames, scored = [], {}
    for model, (run, folder) in PREDICTION_MODELS.items():
        if run not in out_of_fold:
            out_of_fold[run] = _component_predictions(run)
        for target in MIXSEL_OBJECTIVES:
            objective = naming.objective_public(target)
            components, fitted, predicted = _whole_swarm_fit(folder, model, target)
            tasks = [naming.task_public(c) for c in components]
            if sorted(tasks) != sorted(ctx.weights[objective]):
                raise ValueError(f"{model}: its {target} fit's components are not the objective's tasks")
            weights = np.array([ctx.weights[objective][t] for t in tasks])
            oof = out_of_fold[run]
            oof = oof[(oof.model == model) & (oof.target == target)]
            wide = oof.pivot(index="row_index", columns="component", values="prediction").reindex(columns=components)
            observed = oof.pivot(index="row_index", columns="component", values="observed").reindex(columns=components)
            per_row = oof.groupby("row_index")[["fold", "run"]].nunique()
            scored_rows = fitted.index.drop(ANCHOR_ROW)
            if wide.isna().any().any() or list(wide.index) != list(scored_rows) or per_row.gt(1).any().any():
                raise ValueError(f"{model} {target}: out-of-fold predictions do not cover the fit runs once each")
            first = oof.groupby("row_index")[["fold", "run"]].first()
            measured = pd.Series(observed.to_numpy() @ weights, index=observed.index)
            reference_runs, reference_measured = scored.setdefault(target, (first, measured))
            if not (reference_runs.equals(first) and reference_measured.equals(measured)):
                raise ValueError(f"{model} {target}: other runs, folds or measured values than the first model's")
            swarm_ids = first.run.map(ids)
            if swarm_ids.isna().any():
                raise ValueError(f"{model} {target}: a fit run without its W&B run id")
            in_sample = pd.Series(fitted.to_numpy() @ weights, index=fitted.index).loc[scored_rows]
            count_column, mean_column = HELDOUT_MEANS[target]
            bank = coordinates[coordinates[count_column].fillna(0) > 0].set_index("coordinate_id")
            if set(predicted.index) != set(bank.index) or not bank.index.isin(exposures.index).all():
                raise ValueError(f"{model} {target}: the predicted mixtures are not the frozen held-out set")
            heldout_predicted = pd.Series(predicted.to_numpy() @ weights, index=predicted.index).reindex(bank.index)
            heldout_rows = _prediction_rows(
                model, "heldout", objective, None, bank.index.map(exposures), None, bank[mean_column], heldout_predicted
            )
            _check_heldout_means(heldout_rows, bank[count_column], frozen, objective)
            frames += [
                _prediction_rows(model, "in_sample", objective, swarm_ids, None, None, measured, in_sample),
                _prediction_rows(
                    model, "oof", objective, swarm_ids, None, first.fold, measured, wide.to_numpy() @ weights
                ),
                heldout_rows,
            ]
    table = pd.concat(frames, ignore_index=True)
    _check_fit_quality_table(table)
    return table


def _prediction_rows(
    model: str,
    evaluation: str,
    objective: str,
    observation_ids: pd.Series | None,
    exposure_ids: pd.Index | None,
    folds: pd.Series | None,
    measured: pd.Series,
    predicted: pd.Series | np.ndarray,
) -> pd.DataFrame:
    """Rows of `fits_model_predictions`; a run or mixture key, or the folds, that does not apply is None."""
    missing = [None] * len(measured)
    return pd.DataFrame(
        {
            "model": model,
            "evaluation": evaluation,
            "objective": objective,
            "observation_id": pd.array(missing if observation_ids is None else list(observation_ids), dtype="object"),
            "exposure_id": pd.array(missing if exposure_ids is None else list(exposure_ids), dtype="object"),
            "fold": pd.array(missing if folds is None else list(folds), dtype="Int64"),
            "measured_bpb": np.asarray(measured, dtype=float),
            "predicted_bpb": np.asarray(predicted, dtype=float),
        }
    )


def _check_heldout_means(rows: pd.DataFrame, counts: pd.Series, frozen: pd.DataFrame, objective: str) -> None:
    """Each held-out mixture's registry mean and run count against its frozen runs in `heldout`."""
    runs = frozen.groupby("exposure_id")[f"bpb__{objective}"].agg(["mean", "count"])
    matched = runs.reindex(rows.exposure_id)
    if not (matched["count"].to_numpy() == counts.to_numpy()).all():
        raise ValueError(f"{objective}: heldout holds other runs of a frozen held-out mixture than the registry")
    if not (np.abs(matched["mean"].to_numpy() - rows.measured_bpb.to_numpy()) <= tables.FIXED_RULE_TOLERANCE).all():
        raise ValueError(f"{objective}: a frozen held-out mixture's mean differs from its heldout runs'")


def fit_quality_scores(table: pd.DataFrame) -> pd.DataFrame:
    """tab:a-fit-quality from `fits_model_predictions`: RMSE and the Spearman and Pearson correlations of each model's
    predictions with the measured BPB, on each set of mixtures of the two figures, named as the script names them."""
    rows = []
    for (model, objective), group in table.groupby(["model", "objective"], sort=False):
        best_swarm_run = group.measured_bpb[group.evaluation == "oof"].min()
        heldout_rows = group[group.evaluation == "heldout"]
        sets = {name: group[group.evaluation == evaluation] for evaluation, name in FIT_QUALITY_SETS.items()}
        sets[BELOW_SWARM] = heldout_rows[heldout_rows.measured_bpb < best_swarm_run]
        for name, rows_of_set in sets.items():
            predicted, measured = rows_of_set.predicted_bpb, rows_of_set.measured_bpb
            rows.append(
                {
                    "target": {"obe_easy": "table9"}.get(objective, objective),
                    "set": name,
                    "model": FIT_QUALITY_LABELS[model],
                    "n": len(rows_of_set),
                    "rmse": float(np.sqrt(np.mean((predicted - measured) ** 2))),
                    "spearman": predicted.corr(measured, method="spearman"),
                    "pearson": predicted.corr(measured),
                }
            )
    return pd.DataFrame(rows)


def _check_fit_quality_table(table: pd.DataFrame) -> None:
    """The rows must reproduce the script's table: its counts exactly, RMSE and the correlations within 1e-12, and the
    tree models' Spearman correlations within TIE_TOLERANCE."""
    recorded = _csv(FIT_QUALITY_TABLE)
    joined = recorded.merge(
        fit_quality_scores(table), on=["target", "set", "model"], how="outer", suffixes=("", "_export"), indicator=True
    )
    if (joined._merge != "both").any() or not (joined.n == joined.n_export).all():
        raise ValueError(f"{FIT_QUALITY_TABLE.name} scores other models, sets or mixtures")
    tied = joined.model.isin([FIT_QUALITY_LABELS[model] for model in TIED_MODELS])
    for column in ("rmse", "pearson", "spearman"):
        tolerance = np.where(tied, TIE_TOLERANCE, 1e-12) if column == "spearman" else 1e-12
        if not ((joined[column] - joined[f"{column}_export"]).abs() <= tolerance).all():
            raise ValueError(f"{FIT_QUALITY_TABLE.name}: the predictions give other values of {column}")


def _check_against_benchmark(predictions: pd.DataFrame, benchmark: pd.DataFrame) -> None:
    """The out-of-fold predictions must reproduce the benchmark's RMSE within BENCHMARK_RMSE_AGREEMENT and its Spearman
    correlation on the Qwen3 swarm within 1e-12, or TIE_TOLERANCE for the tree models."""
    oof = predictions[predictions.evaluation == "oof"]
    for (model, objective), group in oof.groupby(["model", "objective"]):
        row = benchmark[(benchmark.model == model) & (benchmark.swarm == SWARM) & (benchmark.objective == objective)]
        rmse = float(np.sqrt(np.mean((group.predicted_bpb - group.measured_bpb) ** 2)))
        spearman = group.predicted_bpb.corr(group.measured_bpb, method="spearman")
        tolerance = TIE_TOLERANCE if model in TIED_MODELS else 1e-12
        if (
            len(row) != 1
            or abs(row.rmse.iloc[0] - rmse) > BENCHMARK_RMSE_AGREEMENT
            or abs(row.spearman.iloc[0] - spearman) > tolerance
        ):
            raise ValueError(f"{model} {objective}: the out-of-fold predictions do not reproduce the benchmark")


def _row(variant: str, objective: str, predictor: str, own: bool, predicted: float) -> dict:
    return {
        "variant": variant,
        "objective": objective,
        "predictor": predictor,
        "own_prediction": own,
        "predicted_bpb": predicted,
    }


def _olmix_task_laws(ctx: ExportContext) -> pd.DataFrame:
    """One row per objective and task; the producer wrote solutions.csv's bucket column from the bucket list that orders
    the laws' coefficients."""
    orders = (
        _csv(OLMIX_SOLUTIONS, usecols=["candidate_id", "bucket"]).groupby("candidate_id", sort=False).bucket.agg(tuple)
    )
    if orders.nunique() != 1:
        raise ValueError(f"{OLMIX_SOLUTIONS}: candidates list buckets in different orders")
    buckets = [naming.bucket_public(b) for b in orders.iloc[0]]
    if sorted(buckets) != sorted(ctx.buckets):
        raise ValueError(f"{OLMIX_SOLUTIONS}: buckets differ from the partition's")
    rows = []
    for path, name in zip(OLMIX_LAWS, MIXSEL_OBJECTIVES, strict=True):
        for law in _json(path):
            if set(law) != OLMIX_LAW_FIELDS or len(law["coefficients"]) != len(buckets):
                raise ValueError(f"{path}: unexpected law for {law.get('component')}")
            coefficients = dict(zip((f"coef__{b}" for b in buckets), law["coefficients"], strict=True))
            rows.append(
                {
                    "swarm": SWARM,
                    "objective": naming.objective_public(name),
                    "task_id": naming.task_public(law["component"]),
                    "log_c": law["log_c"],
                    "huber_loss": law["huber_loss"],
                    **coefficients,
                }
            )
    laws = pd.DataFrame(rows)
    assert not laws.duplicated(["objective", "task_id"]).any(), "two laws for one task"
    return laws[["swarm", "objective", "task_id", "log_c", "huber_loss", *(f"coef__{b}" for b in ctx.buckets)]]


def _rows(variant, objective, predictor, own, predicted) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "variant": variant,
            "objective": objective,
            "predictor": predictor,
            "own_prediction": own,
            "predicted_bpb": predicted,
        }
    )


def _materialization(path: Path) -> pd.DataFrame:
    """The proposing surrogate's prediction at each trained policy; the coupled-WSPU launch names its model (coupling
    kappa) in each policy id rather than in a surrogate column."""
    m = _csv(path)
    if "surrogate" in m:
        predictor = m.surrogate.replace({MARINER_SURROGATE: "mariner"})
    else:
        parts = m.policy_id.str.extract(f"^{COUPLED_POLICY}$")
        if parts.isna().any().any():
            raise ValueError(f"{path}: policy ids without a coupled model")
        predictor = parts.model.str.cat(parts.kappa, sep="_")
    return _rows(m.candidate_id, m.target, predictor, True, m.runtime_prediction)


def _comparison(folder: Path) -> pd.DataFrame:
    candidates = _csv(folder / "candidate_weights.csv", usecols=["candidate_id"]).candidate_id.drop_duplicates()
    parts = candidates.str.extract(f"^{COMPARISON_CANDIDATE}$")
    if parts.isna().any().any() or parts.duplicated().any():
        raise ValueError(f"{folder.name}: candidate ids do not name one model per objective")
    frames = []
    for objective, prefix in (("uncheatable", "u"), ("table9", "t9")):
        mine = parts.objective == prefix
        variants = dict(zip(parts.code[mine], candidates[mine], strict=True)) | {"mariner": FROZEN_MARINER[objective]}
        matrix = _csv(folder / f"cross_predictions_{objective}.csv").set_index("proposal")
        long = matrix.rename_axis(columns="model").stack().rename("predicted_bpb").reset_index()
        unknown = (set(long.proposal) - set(variants)) | (set(long.model) - set(MODEL_CODES))
        if unknown:
            raise ValueError(f"{folder.name}: unknown models {sorted(unknown)}")
        own = long.proposal == long.model
        frames.append(
            _rows(long.proposal.map(variants), objective, long.model.map(MODEL_CODES), own, long.predicted_bpb)
        )
    return pd.concat(frames, ignore_index=True)


def _kl_ablation() -> pd.DataFrame:
    """MARINER's prediction, without the penalty, of each KL-penalized proposal: the summary records it by objective and
    KL weight, the policy summary names each weight's policy; both record the penalized objective, which pairs them."""
    policies, summary = (_csv(KL_ABLATION / name) for name in KL_FILES)
    joined = policies.merge(
        summary, left_on=["target", "kl_coefficient"], right_on=["target", "kl"], how="left", validate="one_to_one"
    )
    if not np.allclose(joined.penalized, joined.penalized_objective, rtol=0, atol=AGREEMENT):
        raise ValueError("the KL ablation's summary and policies record different penalized objectives")
    return _rows(joined.candidate_id, joined.target, "mariner", True, joined.predicted_raw)


def _matched_olmix() -> pd.DataFrame:
    summary = _json(MATCHED_OLMIX)
    return pd.DataFrame(
        [_row(variant, s["target"], "olmix", True, s["predicted_runtime"]) for variant, s in summary.items()]
    )


def _olmix_subset(objectives: pd.Series) -> pd.DataFrame:
    """Olmix's predictions of the subset objective each proposal optimized (`objectives`, by variant) and of the full
    objective."""
    rows = []
    for variant, s in _json(OLMIX_SUBSET).items():
        rows.append(_row(variant, objectives[variant], "olmix", True, s["predicted_subset_runtime"]))
        rows.append(_row(variant, s["target"], "olmix", True, s["predicted_full_runtime"]))
    return pd.DataFrame(rows)


def _regmix_argmin() -> pd.DataFrame:
    """The tuned trees' and MARINER's predictions at the MILP solutions that name a candidate."""
    rows = []
    for objective, entry in _json(REGMIX_ARGMIN).items():
        if entry["target"] != objective:
            raise ValueError(f"{REGMIX_ARGMIN}: {objective} entry targets {entry['target']}")
        for p in entry["predictions"].values():
            if "candidate_id" in p:
                rows.append(_row(p["candidate_id"], objective, "regmix", True, p["trees_runtime"]))
                rows.append(_row(p["candidate_id"], objective, "mariner", False, p["mariner_runtime"]))
    return pd.DataFrame(rows)


def _snr_subset(objectives: pd.Series) -> pd.DataFrame:
    """MARINER's predictions of the full objective and of each SNR subset at the subset proposals and at the frozen
    proposal (`full`); the file names a proposal by the subset it optimized (`objectives`, by variant)."""
    variants = {objective: variant for variant, objective in objectives.items()} | {"obe_easy": FROZEN_MARINER["table9"]}
    assert len(variants) == len(objectives) + 1, "two subset proposals optimized one objective"
    table = _csv(SNR_SUBSET)
    policy = table.policy.replace({"full": "table9"}).map(lambda p: variants[naming.objective_public(p)])
    return _rows(policy, table.subset.replace({"full": "table9"}), "mariner", True, table.predicted)


def _midpoints() -> pd.DataFrame:
    """MARINER's and the blended baseline's predictions at each trained 50% blend; a blend has no proposing model."""
    m = _csv(MIDPOINTS)
    m = m[m.coordinate == "runtime"]
    unknown = set(m.predictor) - set(MODEL_CODES)
    if unknown:
        raise ValueError(f"{MIDPOINTS}: unknown models {sorted(unknown)}")
    return _rows(m.candidate_id, m.target, m.predictor.map(MODEL_CODES), False, m.prediction_bpb)


def _cross_predictions() -> pd.DataFrame:
    """Figure 7's predictions: every model's prediction of every model's proposal on each objective. The figure's
    measured runs name the candidate of each objective's proposal by each model."""
    predictions, measured = (_csv(CROSS_PREDICTIONS / name) for name in CROSS_PREDICTION_FILES)
    candidates = measured[["target", "proposal", "candidate_id"]].drop_duplicates()
    if candidates.duplicated(["target", "proposal"]).any():
        raise ValueError(f"{CROSS_PREDICTIONS.name}: a model's proposal names several candidates")
    joined = predictions.merge(candidates, on=["target", "proposal"], how="left", validate="many_to_one")
    unknown = (set(joined.predictor) | set(joined.proposal)) - set(MODEL_CODES)
    if joined.candidate_id.isna().any() or unknown:
        raise ValueError(f"{CROSS_PREDICTIONS.name}: unknown models {sorted(unknown)} or proposals without runs")
    own = joined.predictor == joined.proposal
    return _rows(joined.candidate_id, joined.target, joined.predictor.map(MODEL_CODES), own, joined.prediction)


def _regmix_reference() -> pd.DataFrame:
    """The rerun's predictions at its trained endpoints and midpoints (policy `official_objective_<role>`) and at the
    frozen MARINER proposals (`mariner`); only an endpoint has a proposing model, the released recipe."""
    weights, predictions = (_csv(REGMIX_REFERENCE / name) for name in REGMIX_REFERENCE_FILES)
    trained = weights[["candidate_id", "target", "surrogate", "role"]].drop_duplicates()
    if not (trained.surrogate == "regmix_official_objective").all():
        raise ValueError(f"{REGMIX_REFERENCE}: trained candidates of another surrogate")
    policies = pd.concat(
        [
            pd.DataFrame(
                {
                    "variant": trained.candidate_id,
                    "target": trained.target,
                    "policy": "official_objective_" + trained.role,
                }
            ),
            pd.DataFrame(
                {"variant": list(FROZEN_MARINER.values()), "target": list(FROZEN_MARINER), "policy": "mariner"}
            ),
        ]
    )
    proposer = {"official_objective_endpoint": "official_objective", "mariner": "mariner"}
    joined = policies.merge(predictions, on=["target", "policy"], how="left", validate="one_to_many")
    unknown = set(joined.predictor) - set(REGMIX_REFERENCE_PREDICTORS)
    if joined.prediction.isna().any() or unknown:
        raise ValueError(f"{REGMIX_REFERENCE}: missing or unknown predictions ({sorted(map(str, unknown))})")
    own = joined.policy.map(proposer) == joined.predictor
    return _rows(
        joined.variant, joined.target, joined.predictor.map(REGMIX_REFERENCE_PREDICTORS), own, joined.prediction
    )


def _three_component() -> pd.DataFrame:
    """MARINER's predictions of the worsened-trio and full Uncheatable objectives at the trained three-component optimum
    and at the frozen Uncheatable proposal (`full_uncheatable_optimum`)."""
    mixtures, weights, *predictions = (_csv(THREE_COMPONENT / name) for name in THREE_COMPONENT_FILES)
    (variant,) = weights.candidate_id.unique()
    trained = weights.set_index("domain").weight
    predicted_at = mixtures.set_index("mixture").T["three_component_optimum"].reindex(trained.index)
    if not (predicted_at == trained).all():
        raise ValueError(f"{THREE_COMPONENT}: the predicted mixture is not the trained one")
    variants = {"three_component_optimum": variant, "full_uncheatable_optimum": FROZEN_MARINER["uncheatable"]}
    frames = []
    for p, objective in zip(predictions, ("uncheatable_worsened", "uncheatable"), strict=True):
        p = p[p.mixture.isin(variants)]
        frames.append(_rows(p.mixture.map(variants), objective, "mariner", True, p[f"predicted_{objective}"]))
    return pd.concat(frames, ignore_index=True)


def _factorial() -> pd.DataFrame:
    """MARINER's predictions at the factorial's centre and corners; the design has no proposing model."""
    p = _csv(FACTORIAL)
    return _rows(p.candidate_id, p.target, "mariner", False, p.predicted_bpb)


def _proposal_objectives(validation_table: pd.DataFrame, launch: str) -> pd.Series:
    """The objective each of a launch's proposals optimized, by variant."""
    rows = validation_table[validation_table.launch == launch].drop_duplicates("variant").set_index("variant")
    return rows.proposal_objective


def _proposal_predictions(validation_table: pd.DataFrame) -> pd.DataFrame:
    predictions = pd.concat(
        [
            *(_materialization(path) for path in MATERIALIZATIONS),
            *(_comparison(folder) for folder in COMPARISONS),
            _kl_ablation(),
            _matched_olmix(),
            _olmix_subset(_proposal_objectives(validation_table, "olmix_subset")),
            _regmix_argmin(),
            _snr_subset(_proposal_objectives(validation_table, "table9_snr_subset")),
            _midpoints(),
            _regmix_reference(),
            _three_component(),
            _factorial(),
            _cross_predictions(),
        ],
        ignore_index=True,
    )
    predictions["objective"] = predictions.objective.map(naming.objective_public)
    # Several folders predict some proposals with the same model (the frozen MARINER proposals above all); they agree.
    key = ["variant", "objective", "predictor"]
    spread = predictions.groupby(key).agg(
        low=("predicted_bpb", "min"), high=("predicted_bpb", "max"), own=("own_prediction", "nunique")
    )
    conflicts = spread[(spread.high - spread.low > AGREEMENT) | (spread.own > 1)]
    if len(conflicts):
        raise ValueError(f"folders disagree on {len(conflicts)} predictions: {conflicts.index.tolist()[:3]}")
    predictions = predictions.drop_duplicates(key)

    # A prediction belongs to its proposal's mixture: attach it to every validation run of that mixture. Proposals that
    # no launch trained (alternatives in the same files) drop out.
    assert (validation_table.groupby("variant").mixture_id.nunique() == 1).all(), "a variant names several mixtures"
    mixtures = validation_table.drop_duplicates("variant").set_index("variant").mixture_id
    predictions["mixture_id"] = predictions.pop("variant").map(mixtures)
    runs = validation_table[["observation_id", "launch", "variant", "mixture_id"]]
    out = runs.merge(predictions.dropna(subset=["mixture_id"]), on="mixture_id", how="inner", validate="many_to_many")
    assert not out.duplicated(["observation_id", "objective", "predictor"]).any(), "two proposals share a run's mixture"
    return out.drop(columns="mixture_id").reset_index(drop=True)


def _path_mixtures() -> pd.DataFrame:
    """One row per path, named by the sources' `target` and `comparator`, with the mixture ids of its endpoints and its
    trained midpoint (`<role>_mixture_id` for each role of PATH_ROLES)."""
    weights = _csv(PATH_MIXTURES)
    weights["bucket"] = weights.domain.map(naming.bucket_public)
    return pd.DataFrame(
        [
            {
                "target": target,
                "comparator": baseline,
                **{
                    f"{role}_mixture_id": keys.mixture_id(dict(zip(rows.bucket, rows[column], strict=True)))
                    for role, column in PATH_ROLES.items()
                },
            }
            for (target, baseline), rows in weights.groupby(["target", "baseline"])
        ]
    )


def _path_predictions(proposals: pd.DataFrame, validation_table: pd.DataFrame) -> pd.DataFrame:
    """Figure 20's path predictions, each path keyed by the mixture ids of its endpoints and its trained midpoint.

    Raises unless every path holds MARINER's and its baseline's predictions at PATH_POSITIONS, its three mixtures are
    `validation_3e18` mixtures, and its predictions at the two endpoints and at s = 0.5 agree within AGREEMENT with the
    proposal predictions (`proposals`, the `fits_proposal_predictions` table) and with the midpoint launch's frozen
    predictions at the exact blend.
    """
    curves = _csv(PATHS)
    mixtures = _path_mixtures()
    joined = curves.merge(mixtures, on=["target", "comparator"], how="left", validate="many_to_one")
    ids = [f"{role}_mixture_id" for role in PATH_ROLES]
    if joined[ids].isna().any().any() or len(mixtures) != len(curves.groupby(["target", "comparator"])):
        raise ValueError(f"{PATHS.name} and {PATH_MIXTURES.name} hold different paths")
    table = pd.DataFrame(
        {
            "objective": joined.target.map(naming.objective_public),
            "path": joined.comparator.map(MODEL_CODES),
            "predictor": joined.predictor.map(MODEL_CODES),
            "position": joined.position,
            **{column: joined[column] for column in ids},
            "predicted_bpb": joined.prediction,
        }
    )
    for (objective, path, predictor), curve in table.groupby(["objective", "path", "predictor"]):
        if predictor not in ("mariner", path) or not np.array_equal(curve.position.to_numpy(), PATH_POSITIONS):
            raise ValueError(f"{PATHS.name}: the {objective} path to {path} holds {predictor} at other positions")
    named = set(table[ids].to_numpy().ravel())
    if not named <= set(validation_table.mixture_id):
        raise ValueError(
            f"path mixtures that no validation_3e18 run trained: {sorted(named - set(validation_table.mixture_id))}"
        )

    # Each endpoint's proposal predictions, by mixture, and the frozen predictions at each path's exact midpoint.
    variants = validation_table.drop_duplicates("variant").set_index("variant").mixture_id
    key = ["mixture_id", "objective", "predictor"]
    recorded = proposals.assign(mixture_id=proposals.variant.map(variants)).drop_duplicates(key).set_index(key)
    frozen = _csv(MIDPOINTS)
    frozen = frozen[frozen.coordinate == "exact"]
    exact = frozen.set_index(
        [frozen.target.map(naming.objective_public), frozen.baseline.map(MODEL_CODES), frozen.predictor.map(MODEL_CODES)]
    ).prediction_bpb
    start, end, middle = (table[table.position == s] for s in (0.0, 1.0, 0.5))
    lookups = [
        (recorded.predicted_bpb, start, ["start_mixture_id", "objective", "predictor"]),
        (recorded.predicted_bpb, end, ["end_mixture_id", "objective", "predictor"]),
        (exact, middle, ["objective", "path", "predictor"]),
    ]
    expected = np.concatenate(
        [
            values.reindex(pd.MultiIndex.from_arrays([rows[c] for c in columns])).to_numpy()
            for values, rows, columns in lookups
        ]
    )
    observed = np.concatenate([start.predicted_bpb, end.predicted_bpb, middle.predicted_bpb])
    if not (np.abs(expected - observed) <= AGREEMENT).all():  # a prediction that no source records is null and fails
        raise ValueError(f"{PATHS.name}: path predictions that the proposal or midpoint predictions do not match")
    return table


def export(
    ctx: ExportContext,
    *,
    heldout_table: pd.DataFrame | None = None,
    validation_table: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """The derived tables, from the `heldout` and `validation_3e18` tables that the orchestrator passes in, or that
    this export builds when run on its own."""
    if heldout_table is None:
        heldout_table = heldout.export(ctx)["heldout"]
    if validation_table is None:
        validation_table = validation.export(ctx)["validation_3e18"]
    all_runs = _heldout_runs(heldout_table)
    runs = all_runs[all_runs.panel == PANEL]
    exposures = runs.drop_duplicates("coordinate_id").set_index("coordinate_id").exposure_id
    proposal_predictions = _proposal_predictions(validation_table)
    benchmark = _surrogate_benchmark()
    model_predictions = _model_predictions(all_runs, heldout_table, ctx)
    _check_against_benchmark(model_predictions, benchmark)
    return {
        "fits_task_parameters": _task_parameters(),
        "fits_swarm_predictions": _swarm_predictions(),
        "fits_heldout_predictions": _heldout_predictions(runs),
        "fits_reliability": _reliability(),
        "fits_learning_curves": _learning_curves(exposures),
        "fits_proposal_predictions": proposal_predictions,
        "fits_path_predictions": _path_predictions(proposal_predictions, validation_table),
        "fits_olmix_task_laws": _olmix_task_laws(ctx),
        "fits_surrogate_benchmark": benchmark,
        "fits_harm_curve_selection": _harm_curve_selection(all_runs, heldout_table),
        "fits_model_predictions": model_predictions,
    }
