# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re

import numpy as np
import pandas as pd
import pytest

from experiments.domain_phase_mix.release import context, naming, paths, tables
from experiments.domain_phase_mix.release.configs import fits, heldout, swarm_qwen3, validation

pytestmark = pytest.mark.skipif(not all(path.exists() for path in fits.required_sources()), reason="fits sources absent")


@pytest.fixture(scope="module")
def ctx():
    return context.build()


@pytest.fixture(scope="module")
def out(ctx):
    return fits.export(ctx)


@pytest.fixture(scope="module")
def heldout_table(ctx):
    return heldout.export(ctx)["heldout"]


@pytest.fixture(scope="module")
def validation_table(ctx):
    return validation.export(ctx)["validation_3e18"]


def _aggregate(predictions: pd.DataFrame, objective: str, weights: dict[str, float]) -> pd.Series:
    wide = predictions[predictions.objective == objective].pivot(
        index="observation_id", columns="task_id", values="predicted_bpb"
    )
    assert set(wide.columns) == set(weights)
    return (wide[list(weights)] * pd.Series(weights)).sum(axis=1)


def test_task_parameters(out):
    t = out["fits_task_parameters"]
    assert len(t) == 3 * 58
    for swarm in ("qwen3_360m_1p6b", "llama_160m_1p2b", "llama_200m_6b"):
        assert sorted(t[t.swarm == swarm].task_id) == sorted(naming.TASKS), swarm
    assert list(t.columns[3:9]) == ["rho", "kappa", "tau", "gamma", "nu", "phi"]
    assert t.kappa.between(0.3, 1).all() and t.nu.between(1, 6).all() and (t.gamma >= 0).all()


def test_learning_curves_round_trip_parquet(out, tmp_path):
    t = out["fits_learning_curves"]
    assert len(t) == 167_040
    assert set(t.study) == {"mariner_regmix_oof", "pbt", "extra", "sedova_oof"}
    path = tmp_path / "lc.parquet"
    t.to_parquet(path, index=False)
    back = pd.read_parquet(path)
    pd.testing.assert_frame_equal(back, t, check_exact=True)
    assert str(back.k.dtype) in ("int64", "Int64") and str(back.n_failed.dtype) in ("int64", "Int64", "float64")


def test_learning_curves_name_tasks_and_selections_publicly(out, heldout_table):
    t = out["fits_learning_curves"]
    assert set(t.target) == {"obe_easy", "uncheatable"}
    assert str(t.n_basin.dtype) == "Int64" and str(t.basin_hit.dtype) == "boolean"
    per_task = t[(t.evaluation == "oof_component") & (t.stratum != "component_mean")]
    assert set(per_task.stratum) == set(naming.TASKS)
    # A held-out selection names the selected mixture by its exposure id; the measured BPB the study recorded for it
    # is the mean of the objective's recorded aggregate over that exposure's held-out runs. The registry records the
    # aggregates row for row with the held-out table.
    selected = t[t.selected_exposure_id.notna()]
    assert (selected.evaluation == "heldout").all() and len(selected) == 50_400
    runs = tables.read_csv(heldout.EXPANDED / "heldout_runs.csv")
    recorded = pd.DataFrame({"obe_easy": runs.table9_macro_bpb, "uncheatable": runs.uncheatable_bpb})
    recorded["exposure_id"] = heldout_table.exposure_id
    means = recorded.groupby("exposure_id").mean()
    for objective, rows in selected.groupby("target"):
        expected = rows.selected_exposure_id.map(means[objective])
        assert expected.notna().all()
        assert ((rows.selected_measured_bpb - expected).abs() <= 1e-9).all()


def test_sedova_fold_means_take_the_other_studies_form(out):
    # Sedova et al.'s law runs out of fold on the main study's subsets and folds: its pooled rows score as many runs as
    # MARINER's, and its fold_mean rows, like every study's, count the folds' runs and average the rest.
    t = out["fits_learning_curves"]
    oof = t[t.evaluation == "oof"]
    sedova, mariner = (
        oof[(oof.study == study) & (oof.model == model)]
        for study, model in (
            ("sedova_oof", "sedova"),
            ("mariner_regmix_oof", "mariner"),
        )
    )
    assert set(t.model[t.study == "sedova_oof"]) == {"sedova"} and len(sedova) == 2 * 12 * 10 * 7
    key = ["target", "k", "draw", "stratum", "fold"]
    joined = sedova.merge(mariner, on=key, suffixes=("", "_mariner"), validate="one_to_one")
    assert len(joined) == len(sedova)
    assert (joined.n == joined.n_mariner).all()
    assert (joined.random_regret_at_1 == joined.random_regret_at_1_mariner).all()  # the same subsets and folds
    means = sedova[sedova.stratum == "fold_mean"]
    assert means[["calibration_intercept", "n_basin", "n_failed"]].isna().all().all()
    folds = sedova[sedova.stratum == "fold"].groupby(["target", "k", "draw"])
    expected = folds.rmse.mean().reindex(pd.MultiIndex.from_frame(means[["target", "k", "draw"]]))
    assert np.allclose(means.rmse, expected, rtol=0, atol=1e-15)


def test_swarm_predictions_name_tasks_publicly(out):
    p = out["fits_swarm_predictions"]
    assert set(p.task_id) <= set(naming.TASKS)
    assert p.groupby(["objective", "observation_id"]).size().max() <= 58


def test_swarm_predictions_key_on_the_fit_rows_of_the_swarm_table(ctx, out):
    p = out["fits_swarm_predictions"]
    swarm = swarm_qwen3.export(ctx)["swarm_qwen3_360m_1p6b"]
    fit = swarm[swarm.fit_inclusion].set_index("observation_id")
    assert set(p.observation_id) == set(fit.index)
    # The reference fit's values at its own training mixtures follow the measured BPB (rank correlation 0.94 on
    # OlmoBaseEval Easy, 0.98 on Uncheatable); a run keyed to another run's predictions would break that.
    for objective, weights in ctx.weights.items():
        predicted = _aggregate(p, objective, weights)
        measured = fit[f"bpb__{objective}"].reindex(predicted.index)
        assert predicted.corr(measured, method="spearman") > 0.9


def test_heldout_predictions_key_through_the_heldout_registry(ctx, out, heldout_table):
    p = out["fits_heldout_predictions"]
    table = heldout_table.set_index("observation_id")
    assert p.observation_id.isin(table.index).all()
    # The bank predicts 247 OlmoBaseEval Easy and 408 Uncheatable held-out mixtures, trained in 310 and 471 runs; every
    # run of a mixture carries that mixture's predictions.
    exposure = p.observation_id.map(table.exposure_id)
    assert p.groupby("objective").observation_id.nunique().to_dict() == {"obe_easy": 310, "uncheatable": 471}
    assert exposure.groupby(p.objective).nunique().to_dict() == {"obe_easy": 247, "uncheatable": 408}
    assert p.groupby([p.objective, exposure, p.task_id]).predicted_bpb.nunique().max() == 1
    for objective, weights in ctx.weights.items():
        predicted = _aggregate(p, objective, weights)
        measured = table[f"bpb__{objective}"].reindex(predicted.index)
        assert predicted.corr(measured, method="spearman") > 0.9


def test_reliability_reproduces_the_papers_snr_table(out):
    r = out["fits_reliability"]
    components = r[r.source_table == "snr_fit_components_delphi"]
    assert set(components.task_id.dropna()) == set(naming.TASKS[7:])
    # Rows of the appendix's SNR table (tab:a-snr): swarm mean and std, proportional mean and std, SNR, and MARINER's
    # and Olmix's out-of-fold Spearman correlations, as printed. The OlmoBaseEval Easy mean has no task id.
    printed = {
        None: ("1.223", "0.047", "1.198", "0.0038", "12.6", "0.89", "0.80"),
        "minerva_math_algebra": ("1.068", "0.058", "1.157", "0.0080", "7.2", "0.91", "0.69"),
        "hellaswag": ("1.042", "0.026", "0.986", "0.0016", "16.3", "0.89", "0.88"),
        "winogrande": ("1.459", "0.023", "1.421", "0.0088", "2.6", "0.69", "0.67"),
        "sciq": ("1.351", "0.150", "1.192", "0.0093", "16.1", "0.74", "0.63"),
    }
    for task, values in printed.items():
        rows = components[components.task_id.isna() if task is None else components.task_id == task]
        assert len(rows) == 1
        row = rows.iloc[0]
        formatted = (
            f"{row.panel_mean:.3f}",
            f"{row.panel_sd:.3f}",
            f"{row.proportional_mean:.3f}",
            f"{row.repeat_sd:.4f}",
            f"{row.snr:.1f}",
            f"{row.mariner_spearman:.2f}",
            f"{row.olmix_spearman:.2f}",
        )
        assert formatted == values, task
    uncheatable = r[r.source_table == "snr_fit_uncheatable_delphi"]
    assert set(uncheatable.task_id.dropna()) == set(naming.TASKS[:7])


def _predicted(p: pd.DataFrame, variant: str, objective: str, predictor: str) -> set[str]:
    rows = p[(p.variant == variant) & (p.objective == objective) & (p.predictor == predictor)]
    return {f"{value:.4f}" for value in rows.predicted_bpb}


def test_proposal_predictions_key_on_validation_runs(out, validation_table):
    p = out["fits_proposal_predictions"]
    runs = validation_table.set_index("observation_id")
    assert p.observation_id.isin(runs.index).all()
    assert (p.launch == p.observation_id.map(runs.launch)).all()
    assert (p.variant == p.observation_id.map(runs.variant)).all()
    assert not p.duplicated(["observation_id", "objective", "predictor"]).any()
    # The frozen procedure's review table records MARINER's prediction of each of its proposals' objectives.
    review = pd.read_csv(
        paths.RO / "delphi_frozen_procedure_validation_3e18_20260908/review_table.csv", float_precision="round_trip"
    )
    review["objective"] = review.target.map({"table9": "obe_easy", "uncheatable": "uncheatable"})
    mariner = p[(p.predictor == "mariner") & p.own_prediction].merge(
        review[["candidate_id", "objective", "predicted"]],
        left_on=["variant", "objective"],
        right_on=["candidate_id", "objective"],
        validate="many_to_one",
    )
    assert mariner.observation_id.nunique() == 9  # trainer seeds 0 to 2 of the three proposals
    assert ((mariner.predicted_bpb - mariner.predicted).abs() <= 1e-12).all()


def test_runs_without_predictions_are_the_documented_gaps(out, validation_table):
    p = out["fits_proposal_predictions"]
    missing = validation_table[~validation_table.observation_id.isin(p.observation_id)]
    # The epoch-cap and KL sweep recorded Olmix's predictions at its continuous optima only; its five settings that the
    # matched Olmix launch also trained carry that launch's predictions.
    sweep = missing.launch == "olmix_cap_kl_sweep"
    assert sweep.sum() == 34
    # No folder records predictions for the native Olmix proposals, the best swarm run, the QA-subset proposals (whose
    # validation records predictions relative to MARINER only) or UniMax-8.
    assert set(missing.variant[~sweep]) == {
        "olmix_u_kl0p1_cap04",
        "olmix_t9_kl0p005_cap05",
        "olmix_u_kl0p05_cap04",
        "swarm_run00125_cap08",
        "qa15_t9_cap04",
        "qa19_t9_cap05",
        "unimax8",
    }


def test_proposal_predictions_reproduce_the_kl_and_regmix_tables(out):
    p = out["fits_proposal_predictions"]
    # tab:a-kl-ablation: MARINER's predicted BPB, without the penalty, of its KL-penalized proposals.
    printed = {
        "0p005": ("0.9817", "1.0633"),
        "0p025": ("0.9862", "1.0670"),
        "0p1": ("0.9946", "1.0806"),
        "0p5": ("1.0103", "1.1163"),
    }
    for kl, (uncheatable, obe_easy) in printed.items():
        assert _predicted(p, f"lwspu_u_kl{kl}_cap06", "uncheatable", "mariner") == {uncheatable}
        assert _predicted(p, f"lwspu_t9_kl{kl}_cap08", "obe_easy", "mariner") == {obe_easy}
    # tab:a-regmix-argmin: the tuned RegMix trees' and MARINER's predictions of MARINER's proposal, RegMix's sampled
    # proposal and its MILP proposal.
    printed = {
        ("lwspu_u_snc_cap06", "uncheatable"): ("1.0084", "0.9810"),
        ("cmp_u_lgbm_cap08", "uncheatable"): ("1.0138", "0.9982"),
        ("rgx_u_argmin_center_cap08", "uncheatable"): ("0.9831", "0.9933"),
        ("lwspu_t9_snc_cap08", "obe_easy"): ("1.1018", "1.0631"),
        ("cmp_t9_lgbm_cap12", "obe_easy"): ("1.1220", "1.0861"),
        ("rgx_t9_argmin_center_cap12", "obe_easy"): ("1.0854", "1.0860"),
    }
    for (variant, objective), (trees, mariner) in printed.items():
        assert _predicted(p, variant, objective, "regmix") == {trees}
        assert _predicted(p, variant, objective, "mariner") == {mariner}


def test_proposal_predictions_and_validation_runs_redraw_figure7(out, validation_table):
    # Figure 7 plots, for each objective, the measured loss of each of four models' proposals (three trainer seeds) and
    # all four models' predictions of it; its builder reads both from the collector's two files.
    figure = {
        name: pd.read_csv(fits.CROSS_PREDICTIONS / name, float_precision="round_trip")
        for name in fits.CROSS_PREDICTION_FILES
    }
    measured = figure["measured_runs.csv"]
    runs = measured.merge(
        validation_table,
        left_on=["launch", "candidate_id", "trainer_seed"],
        right_on=["launch", "variant", "trainer_seed"],
        validate="one_to_one",
    )
    loss = np.where(runs.target == "table9", runs.bpb__obe_easy, runs.bpb__uncheatable)
    assert len(runs) == len(measured) == 24 and np.allclose(loss, runs.loss, rtol=0, atol=1e-12)
    p = out["fits_proposal_predictions"]
    variants = measured.drop_duplicates(["target", "proposal"]).set_index(["target", "proposal"]).candidate_id
    predictions = figure["cross_predictions.csv"]
    assert len(predictions) == 32
    for row in predictions.itertuples():
        variant, objective = variants[row.target, row.proposal], {"table9": "obe_easy"}.get(row.target, row.target)
        mine = p[(p.variant == variant) & (p.objective == objective) & (p.predictor == fits.MODEL_CODES[row.predictor])]
        assert set(mine.observation_id) == set(validation_table.observation_id[validation_table.variant == variant])
        assert np.allclose(mine.predicted_bpb, row.prediction, rtol=0, atol=1e-12)


def test_olmix_task_laws_reproduce_the_matched_olmix_predictions(ctx, out, validation_table):
    laws = out["fits_olmix_task_laws"]
    assert len(laws) == 58 and set(laws.task_id) == set(naming.TASKS)
    assert laws.groupby("objective").size().to_dict() == {"obe_easy": 51, "uncheatable": 7}
    coefficients = [f"coef__{b}" for b in naming.BUCKETS]
    assert [c for c in laws.columns if c.startswith("coef__")] == coefficients
    assert laws[coefficients].notna().all().all()
    # Each law is BPB(w) = exp(log_c) + exp(sum_b coef__b * w_b). The matched Olmix folder records the objective each
    # trained proposal was predicted to reach; the laws at that run's published weights must give it.
    recorded = pd.read_json(paths.RO / "delphi_matched_olmix_3e18_20260908/summary.json", orient="index")
    p = out["fits_proposal_predictions"]
    for variant, row in recorded.iterrows():
        run = validation_table[(validation_table.launch == "matched_olmix") & (validation_table.variant == variant)]
        weights = run[[f"w__{b}" for b in naming.BUCKETS]].iloc[0].to_numpy()
        objective = {"table9": "obe_easy", "uncheatable": "uncheatable"}[row.target]
        task_laws = laws[laws.objective == objective].set_index("task_id")
        per_task = np.exp(task_laws.log_c) + np.exp(task_laws[coefficients].to_numpy() @ weights)
        predicted = (per_task * pd.Series(ctx.weights[objective])).sum()
        assert abs(predicted - row.predicted_runtime) <= 1e-9, variant
        own = p[(p.observation_id.isin(run.observation_id)) & (p.predictor == "olmix") & (p.objective == objective)]
        assert ((own.predicted_bpb - predicted).abs() <= 1e-9).all() and len(own) == len(run)


def test_path_predictions_and_validation_runs_redraw_figure20(ctx, out, validation_table):
    # Figure 20: on each objective, five paths from MARINER's proposal to a baseline's, with MARINER's curve and the
    # baseline's at 61 positions, three trainer seeds at each endpoint (matched_olmix's at Olmix's) and one run at the
    # trained midpoint.
    t = out["fits_path_predictions"]
    assert len(t) == 1220 and set(t.path) == {"olmix", "quadratic", "spline", "regmix", "krr"}
    curves = t.groupby(["objective", "path"]).predictor.agg(lambda p: frozenset(p.value_counts().items()))
    assert all(c == {("mariner", 61), (path, 61)} for (_, path), c in curves.items())
    runs = validation_table.set_index("mixture_id")
    weights = [f"w__{b}" for b in naming.BUCKETS]
    laws = out["fits_olmix_task_laws"]
    errors = {}
    for (objective, path), rows in t.groupby(["objective", "path"]):
        start, end, midpoint = (rows[f"{role}_mixture_id"].iloc[0] for role in ("start", "end", "midpoint"))
        endpoint_runs = runs.loc[[end]]
        endpoint_runs = endpoint_runs[endpoint_runs.launch != "olmix_cap_kl_sweep"]
        assert len(runs.loc[[start]]) == len(endpoint_runs) == 3 and runs.loc[[midpoint]].launch.tolist() == [
            "path_midpoints"
        ]
        # Olmix's curve is its released laws at each blend of the endpoints' weights.
        if path == "olmix":
            s = np.sort(rows.position.unique())
            w = (1 - s)[:, None] * runs.loc[[start], weights].iloc[0].to_numpy() + s[:, None] * runs.loc[
                [end], weights
            ].iloc[0].to_numpy()
            task_laws = laws[laws.objective == objective].set_index("task_id")
            per_task = np.exp(task_laws.log_c.to_numpy()) + np.exp(
                w @ task_laws[[f"coef__{b}" for b in naming.BUCKETS]].to_numpy().T
            )
            predicted = per_task @ pd.Series(ctx.weights[objective]).reindex(task_laws.index).to_numpy()
            olmix = rows[rows.predictor == "olmix"].sort_values("position").predicted_bpb.to_numpy()
            assert np.allclose(predicted, olmix, rtol=0, atol=1e-12)
        measured = endpoint_runs[f"bpb__{objective}"].mean()
        at_end = rows[rows.position == 1.0].set_index("predictor").predicted_bpb
        errors[objective, path] = (abs(at_end["mariner"] - measured), abs(at_end[path] - measured))
    # appendix.tex: at every baseline's endpoint except Olmix's, MARINER's prediction is closer to the measured loss.
    for (objective, path), (mariner, own) in errors.items():
        assert (own < mariner) if path == "olmix" else (mariner < own), (objective, path)


def test_factorial_predictions_reproduce_the_predicted_effects(out):
    # tab:a-factorial-predictions: MARINER's predicted centre loss and main effects (mean prediction at a factor's
    # upper setting minus that at its lower setting over the 16 corners; corners are named by their A-E settings).
    printed = {
        "obe_easy": ("1.0782", ["-0.0057", "-0.0004", "+0.0027", "+0.0060", "+0.0005"]),
        "uncheatable": ("0.9941", ["+0.0010", "+0.0004", "-0.0013", "+0.0034", "-0.0025"]),
    }
    p = out["fits_proposal_predictions"]
    factorial = p[(p.launch == "factorial") & (p.predictor == "mariner")]
    for objective, (centre, effects) in printed.items():
        rows = factorial[factorial.objective == objective]
        centres = rows[rows.variant.str.startswith("centre_")]
        assert len(centres) == 2 and f"{centres.predicted_bpb.mean():.4f}" == centre
        corners = rows[rows.variant.str.startswith("fac_")].set_index("variant").predicted_bpb
        assert len(corners) == 16
        settings = corners.index.str.extract(r"^fac_([pm]{5})_cap16$", expand=False)
        for factor, effect in enumerate(effects):
            upper = settings.str[factor] == "p"
            assert f"{corners[upper].mean() - corners[~upper].mean():+.4f}" == effect


def test_surrogate_benchmark_holds_every_model_on_every_swarm(out):
    bench = out["fits_surrogate_benchmark"]
    assert len(bench) == 43 * 6 and not bench.duplicated(["model", "swarm", "objective"]).any()
    assert set(bench.swarm) == set(heldout.SWARM.values()) and set(bench.objective) == {"obe_easy", "uncheatable"}
    # Epochs rescale weights invertibly, so the two linear models fit identically (the paper's two linear rows).
    linear = bench[bench.model.str.startswith("linear_")].pivot(index=["swarm", "objective"], columns="model")
    weight, exposure = (linear.xs(model, axis=1, level=1) for model in ("linear_weight", "linear_exposure"))
    assert np.allclose(weight, exposure, rtol=0, atol=1e-12) and (weight.spearman == exposure.spearman).all()


def test_surrogate_benchmark_reproduces_the_new_rows_of_the_ablation_table(out):
    # tab:a-ablations-full's harm-curve and published-law rows: out-of-fold Spearman on Qwen3 360M/1.6B (Uncheatable,
    # OBE Easy), Llama 200M/6B and Llama 160M/1.2B, as printed; the export names them before public_names renames them.
    printed = {
        "hs17_bounded_exp_c1": ("0.971", "0.918", "0.966", "0.938", "0.971", "0.933"),
        "pf1208_repeat_power_p2_unscaled": ("0.815", "0.647", "0.851", "0.827", "0.825", "0.732"),
        "rw1210_sedova_multibucket": ("0.936", "0.827", "0.980", "0.929", "0.951", "0.892"),
        "rw1210_camel_k3": ("0.831", "0.690", "0.918", "0.779", "0.859", "0.734"),
    }
    bench = out["fits_surrogate_benchmark"].set_index(["model", "swarm", "objective"]).spearman
    columns = [
        (swarm, objective)
        for swarm in ("qwen3_360m_1p6b", "llama_200m_6b", "llama_160m_1p2b")
        for objective in (
            "uncheatable",
            "obe_easy",
        )
    ]
    for model, values in printed.items():
        assert tuple(f"{bench[(model, *column)]:.3f}" for column in columns) == values, model


def test_harm_curve_selection_reproduces_the_harm_screen_table(out, heldout_table):
    # tab:a-harm-screen: selection regret on each swarm's frozen held-out set, as printed (Qwen3 360M/1.6B, Llama
    # 200M/6B, Llama 160M/1.2B; Uncheatable, OBE Easy).
    printed = {
        "pf1208_mariner": ("0.0016", "0.0151", "0", "0", "0", "0"),
        "hs17_bounded_exp_c1": ("0.0012", "0.0157", "0", "0.0124", "0", "0"),
        "pf1208_repeat_power_p1": ("0.0081", "0.0157", "0", "0.0124", "0", "0"),
        "pf1208_repeat_power_p2": ("0.0060", "0.0143", "0", "0", "0", "0"),
    }
    t = out["fits_harm_curve_selection"]
    assert len(t) == 8 * 6 and not t.duplicated(["model", "swarm", "objective"]).any()
    regret = t.set_index(["model", "swarm", "objective"]).regret_bpb
    for model, values in printed.items():
        cells = [
            regret[(model, swarm, objective)]
            for swarm in ("qwen3_360m_1p6b", "llama_200m_6b", "llama_160m_1p2b")
            for objective in ("uncheatable", "obe_easy")
        ]
        assert tuple("0" if cell == 0 else f"{cell:.4f}" for cell in cells) == values, model
    # Each selected mixture is a frozen held-out mixture of its swarm; an exposure id names a mixture at every scale.
    frozen = heldout_table[heldout_table.cohort == "frozen"]
    assert set(zip(t.swarm, t.selected_exposure_id, strict=True)) <= set(
        zip(frozen.swarm, frozen.exposure_id, strict=True)
    )


def test_model_predictions_reproduce_the_fit_quality_table(out):
    # tab:a-fit-quality: RMSE, Spearman and Pearson of each model's predictions, as printed, on the in-sample,
    # out-of-fold, held-out and below-swarm sets.
    printed = {
        ("MARINER", "uncheatable"): "0.0048 0.984 0.982 0.0076 0.960 0.958 0.0136 0.953 0.909 0.0038 0.931 0.925",
        (
            "RegMix (released)",
            "uncheatable",
        ): "0.0087 0.960 0.951 0.0167 0.817 0.823 0.0234 0.855 0.810 0.0284 0.303 0.370",
        (
            "Natural cubic spline",
            "table9",
        ): "0.0148 0.964 0.953 0.0237 0.886 0.866 0.0417 0.781 0.733 0.0480 -0.208 -0.151",
    }
    scores = {(r.model, r.target, r.set): r for r in fits.fit_quality_scores(out["fits_model_predictions"]).itertuples()}
    for (model, target), values in printed.items():
        cells = []
        for name in ("In-sample", "Out of fold", "Held-out set", "Below swarm"):
            row = scores[(model, target, name)]
            cells += [f"{row.rmse:.4f}", f"{row.spearman:.3f}", f"{row.pearson:.3f}"]
        assert " ".join(cells) == values, (model, target)


def test_model_predictions_measure_the_run_tables_values(ctx, out, heldout_table):
    p = out["fits_model_predictions"]
    assert len(p) == 5 * 2 * (2 * 279) + 5 * (425 + 264)
    swarm = swarm_qwen3.export(ctx)["swarm_qwen3_360m_1p6b"].set_index("observation_id")
    runs = p[p.evaluation != "heldout"]
    assert runs.observation_id.notna().all() and runs.exposure_id.isna().all()
    assert set(runs.observation_id) == set(
        swarm.index[swarm.fit_inclusion & (swarm.run_label != "baseline_proportional")]
    )
    for objective, rows in runs.groupby("objective"):
        assert np.allclose(rows.measured_bpb, rows.observation_id.map(swarm[f"bpb__{objective}"]), rtol=0, atol=2e-15)
    assert runs.fold.isna().eq(runs.evaluation == "in_sample").all() and set(runs.fold.dropna()) == set(range(5))
    mixtures = p[p.evaluation == "heldout"]
    assert mixtures.observation_id.isna().all() and not mixtures.duplicated(["model", "objective", "exposure_id"]).any()
    frozen = heldout_table[(heldout_table.cohort == "frozen") & (heldout_table.swarm == "qwen3_360m_1p6b")]
    for objective, rows in mixtures.groupby("objective"):
        means = frozen.groupby("exposure_id")[f"bpb__{objective}"].mean()
        assert np.allclose(rows.measured_bpb, rows.exposure_id.map(means), rtol=0, atol=2e-7)
    # The figures' bands: the root mean square of the repeat standard deviations of the frozen mixtures trained more
    # than once and of the ten proportional repeats.
    repeats = swarm[swarm.design_kind == "repeat"]
    for objective, band in (("uncheatable", 0.000804), ("obe_easy", 0.00458)):
        deviations = frozen.groupby("exposure_id")[f"bpb__{objective}"].std(ddof=1).dropna()
        sd = np.sqrt(np.mean([*deviations**2, repeats[f"bpb__{objective}"].std(ddof=1) ** 2]))
        assert len(deviations) == 24 and round(sd, 6 if objective == "uncheatable" else 5) == band


def test_no_internal_strings(out):
    # The registry's row ids and coordinate ids are internal; observation ids are the runs' W&B run ids.
    runs = pd.read_csv(heldout.EXPANDED / "heldout_runs.csv", usecols=["row_id"])
    patterns = [
        re.compile(r"gs://|http|/Users/|pinlin_calvin_xu"),
        re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),  # email addresses
        re.compile(r"[0-9a-f]{64}"),  # registry coordinate ids and policy hashes
        re.compile(r"(?:exp|run|job)_01[a-z0-9]{24}"),  # Fieldbook ids
    ]
    for name, t in out.items():
        assert name.startswith("fits_")
        strings = set(t.columns)
        for column in t.columns:
            if not pd.api.types.is_numeric_dtype(t[column]) and not pd.api.types.is_bool_dtype(t[column]):
                strings |= set(t[column].dropna().astype(str))
        assert not strings & set(runs.row_id), (name, sorted(strings & set(runs.row_id))[:3])
        text = "\n".join(sorted(strings))
        for pattern in patterns:
            assert not pattern.search(text), (name, pattern.pattern, pattern.search(text))


def test_prebuilt_tables_give_the_same_export(ctx, out, heldout_table, validation_table):
    # The orchestrator passes the held-out and validation tables it built instead of exporting them again.
    prebuilt = fits.export(ctx, heldout_table=heldout_table, validation_table=validation_table)
    assert prebuilt.keys() == out.keys()
    for name, table in out.items():
        pd.testing.assert_frame_equal(prebuilt[name], table, check_exact=True)


def test_required_sources_are_the_files_the_export_reads(ctx, monkeypatch):
    # The skip guard above relies on this list. The export also runs the held-out and validation exporters, whose own
    # sources are theirs to list.
    read = set()
    require = paths.require
    monkeypatch.setattr(paths, "require", lambda path: read.add(path) or require(path))
    heldout.export(ctx)
    validation.export(ctx)
    upstream = set(read)
    read.clear()
    fits.export(ctx)
    required = set(fits.required_sources())
    assert required <= read and read - upstream <= required
