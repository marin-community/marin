# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Selection regret of the harm-curve refits on each swarm's complete frozen held-out set.

``summarize_harm_curve_frozen_selection_20261208`` (paper table tab:a-harm-screen) scored the frozen held-out mixtures
whose components the September registry holds. The dataset export later completed 22 more for Uncheatable
(``release/configs/heldout.py``): four Qwen3 360M/1.6B mixtures from their final evaluation files, and 17 Llama
200M/6B mixtures and one Llama 160M/1.2B mixture from their W&B run summaries. This summary scores the same full-swarm
fits on every frozen mixture that the export's ``heldout`` table holds complete for the objective.

A mixture's measured value is its component means over its runs, aggregated with the panel's weights, as in the banks
(the Llama panels weight the Uncheatable corpora by the archived swarms' legacy byte shares). Predictions are the
banks' saved ones, except at the 17 Llama 200M mixtures, which lie outside the Uncheatable bank: there the saved
full-swarm fits predict from the registry's weights and pool fractions. No model is refitted. The script checks that the
candidates less the 22 are the 2026-12-08 candidates with their measured values, that the reloaded fits reproduce the
banks' saved predictions, and that the 2026-12-08 candidates give its selections.

Run from the repository root:
  OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 uv run python -m \
    experiments.domain_phase_mix.exploratory.two_phase_many.summarize_harm_curve_complete_selection_20261211
"""

import dataclasses

import joblib
import numpy as np
import pandas as pd

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    benchmark_single_phase_observatory_20260902 as bench,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    mariner_harm_screen_models_20260917 as screen_models,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    mariner_published_harm_forms_20261208 as published,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    single_phase_observatory_models_20260902 as base,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    summarize_harm_curve_frozen_selection_20261208 as frozen,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    validate_mariner_policy_banks_20260917 as banks,
)
from experiments.domain_phase_mix.release import context, naming
from experiments.domain_phase_mix.release.configs import heldout

OUTPUT = frozen.OUTPUTS / "harm_curve_complete_selection_20261211"
# The bank run that fitted each model family; the 2026-12-08 summary reads its predictions from the same runs.
FIT_RUNS = {
    "hs17_": frozen.OUTPUTS / "mariner_local_validation_20260917" / "banks",
    "pf1208_": frozen.OUTPUTS / "mariner_published_harm_forms_20261208" / "banks",
}
# Frozen mixtures per panel that the export completed for Uncheatable after the bank was built.
UNCHEATABLE_COMPLETED = {"delphi_3e18_39bucket": 4, "300m_39bucket": 17, "60m_39bucket": 1}
# Recomputed component means against the registry's coordinate means.
MEASURED_TOLERANCE = 1e-12
# Reloaded fits against the banks' saved predictions: the components agree exactly, and the aggregating matrix product
# rounds differently with the number of rows.
PREDICTION_TOLERANCE = 1e-15


def frozen_runs() -> pd.DataFrame:
    """The frozen held-out runs of the dataset's ``heldout`` table, keyed by registry panel and coordinate."""
    table = heldout.export(context.build())["heldout"]
    registry = pd.read_csv(
        heldout.EXPANDED / "heldout_runs.csv", usecols=["panel", "row_id", "training_wandb_run_id", "coordinate_id"]
    )
    keys = pd.DataFrame(
        {
            "panel": registry.panel,
            "coordinate_id": registry.coordinate_id,
            "observation_id": heldout.observation_ids(registry),
        }
    )
    runs = keys.merge(table, on="observation_id", how="left", validate="one_to_one")
    return runs[runs.cohort == "frozen"]


def measured_values(runs: pd.DataFrame, panel_name: str, target: str) -> pd.Series:
    """Measured objective of each frozen mixture with every component of the target, by coordinate."""
    group = bench.load_panel(panel_name).group(target)
    columns = [f"bpb__{naming.task_public(component)}" for component in group.components]
    swarm = runs[runs.panel == panel_name]
    complete = swarm[columns].notna().all(axis=1)
    partial = set(swarm.coordinate_id[complete]) & set(swarm.coordinate_id[~complete])
    if partial:
        raise ValueError(f"{panel_name} {target}: mixtures with complete and incomplete runs: {sorted(partial)}")
    means = swarm[complete].groupby("coordinate_id")[columns].mean()
    return pd.Series(means.to_numpy() @ group.aggregation_weights, index=means.index, name="measured")


def coordinate_query(panel: bench.BenchPanel, coordinate_ids: list[str], target: str) -> base.Features:
    """Single-phase features of registry coordinates, built as ``banks.bank_query`` builds a bank's."""
    coordinates, _, _ = banks.bank_tables()
    rows = coordinates[coordinates.panel.eq(panel.name)].set_index("coordinate_id").loc[coordinate_ids]
    weights = rows[[f"weight::{bucket}" for bucket in panel.buckets]].to_numpy(float)
    pools = rows[[f"pool_fraction::{bucket}" for bucket in panel.buckets]].fillna(1).to_numpy(float)
    assert np.isfinite(weights).all() and np.allclose(weights.sum(axis=1), 1, atol=1e-8)
    assert np.all(pools > 0) and np.all(pools <= 1)
    return dataclasses.replace(
        panel.features,
        weights=weights,
        exposures=weights * panel.features.inventory[None, :] / pools,
        label=f"{panel.name}|complete_heldout|{target}",
    )


def fitted_predictions(model_id: str, panel_name: str, target: str, coordinate_ids: list[str]) -> np.ndarray:
    """The saved full-swarm fits' predicted objective at registry coordinates."""
    prefix = next(prefix for prefix in FIT_RUNS if model_id.startswith(prefix))
    module = published if prefix == "pf1208_" else screen_models
    spec = next(spec for spec in module.candidate_specs() if spec.model_id == model_id)
    panel = bench.load_panel(panel_name)
    group = panel.group(target)
    query = coordinate_query(panel, coordinate_ids, target)
    matrix = []
    for index, component in enumerate(group.components):
        model = module.build_model(spec, dataclasses.replace(panel.features, component=component))
        fitted = joblib.load(banks.fit_path(FIT_RUNS[prefix], model_id, panel_name, target, index))
        component_query = dataclasses.replace(query, component=component)
        matrix.append(model.predict(fitted, component_query, np.arange(query.rows)))
    return np.stack(matrix, axis=1) @ group.aggregation_weights


def candidate_predictions(runs: pd.DataFrame, saved: pd.DataFrame) -> pd.DataFrame:
    """Each model's prediction and the measured objective at every complete frozen mixture of each panel and target.

    ``saved`` holds the banks' predictions of the 2026-12-08 summary's models. Raises unless the complete set less
    UNCHEATABLE_COMPLETED is that summary's candidate set with its measured values, and the reloaded fits reproduce the
    saved predictions at the bank's own mixtures.
    """
    frames = []
    for panel_name in frozen.PANEL_ORDER:
        for target in frozen.TARGET_ORDER:
            measured = measured_values(runs, panel_name, target)
            bank = saved[(saved.panel == panel_name) & (saved.target == target)]
            old = bank[bank.complete_components & ~bank.sources.str.contains(frozen.VALIDATION_PREFIX, regex=False)]
            old_measured = old.drop_duplicates("coordinate_id").set_index("coordinate_id").measured
            added = measured.index.difference(old_measured.index)
            completed = UNCHEATABLE_COMPLETED[panel_name] if target == "uncheatable" else 0
            if not old_measured.index.isin(measured.index).all() or len(added) != completed:
                raise ValueError(f"{panel_name} {target}: {len(added)} mixtures beyond the bank's, not {completed}")
            gap = (measured.loc[old_measured.index] - old_measured).abs().max()
            if gap > MEASURED_TOLERANCE:
                raise ValueError(f"{panel_name} {target}: measured values differ from the bank's by {gap:.2e}")
            for model_id in frozen.MODEL_ORDER:
                predicted = bank[bank.model == model_id].set_index("coordinate_id").prediction
                outside = list(measured.index.difference(predicted.index))
                if outside:
                    check = list(old_measured.index)
                    reloaded = fitted_predictions(model_id, panel_name, target, check + outside)
                    gap = np.abs(reloaded[: len(check)] - predicted.loc[check].to_numpy()).max()
                    if gap > PREDICTION_TOLERANCE:
                        raise ValueError(f"{model_id} {panel_name} {target}: reloaded fits predict other values")
                    predicted = pd.concat([predicted, pd.Series(reloaded[len(check) :], index=outside)])
                frame = measured.rename_axis("coordinate_id").reset_index()
                frame["panel"], frame["target"], frame["model"] = panel_name, target, model_id
                frame["prediction"] = predicted.loc[measured.index].to_numpy()
                frame["prediction_source"] = np.where(frame.coordinate_id.isin(outside), "reloaded_fit", "bank")
                frame["completed_by_export"] = frame.coordinate_id.isin(added)
                frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    saved = pd.concat([pd.read_csv(path) for path in frozen.PREDICTION_FILES])
    saved = saved[saved.model.isin(frozen.MODEL_ORDER)]
    # `frozen.frozen_selection` keeps complete, non-validation coordinates; every candidate is one.
    candidates = candidate_predictions(frozen_runs(), saved).assign(complete_components=True, sources="frozen")
    result = frozen.frozen_selection(candidates)
    previous = frozen.frozen_selection(candidates[~candidates.completed_by_export])
    recorded = pd.read_csv(frozen.OUTPUT_CSV)
    joined = recorded.merge(previous, on=["panel", "target", "model"], suffixes=("", "_reproduced"))
    if (
        len(joined) != len(recorded)
        or not (joined.n == joined.n_reproduced).all()
        or not (joined.selected_id == joined.selected_id_reproduced).all()
        or not np.allclose(joined.regret, joined.regret_reproduced, rtol=0, atol=2 * MEASURED_TOLERANCE)
    ):
        raise ValueError("the 2026-12-08 candidates do not reproduce its selections")
    candidates = candidates.drop(columns=["complete_components", "sources"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(OUTPUT / "candidate_predictions.csv", index=False)
    result.to_csv(OUTPUT / "frozen_selection.csv", index=False)
    columns = [(panel, target) for panel in frozen.PANEL_ORDER for target in frozen.TARGET_ORDER]
    tables = {
        name: (
            frame.pivot_table(index="model", columns=["panel", "target"], values="regret").reindex(
                index=list(frozen.MODEL_ORDER), columns=columns
            )
        )
        for name, frame in (("complete", result), ("2026-12-08", recorded))
    }
    sizes = result.drop_duplicates(["panel", "target"]).set_index(["panel", "target"]).n
    print("Candidates:", {f"{p}/{t}": int(sizes[(p, t)]) for p, t in columns})
    print(tables["complete"].round(5).to_string())
    print("Change from 2026-12-08:")
    print((tables["complete"] - tables["2026-12-08"]).round(5).to_string())


if __name__ == "__main__":
    main()
