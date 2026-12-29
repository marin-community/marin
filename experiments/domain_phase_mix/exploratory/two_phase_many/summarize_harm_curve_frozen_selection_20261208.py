# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Selection regret of the harm-curve refits on each swarm's frozen held-out set.

The pooled Qwen3 360M/1.6B bank scored by ``validate_mariner_policy_banks_20260917`` and
``mariner_published_harm_forms_20261208`` adds the 91 validation-cohort mixtures to the frozen held-out set.
That cohort contains MARINER's own trained proposals, which MARINER's full-swarm fit selects, so the pooled
comparison favors MARINER over harm curves whose proposals were never trained. This summary drops every
``validation::`` coordinate and rescores the selections from the saved predictions; no model is refitted.
The Llama banks have no validation cohort and are unchanged.

Run with ``uv run python -m`` on this module's dotted path from the repository root.
"""

from pathlib import Path

import pandas as pd

OUTPUTS = Path(__file__).parent / "reference_outputs"
PREDICTION_FILES = (
    OUTPUTS / "mariner_local_validation_20260917" / "banks" / "bank_predictions.csv",
    OUTPUTS / "mariner_published_harm_forms_20261208" / "banks" / "bank_predictions.csv",
)
OUTPUT_CSV = OUTPUTS / "mariner_published_harm_forms_20261208" / "frozen_selection.csv"
VALIDATION_PREFIX = "validation::"
PANEL_ORDER = ("delphi_3e18_39bucket", "300m_39bucket", "60m_39bucket")
TARGET_ORDER = ("uncheatable", "table9")
MODEL_ORDER = (
    "pf1208_mariner",
    "hs17_log1",
    "hs17_bounded_exp_c1",
    "pf1208_log_quadratic",
    "pf1208_repeat_power_p1",
    "pf1208_repeat_power_p15",
    "pf1208_repeat_power_p2",
    "pf1208_repeat_power_p2_unscaled",
)


def frozen_selection(predictions: pd.DataFrame) -> pd.DataFrame:
    """Regret of each model's lowest-predicted coordinate among complete, non-validation coordinates."""
    frozen = predictions[
        predictions.complete_components & ~predictions.sources.str.contains(VALIDATION_PREFIX, regex=False)
    ]
    rows = []
    for (panel, target, model), group in frozen.groupby(["panel", "target", "model"]):
        assert group.coordinate_id.is_unique, (panel, target, model)
        selected = group.loc[group.prediction.idxmin()]
        rows.append(
            {
                "panel": panel,
                "target": target,
                "model": model,
                "n": len(group),
                "selected_id": selected.coordinate_id,
                "selected_measured": selected.measured,
                "best_measured": group.measured.min(),
                "regret": selected.measured - group.measured.min(),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    predictions = pd.concat([pd.read_csv(path) for path in PREDICTION_FILES])
    predictions = predictions[predictions.model.isin(MODEL_ORDER)]
    # Both runs refit the canonical MARINER head; keep the December copy as the control.
    predictions = predictions[predictions.model != "hs17_mariner"]
    result = frozen_selection(predictions)
    result.to_csv(OUTPUT_CSV, index=False)
    table = result.pivot_table(index="model", columns=["panel", "target"], values="regret")
    table = table.reindex(index=list(MODEL_ORDER), columns=[(p, t) for p in PANEL_ORDER for t in TARGET_ORDER])
    sizes = result.drop_duplicates(["panel", "target"]).set_index(["panel", "target"]).n
    print("Candidates:", {f"{p}/{t}": int(sizes[(p, t)]) for p in PANEL_ORDER for t in TARGET_ORDER})
    print(table.round(5).to_string())


if __name__ == "__main__":
    main()
