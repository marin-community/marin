# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare the follow-up knowledge and Lean merges against paired control trials."""

import argparse
import json
import logging
from datetime import datetime

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.weight_merging.snowball_v02.evaluate import FOLLOWUP_VARIANTS, RECORDS
from experiments.weight_merging.snowball_v02.lean_merge import DIVERGENCE
from experiments.weight_merging.snowball_v02.lean_protocol import MODES, PROTOCOL_REVISION
from experiments.weight_merging.snowball_v02.lean_protocol import RECORDS as LEAN_RECORDS
from experiments.weight_merging.snowball_v02.merge import ROOT
from experiments.weight_merging.snowball_v02.report import (
    EXPECTED_TRIALS,
    RunIndex,
    bootstrap,
    cell,
    december_index,
    eligible_delta,
    verified_score,
    wait_for_run_indexes,
)

LEAN_TRIALS = {"minif2f-compiler-avg8": 244 * 8, "proofnet-verified-compiler-avg8": 365 * 8, "minif2f-avg8": 244 * 8}
EXPECTED = {**EXPECTED_TRIALS, **LEAN_TRIALS}
HEADINGS = {
    "genomeqa": "GenomeQA",
    "gpqa-diamond": "GPQA-Diamond",
    "swebench-multilingual": "SWE-Bench Multilingual",
    "ds-1000": "DS-1000",
    "minif2f-compiler-avg8": "miniF2F compiler",
    "proofnet-verified-compiler-avg8": "ProofNet-Verified compiler",
    "minif2f-avg8": "miniF2F one reply",
}


def run_index(variant: str) -> RunIndex:
    runs = december_index(variant)
    if variant == "control" or variant.startswith("lean-"):
        for mode in MODES:
            path = StoragePath(prefix_join(LEAN_RECORDS, f"launch/{variant}-{mode}.json"))
            if path.exists():
                group = json.loads(path.read_text())
                if group["protocol_revision"] != PROTOCOL_REVISION:
                    raise ValueError(f"Unexpected Lean protocol for {variant} {mode}")
                runs.update({name: (group["records_prefix"], run_id) for name, run_id in group["runs"].items()})
    return runs


def table(index: dict[str, RunIndex], variants: tuple[str, ...], targets: tuple[str, ...]) -> list[str]:
    families = (*targets, *(family for family in EXPECTED_TRIALS if family not in targets))
    headings = ("Variant", "Changed fraction", *(HEADINGS[family] for family in families))
    rows = ["| " + " | ".join(headings) + " |", "|---|" + "---:|" * (len(headings) - 1)]
    baseline = {}
    eligible = []
    for variant in ("control", *variants):
        changed = 0.0
        if variant != "control":
            audit = json.loads(StoragePath(prefix_join(ROOT, f"provenance/{variant}.json")).read_text())
            changed = audit["changed_percent"]
        scores = []
        deltas = {}
        for family in families:
            prefix, run_id = index[variant][family]
            expected = EXPECTED[family]
            trials, score = verified_score(prefix, run_id, family, expected)
            if variant == "control":
                baseline[family] = trials
                scores.append(cell(score, None, expected))
            else:
                paired = bootstrap(trials, baseline[family])
                deltas[family] = paired
                scores.append(cell(score, paired, expected))
        rows.append("| " + " | ".join((variant, f"{changed:.4f}%", *scores)) + " |")
        if eligible_delta(deltas, targets):
            eligible.append((tuple(deltas[name].value for name in targets), variant))
    recommendation = (
        f"Advance **{max(eligible)[1]}**." if eligible else "None beats noise while meeting the retention check."
    )
    return [recommendation, "", *rows, ""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry-started-at", type=datetime.fromisoformat)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    index = wait_for_run_indexes(
        {
            variant: set(EXPECTED if variant == "control" or variant.startswith("lean-") else EXPECTED_TRIALS)
            for variant in ("control", *FOLLOWUP_VARIANTS)
        },
        run_index,
        retry_started_at=args.retry_started_at,
    )
    divergence = json.loads(StoragePath(DIVERGENCE).read_text())
    knowledge = tuple(variant for variant in FOLLOWUP_VARIANTS if variant.startswith("m1-"))
    lean = tuple(variant for variant in FOLLOWUP_VARIANTS if variant.startswith("lean-"))
    lines = [
        "## Follow-up merge families",
        "",
        "All scores are percentages with pointwise 95% item-bootstrap intervals. Deltas use paired item clusters, "
        "keeping all GPQA and Lean repeats together. The control reuses the original December regression records.",
        "",
        "The adaptive variants retain the published top-28-per-task row support. Adaptive-100 and adaptive-125 apply "
        "half and five-eighths of its coefficients. Adaptive-08 retains its exact row coefficients. Serial ISO uses "
        "the Campaign 3 DARE-TIES first stage with the Campaign 4 0.50 mode keep and 9.5% support, using a BF16 "
        "recipient-relative donor.",
        "",
        "### Knowledge follow-up",
        "",
        *table(index, knowledge, ("genomeqa", "gpqa-diamond")),
        "### Lean transfer",
        "",
        f"Snowball v0.2 differs from the exact 09-21 SFT start at **{divergence['changed_percent']:.4f}%** "
        "of indexed scalar positions. The comparison is bitwise for matching stored dtypes and numerical "
        "across differing stored dtypes. Both SFT branches start from the same LCE-Skew8 step 157,000.",
        "",
        f"The Lean task vector is step-785 at `{divergence['lean_finish']['revision']}` minus 09-21 SFT at "
        f"`{divergence['lean_start']['revision']}`. "
        f"The compiler and one-reply harness comes from `{PROTOCOL_REVISION}`.",
        "",
        *table(index, lean, tuple(LEAN_TRIALS)),
        "### Follow-up run IDs",
        "",
        *[
            f"- **{variant}** " + ", ".join(f"`{run_id}`" for _, run_id in runs.values())
            for variant, runs in sorted(index.items())
        ],
        "",
    ]
    report = "\n".join(lines)
    StoragePath(prefix_join(RECORDS, "RESULTS-FOLLOWUP.md")).write_text(report)
    for line in report.splitlines():
        print(f"RESULTS_MD {line}", flush=True)


if __name__ == "__main__":
    main()
