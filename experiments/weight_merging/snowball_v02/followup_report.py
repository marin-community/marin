# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare the follow-up knowledge and Lean merges against paired control trials."""

import json
import logging
import time
from functools import cache

from evalrecords.records import RunStatus, read_record, record_path
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.weight_merging.snowball_v02.evaluate import FOLLOWUP_VARIANTS, RECORDS
from experiments.weight_merging.snowball_v02.lean_merge import DIVERGENCE
from experiments.weight_merging.snowball_v02.lean_protocol import MODES, PROTOCOL_REVISION
from experiments.weight_merging.snowball_v02.lean_protocol import RECORDS as LEAN_RECORDS
from experiments.weight_merging.snowball_v02.merge import ROOT
from experiments.weight_merging.snowball_v02.report import (
    EXPECTED_TRIALS,
    Estimate,
    RunIndex,
    Trials,
    bootstrap,
    cell,
    december_index,
    eligible_delta,
    verified_score,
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
logger = logging.getLogger(__name__)
type RunLocation = tuple[str, str]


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


def sealed_runs(runs: RunIndex) -> RunIndex:
    sealed = {}
    for family, (prefix, run_id) in runs.items():
        path = record_path(prefix, run_id)
        if StoragePath(path).exists() and read_record(path).status == RunStatus.SUCCEEDED:
            sealed[family] = (prefix, run_id)
    return sealed


@cache
def control_score(family: str, location: RunLocation) -> tuple[Trials, Estimate]:
    return verified_score(*location, family, EXPECTED[family])


@cache
def candidate_score(
    family: str, location: RunLocation, baseline: RunLocation | None
) -> tuple[Estimate, Estimate | None]:
    trials, score = verified_score(*location, family, EXPECTED[family])
    return score, bootstrap(trials, control_score(family, baseline)[0]) if baseline else None


def table(index: dict[str, RunIndex], variants: tuple[str, ...], targets: tuple[str, ...]) -> tuple[list[str], bool]:
    families = (*targets, *(family for family in EXPECTED_TRIALS if family not in targets))
    headings = ("Variant", "Changed fraction", *(HEADINGS[family] for family in families))
    rows = ["| " + " | ".join(headings) + " |", "|---|" + "---:|" * (len(headings) - 1)]
    eligible = []
    complete = True
    for variant in ("control", *variants):
        changed = 0.0
        if variant != "control":
            audit = json.loads(StoragePath(prefix_join(ROOT, f"provenance/{variant}.json")).read_text())
            changed = audit["changed_percent"]
        scores = []
        deltas = {}
        for family in families:
            location = index[variant].get(family)
            if location is None:
                complete = False
                scores.append("Pending")
                continue
            expected = EXPECTED[family]
            try:
                if variant == "control":
                    _, score = control_score(family, location)
                    paired = None
                else:
                    score, paired = candidate_score(family, location, index["control"].get(family))
            except ValueError as error:
                logger.warning("Score validation is pending for %s %s: %s", variant, family, error)
                complete = False
                scores.append("Pending")
                continue
            rendered = cell(score, paired, expected)
            if paired is not None:
                deltas[family] = paired
            elif variant != "control":
                complete = False
                rendered += "<br>Paired delta pending"
            scores.append(rendered)
        rows.append("| " + " | ".join((variant, f"{changed:.4f}%", *scores)) + " |")
        if deltas.keys() == set(families) and eligible_delta(deltas, targets):
            eligible.append((tuple(deltas[name].value for name in targets), variant))
    if not complete:
        recommendation = "Recommendation pending."
    elif eligible:
        recommendation = f"Advance **{max(eligible)[1]}**."
    else:
        recommendation = "None beats noise while meeting the retention check."
    return [recommendation, "", *rows, ""], complete


def render(index: dict[str, RunIndex], sealed: dict[str, RunIndex]) -> tuple[str, bool]:
    divergence = json.loads(StoragePath(DIVERGENCE).read_text())
    knowledge = tuple(variant for variant in FOLLOWUP_VARIANTS if variant.startswith("m1-"))
    lean = tuple(variant for variant in FOLLOWUP_VARIANTS if variant.startswith("lean-"))
    knowledge_table, knowledge_complete = table(sealed, knowledge, ("genomeqa", "gpqa-diamond"))
    lean_table, lean_complete = table(sealed, lean, tuple(LEAN_TRIALS))
    lines = [
        "## Follow-up merge families",
        "",
        "All scores are percentages with pointwise 95% item-bootstrap intervals. Deltas use paired item clusters, "
        "keeping all GPQA and Lean repeats together. The control reuses the original December regression records.",
        "In-flight and failed evaluations are marked pending until a verified result seals.",
        "",
        "The adaptive variants retain the published top-28-per-task row support. Adaptive-100 and adaptive-125 apply "
        "half and five-eighths of its coefficients. Adaptive-08 retains its exact row coefficients. Serial ISO uses "
        "the Campaign 3 DARE-TIES first stage with the Campaign 4 0.50 mode keep and 9.5% support, using a BF16 "
        "recipient-relative donor.",
        "",
        "### Knowledge follow-up",
        "",
        *knowledge_table,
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
        *lean_table,
        "### Follow-up run IDs",
        "",
        *[
            f"- **{variant}** " + ", ".join(f"`{run_id}`" for _, run_id in runs.values())
            for variant, runs in sorted(index.items())
        ],
        "",
    ]
    return "\n".join(lines), knowledge_complete and lean_complete


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    output = StoragePath(prefix_join(RECORDS, "RESULTS-FOLLOWUP.md"))
    previous = None
    while True:
        index = {variant: run_index(variant) for variant in ("control", *FOLLOWUP_VARIANTS)}
        sealed = {variant: sealed_runs(runs) for variant, runs in index.items()}
        snapshot = (index, sealed)
        if snapshot != previous:
            report, complete = render(index, sealed)
            output.write_text(report)
            if complete:
                for line in report.splitlines():
                    print(f"RESULTS_MD {line}", flush=True)
                return
            logger.info("Published partial report with %d sealed records", sum(map(len, sealed.values())))
            previous = snapshot
        time.sleep(60)


if __name__ == "__main__":
    main()
