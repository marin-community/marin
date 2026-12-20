# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Render the #134 results page from stored eval records and frozen lane verdicts.

The page is regenerated from storage, never from chat reports. Two kinds of stored evidence go in:

* the ``marin-2026-12-10`` eval policy records (``record.json``) of every model in the study,
  rescored from the graded attempts in each run's archive because ``record.canonical_metrics`` is
  empty on this runtime (marin #13698); and
* the frozen ``#10197`` seals and summaries that the Phase 1 and Phase 3 lanes already published.

Scoring follows the ``#10197`` reading of the December policy: an attempt counts once it is graded,
infrastructure errors never score, and a cell is sealed only at ``>= 90%`` valid attempts.
"""

import argparse
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import quote

from evalrecords.records import RECORD_FILE, EvalRunRecord, RunStatus, read_record, record_path
from evalrecords.rollout_results import BenchmarkScores, benchmark_scores
from finestore.reader import ReadView
from marin.publish.sites import publish_site
from rigging.filesystem.factory import open_url, url_to_fs
from rigging.filesystem.s3_compat import configure_coreweave_s3

logger = logging.getLogger(__name__)

POLICY = "marin-2026-12-10"
OCTOBER_POLICY = "marin-2026-11-20-trial"
RECORDS_ROOT = "s3://marin-us-east-02a/marin/evals"
STUDY_ROOT = "s3://marin-rno2a/marin/experiments/sftscale134"
BUILD_ROOT = f"{STUDY_ROOT}/site-v1"
PHASE1_RECORDS = f"{STUDY_ROOT}/evals-eos-v1"
PHASE1_BASE_SEAL = f"{STUDY_ROOT}/evals/seals-v1/n0.json"
PHASE3_RECORDS = f"{STUDY_ROOT}/phase3-v1/evals-eos-v1"
PHASE3_AGENTIC = f"{STUDY_ROOT}/phase3-v1/evals-agentic-v2"
SEAL_VALID_FRACTION = 0.9
REFERENCE_FILE = Path(__file__).with_name("site-reference.json")
EASTERN = timezone(timedelta(hours=-5), "EST")
SITE_USER = "benjaminfeuer"
SITE_SLUG = "snowball-sft-scaling-134"
SITE_TITLE = "Snowball SFT + packed scaling: #134 model-by-benchmark results"

# The 23 benchmarks of the December policy, chat first, then agentic.
CHAT_BENCHMARKS = (
    "gpqa-diamond",
    "arc-agi-2",
    "simpleqa-verified",
    "facts-grounding-v2",
    "imo-answerbench",
    "imo-proofbench",
    "genomeqa",
    "physics-verified",
    "pdbthink",
    "frontierscience-olympiad",
    "frontierscience-research",
    "ifbench",
    "livecodebench",
    "mrcr",
    "longbench-v2",
    "multichallenge",
    "supergpqa-2500",
)
AGENT_BENCHMARKS = (
    "tb2",
    "ds-1000",
    "ot-tblite",
    "swebench-multilingual",
    "swebench-pro-hard",
    "swebench-science",
)
BENCHMARKS = CHAT_BENCHMARKS + AGENT_BENCHMARKS
BENCHMARK_TITLES = {
    "gpqa-diamond": "GPQA Diamond",
    "arc-agi-2": "ARC-AGI-2",
    "simpleqa-verified": "SimpleQA Verified",
    "facts-grounding-v2": "FACTS Grounding v2",
    "imo-answerbench": "IMO-AnswerBench",
    "imo-proofbench": "IMO-ProofBench",
    "genomeqa": "GenomeQA",
    "physics-verified": "PHYSICS-Verified",
    "pdbthink": "PDBThink",
    "frontierscience-olympiad": "FrontierScience Olympiad",
    "frontierscience-research": "FrontierScience Research",
    "ifbench": "IFBench",
    "livecodebench": "LiveCodeBench",
    "mrcr": "MRCR",
    "longbench-v2": "LongBench v2",
    "multichallenge": "MultiChallenge",
    "supergpqa-2500": "SuperGPQA-2500",
    "tb2": "Terminal-Bench 2.1",
    "ds-1000": "DS-1000",
    "ot-tblite": "OT-TBLite",
    "swebench-multilingual": "SWE-bench Multilingual",
    "swebench-pro-hard": "SWE-bench Pro HARD",
    "swebench-science": "SWE-bench Science",
}
# The 25 evaluations of the October policy the lane approximates with marin-2026-11-20-trial.
OCTOBER_BENCHMARKS = (
    "gpqa-diamond",
    "mmlu-pro",
    "triviaqa",
    "truthfulqa",
    "boolq",
    "piqa",
    "winogrande",
    "aime24",
    "math500",
    "olympiadbench",
    "gsm8k-0shot",
    "nupa",
    "humanevalplus",
    "mbppplus",
    "cruxeval",
    "mrcr",
    "mrcr-32k",
    "mrcr-65k",
    "ifbench",
    "financebench",
    "tb2-recovery",
    "ot-tblite-recovery",
    "swebench-verified",
    "ds-1000-local",
    "bfclparity-pi",
)
OCTOBER_TITLES = {
    "gpqa-diamond": "GPQA Diamond",
    "mmlu-pro": "MMLU-Pro",
    "triviaqa": "TriviaQA",
    "truthfulqa": "TruthfulQA",
    "boolq": "BoolQ",
    "piqa": "PIQA",
    "winogrande": "WinoGrande",
    "aime24": "AIME24",
    "math500": "MATH-500",
    "olympiadbench": "OlympiadBench",
    "gsm8k-0shot": "GSM8K (0-shot)",
    "nupa": "NUPA",
    "humanevalplus": "HumanEval+",
    "mbppplus": "MBPP+",
    "cruxeval": "CruxEval",
    "mrcr": "MRCR",
    "mrcr-32k": "MRCR 32k",
    "mrcr-65k": "MRCR 65k",
    "ifbench": "IFBench",
    "financebench": "FinanceBench",
    "tb2-recovery": "Terminal-Bench 2.1",
    "ot-tblite-recovery": "OT-TBLite",
    "swebench-verified": "SWE-bench Verified",
    "ds-1000-local": "DS-1000",
    "bfclparity-pi": "BFCL (Pi)",
}
TITLES = {**BENCHMARK_TITLES, **OCTOBER_TITLES}


@dataclass(frozen=True)
class Policy:
    """One eval policy, its run-id prefix and its benchmark ids."""

    key: str
    heading: str
    benchmarks: tuple[str, ...]

    @property
    def run_prefix(self) -> str:
        return f"policy-{self.key}"


POLICIES = (
    Policy(POLICY, "December policy (marin-2026-12-10)", BENCHMARKS),
    Policy(OCTOBER_POLICY, "October policy (marin-2026-11-20-trial)", OCTOBER_BENCHMARKS),
)
COLUMNS = [(policy, benchmark) for policy in POLICIES for benchmark in policy.benchmarks]
TOTAL_POLICY_EVALS = len(COLUMNS)

MRCR_BINS = (8192, 16384, 32768, 65536)
MRCR_NEEDLES = (2, 4, 8)
RUN_ID_SUFFIX = re.compile(r"-[0-9a-f]{16,}-[0-9a-f]{8,}-a\d+$")
PHASE1_LANE = ("swe100", "bfcl", "aime", "tb2")
PHASE1_LANE_TITLES = {
    "swe100": "SWE-100",
    "bfcl": "BFCL",
    "aime": "AIME",
    "tb2": "TB2 diagnostic",
}
PHASE3_LANE = ("imo_answer", "imo_proof", "healthbench", "tb21", "swebench_science", "swebench_pro", "paperbench")
PHASE3_LANE_TITLES = {
    "imo_answer": "IMO-AnswerBench",
    "imo_proof": "IMO-ProofBench",
    "healthbench": "HealthBench",
    "tb21": "Terminal-Bench 2.1",
    "swebench_science": "SWE-bench Science",
    "swebench_pro": "SWE-bench Pro V2",
    "paperbench": "PaperBench Code-Dev",
}
PHASE3_AGENTIC_BENCHES = {
    "tb21": "tb21",
    "swebench_science": "swebench-science",
    "swebench_pro": "swebench-pro",
    "paperbench": "paperbench",
}
PHASE3_SIZES = {"max": 91630, "6": 6177}
HEADLINE_ORDER = ("base-1005", "snowball-v01", "p1-n31623", "p3-pooled-nmax", "packed", "pls-replay", "pls-eot")


@dataclass(frozen=True)
class Model:
    """One model in the study and the names its stored runs and lane verdicts use."""

    key: str
    label: str
    phase: str
    serving_name: str | None
    location: str
    lane_cohort: str | None = None
    """Directory under ``evals-eos-v1/{imo,healthbench}/`` for the frozen Phase 3 lane."""
    agentic_model: str | None = None
    """Directory under ``evals-agentic-v2/{bench}/`` for the frozen Phase 3 lane."""
    note: str = ""
    pending: str = ""
    """Why this model has no results yet; empty once it is evaluated."""
    phase1_dose: int | None = None
    """Trace count of this model's frozen Phase 1 seal; zero selects the first-pass base seal."""


PHASE1_DOSES = ("1000", "3162", "10000", "31623", "94334")
PHASE3_POOLED = ("1000", "3162", "10000", "31623", "max")
PHASE3_DEEPSWE = ("1000", "3162", "max")

MODELS: tuple[Model, ...] = (
    Model(
        key="base-1005",
        label="10/05 base (Oct)",
        phase="Base",
        serving_name="grug-67b-a2b-datakit-sft-262k-2026-10-05",
        location="open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05",
        lane_cohort="base",
        agentic_model="base",
        note="The October 10/05 SFT that every #134 arm starts from.",
        phase1_dose=0,
    ),
    Model(
        key="snowball-v01",
        label="Snowball v0.1 (released)",
        phase="Reference",
        serving_name="marin-snowball-67b-a2b-v0.1",
        location="open-athena/Marin-Snowball-67B-A2B-v0.1",
        note="The released Marin Snowball v0.1 (67B A2B), scored under the same December policy.",
    ),
    *(
        Model(
            key=f"p1-n{dose}",
            label=f"Phase 1 n{dose}",
            phase="Phase 1",
            serving_name=f"sftscale134-phase1-n{dose}",
            location=f"{STUDY_ROOT}/exports/n{dose}-v1/hf",
            note="EOS-corrected Exp1 dose of the within-recipe SFT scaling series.",
            phase1_dose=int(dose),
        )
        for dose in PHASE1_DOSES
    ),
    *(
        Model(
            key=f"p3-pooled-n{size}",
            label=f"Phase 3 pooled n{size}",
            phase="Phase 3",
            serving_name=f"sftscale134-pooled-n{size}",
            location=f"{STUDY_ROOT}/phase3-v1/exports/pooled/{size}/hf",
            lane_cohort="pooled" if size == "1000" else f"pooled-n{size}",
            agentic_model=f"pooled-n{size}",
            note="Pooled long-CoT recipe." + (f" {PHASE3_SIZES['max']:,} traces." if size == "max" else ""),
        )
        for size in PHASE3_POOLED
    ),
    *(
        Model(
            key=f"p3-deepswe-n{size}",
            label=f"Phase 3 DeepSWE n{size}",
            phase="Phase 3",
            serving_name=f"sftscale134-deepswe-n{size}",
            location=f"{STUDY_ROOT}/phase3-v1/exports/deepswe/{size}/hf",
            lane_cohort="deepswe" if size == "1000" else f"deepswe-n{size}",
            agentic_model=f"deepswe-n{size}",
            note="DeepSWE long-CoT recipe." + (f" {PHASE3_SIZES['6']:,} traces." if size == "max" else ""),
        )
        for size in PHASE3_DEEPSWE
    ),
    Model(
        key="packed",
        label="Packed Snowball",
        phase="Capstone",
        serving_name="snowball-67b-a2b-packed-sft-262k-2026-12-17",
        location="s3://marin-rno2a/marin/checkpoints/snowball/packed-snowball-262k-16node/2026.12.17.2/hf/step-654",
        note="655 packed 262,144-position updates from the 10/05 base.",
    ),
    Model(
        key="pls-replay",
        label="Packed, long-context replay swap (Arm A)",
        phase="Long-context arms",
        serving_name="snowball-67b-a2b-packed-longctx*",
        location="",
        note="Packed with the V10.2 pretraining replay slice replaced by public-domain long books.",
        pending="Training and the export are in flight; the December policy evals start when step 654 is exported.",
    ),
    Model(
        key="pls-eot",
        label="Packed, 10/05 chat EOT (Arm B)",
        phase="Long-context arms",
        serving_name="snowball-67b-a2b-packed-eot*",
        location="",
        note="Packed with the 10/05 SFT slice rendered to end turns with 128009 instead of 128001.",
        pending="Training and the export are in flight; the December policy evals start when step 654 is exported.",
    ),
)


def load_reference() -> dict[str, dict[str, Any]]:
    """The lane's pinned 48-benchmark table for the two baseline models, keyed by model.

    It names the exact run directory for every cell, which is authoritative for the two baselines,
    and carries the October cells that were run under marin#10283 in the older run-directory scheme.
    """
    if not REFERENCE_FILE.exists():
        return {}
    return json.loads(REFERENCE_FILE.read_text())["models"]


REFERENCE = load_reference()


def _read_json(uri: str) -> dict[str, Any] | None:
    """Read a small JSON object, returning ``None`` when the object does not exist."""
    fs, path = url_to_fs(uri)
    if not fs.exists(path):
        return None
    with open_url(uri, "r") as handle:
        return json.load(handle)


def _write_text(uri: str, payload: str) -> None:
    fs, path = url_to_fs(uri)
    fs.makedirs(fs._parent(path), exist_ok=True)
    with fs.open(path, "w") as handle:
        handle.write(payload)


def list_child_directories(stem: str) -> list[str]:
    """List immediate child directory names under a partial S3 key prefix.

    ``stem`` is a partial key such as ``s3://bucket/evals/policy-model-``; listing it as a plain
    prefix avoids the trailing-separator rewrite that generic ``ls`` helpers apply to a directory.
    """
    bucket, _, key = stem.removeprefix("s3://").partition("/")
    assert bucket and key, f"Not an s3 key prefix: {stem}"
    fs, _ = url_to_fs(stem)
    names: list[str] = []
    token: str | None = None
    while True:
        request: dict[str, Any] = {"Bucket": bucket, "Prefix": key, "Delimiter": "/"}
        if token is not None:
            request["ContinuationToken"] = token
        response = fs.call_s3("list_objects_v2", **request)
        names.extend(f"s3://{bucket}/{item['Prefix']}".rstrip("/") for item in response.get("CommonPrefixes") or ())
        token = response.get("NextContinuationToken")
        if not token:
            break
    return names


def split_run_id(run_id: str, policy: Policy) -> tuple[str, str]:
    """Split ``{policy}-{model}-{benchmark}-{hash}-a{n}`` into its model and benchmark names."""
    stem = RUN_ID_SUFFIX.sub("", run_id).removeprefix(f"{policy.run_prefix}-")
    for benchmark in sorted(policy.benchmarks, key=len, reverse=True):
        if stem.endswith(f"-{benchmark}"):
            return stem.removesuffix(f"-{benchmark}"), benchmark
    return stem, ""


def model_for_name(name: str) -> Model | None:
    """Return the registry entry whose serving name, or name glob, matches a run's model name."""
    candidates = []
    for model in MODELS:
        if not model.serving_name:
            continue
        prefix = model.serving_name.removesuffix("*")
        if name.startswith(prefix):
            candidates.append(model)
    return max(candidates, key=lambda model: len(model.serving_name or ""), default=None)


def _stem(serving_name: str) -> str:
    return serving_name if serving_name.endswith("*") else f"{serving_name}-"


def discover_policy_runs(policy: Policy) -> list[str]:
    """Every run directory of one policy for a model in the study."""
    stems = [f"{RECORDS_ROOT}/{policy.run_prefix}-{_stem(model.serving_name)}" for model in MODELS if model.serving_name]
    runs: list[str] = []
    with ThreadPoolExecutor(max_workers=len(stems)) as pool:
        for directories in pool.map(list_child_directories, stems):
            runs.extend(directories)
    return runs


def cell_from_scores(scores: dict[str, BenchmarkScores], benchmark: str, record: EvalRunRecord) -> dict[str, Any]:
    """Reduce one benchmark's scores and coverage into the page's cell payload."""
    entry = scores[benchmark]
    coverage = entry.coverage
    return {
        "benchmark": benchmark,
        "score": entry.metrics.get(entry.protocol.primary_metric),
        "metric": entry.protocol.primary_metric,
        "scored": coverage.n_scored,
        "attempted": coverage.n_attempted if coverage.n_attempted is not None else coverage.n_scored,
        "population": coverage.n_benchmark,
        "length_stop": entry.metrics.get("length_stop_fraction"),
        "timeout_stop": entry.metrics.get("timeout_stop_fraction"),
        "errors": dict(coverage.errors),
        "groups": {name: value for name, value in entry.metrics.items() if "/" in name},
        "run_id": record.run_id,
        "record": record_path(RECORDS_ROOT, record.run_id),
        "results": record.results_path,
        "finished_at": record.created_at,
        "sealed": coverage.n_scored >= SEAL_VALID_FRACTION * (coverage.n_attempted or coverage.n_scored),
    }


JOB_USER = re.compile(r"(?<=Job )/[^/\s]+/")


def redact(text: str) -> str:
    """Drop the submitter's name from a stored job path; the page carries no usernames."""
    return JOB_USER.sub("/…/", text)


def error_kind(text: str) -> str:
    """The shortest label that names a failure's cause: its error class, else its status word."""
    match = re.search(r"\b([A-Za-z_]*(?:Error|Exception))\b", text)
    if match is not None:
        return match.group(1)
    return text.split(":", 1)[0].strip() or "failed"


def failure_note(benchmark: str, record_id: str, kind: str, detail: str, created_at: str = "") -> dict[str, Any]:
    """One stored failure, kept in full only for a tooltip."""
    return {
        "benchmark": benchmark,
        "run": record_id,
        "kind": kind,
        "detail": redact(detail),
        "created_at": created_at,
        "superseded": False,
    }


def score_model(
    run_directories: list[str], policy: Policy, reference: dict[str, dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Score every stored run of one model under one policy, keeping the best-covered record per benchmark.

    When the lane's table pins a run for a benchmark, only that run is scored, so the page reports the
    cell the lane published rather than whichever retry happens to cover the most attempts.
    """
    reference = reference or {}
    pins = {
        benchmark: entry["run"].rstrip("/").rsplit("/", 1)[-1]
        for benchmark, entry in reference.items()
        if entry.get("run") and "external" not in entry
    }
    failures: list[dict[str, Any]] = []
    succeeded: list[tuple[str, EvalRunRecord]] = []
    for directory in sorted(run_directories):
        name, benchmark = split_run_id(directory.rsplit("/", 1)[-1], policy)
        if benchmark in pins and directory.rsplit("/", 1)[-1] != pins[benchmark]:
            continue
        if benchmark not in policy.benchmarks:
            failures.append(failure_note("", directory, "unparsed run", f"run id names model {name!r}"))
            continue
        try:
            record = read_record(f"{directory}/{RECORD_FILE}")
        except FileNotFoundError:
            failures.append(
                failure_note(benchmark, directory, "no record", "the run stopped before writing record.json")
            )
            continue
        except Exception as error:
            failures.append(failure_note(benchmark, directory, type(error).__name__, str(error)))
            continue
        if record.status is RunStatus.SUCCEEDED:
            succeeded.append((benchmark, record))
        else:
            detail = f"{record.status.value}: {record.error or 'no error text'}"
            failures.append(failure_note(benchmark, record.run_id, error_kind(detail), detail, record.created_at))

    def reduce(item: tuple[str, EvalRunRecord]) -> tuple[str, dict[str, Any]] | None:
        benchmark, record = item
        try:
            scores = benchmark_scores(ReadView(record.results_path))
        except Exception as error:
            failures.append(failure_note(benchmark, record.run_id, type(error).__name__, str(error), record.created_at))
            return None
        declared = benchmark
        if benchmark not in scores:
            # A policy eval can declare a benchmark under its own name, e.g. both MRCR context
            # variants record the benchmark ``mrcr``. One declared benchmark means this run is that one.
            if len(scores) != 1:
                failures.append(
                    failure_note(benchmark, record.run_id, "no benchmark", "archive declares no such benchmark")
                )
                return None
            declared = next(iter(scores))
        cell = cell_from_scores(scores, declared, record)
        cell["benchmark"] = benchmark
        return benchmark, cell

    cells: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for reduced in pool.map(reduce, succeeded):
            if reduced is None:
                continue
            benchmark, cell = reduced
            previous = cells.get(benchmark)
            if previous is None or (cell["scored"], cell["finished_at"]) > (
                previous["scored"],
                previous["finished_at"],
            ):
                cells[benchmark] = cell
    for benchmark, record in succeeded:
        if benchmark not in cells:
            failures.append(failure_note(benchmark, record.run_id, "no result", "the run produced no reducible cell"))
    for benchmark, entry in reference.items():
        if entry.get("use_value"):
            cell = cells.get(benchmark)
            if cell is None:
                cells[benchmark] = external_cell(benchmark, entry)
            else:
                cell["score"] = entry["value"]
                cell["note"] = entry.get("note", "")
                cell["lane_value"] = True
        elif "external" in entry or benchmark not in cells:
            cells[benchmark] = external_cell(benchmark, entry)
    for failure in failures:
        cell = cells.get(failure["benchmark"])
        failure["superseded"] = (
            cell is not None and bool(cell["finished_at"]) and cell["finished_at"] > failure["created_at"]
        )
    return {"policy": cells, "policy_failures": failures}


def external_cell(benchmark: str, entry: dict[str, Any]) -> dict[str, Any]:
    """A cell taken from the lane's published table instead of a rescore."""
    return {
        "benchmark": benchmark,
        "score": entry["value"],
        "metric": entry.get("metric", "accuracy"),
        "scored": None,
        "attempted": None,
        "population": None,
        "length_stop": None,
        "timeout_stop": None,
        "errors": {},
        "groups": {},
        "run_id": "",
        "record": entry.get("run") or "",
        "results": entry.get("run") or "",
        "finished_at": "",
        "sealed": True,
        "external": entry.get("external") or "",
        "note": entry.get("note") or "",
    }


def _modified(uri: str) -> str:
    """An object's last-modified time as an ISO string, or ``""`` when the store reports none."""
    fs, path = url_to_fs(uri)
    try:
        stamp = fs.info(path).get("LastModified")
    except FileNotFoundError:
        return ""
    if stamp is None:
        return ""
    return stamp.isoformat() if hasattr(stamp, "isoformat") else str(stamp)


def lane_cell(
    score: float | None,
    scored: int | None,
    assigned: int | None,
    sealed: bool,
    source: str,
    trace: str,
    detail: str = "",
):
    """One frozen verdict, shaped so the matrices can render it like a policy cell."""
    return {
        "score": score,
        "metric": "frozen seal",
        "scored": scored,
        "attempted": assigned,
        "assigned": assigned,
        "population": assigned,
        "length_stop": None,
        "timeout_stop": None,
        "sealed": sealed,
        "source": source,
        "results": trace,
        "detail": detail,
        "sealed_at": _modified(source),
    }


def read_phase3_lane(model: Model) -> dict[str, dict[str, Any]]:
    """Read the frozen Phase 3 lane seals and summaries for one model."""
    if model.agentic_model is None or model.lane_cohort is None:
        return {}
    cells: dict[str, dict[str, Any]] = {}
    imo_path = f"{PHASE3_RECORDS}/imo/{model.lane_cohort}/seal.json"
    if (payload := _read_json(imo_path)) is not None:
        for suite in ("imo_answer", "imo_proof"):
            entry = payload["benchmarks"][suite]
            scored, assigned = int(entry["scored"]), int(entry["assigned"])
            cells[suite] = lane_cell(
                entry["mean"],
                scored,
                assigned,
                scored >= SEAL_VALID_FRACTION * assigned,
                imo_path,
                f"{PHASE3_RECORDS}/imo/{model.lane_cohort}/",
            )
    health_path = f"{PHASE3_RECORDS}/healthbench/{model.lane_cohort}/seal.json"
    if (payload := _read_json(health_path)) is not None:
        scored, assigned = int(payload["scored"]), int(payload["assigned"])
        cells["healthbench"] = lane_cell(
            payload["stratified_score"],
            scored,
            assigned,
            scored >= SEAL_VALID_FRACTION * assigned,
            health_path,
            f"{PHASE3_RECORDS}/healthbench/{model.lane_cohort}/",
        )
    for name, bench in PHASE3_AGENTIC_BENCHES.items():
        path = f"{PHASE3_AGENTIC}/{bench}/{model.agentic_model}/summary.json"
        if (payload := _read_json(path)) is None:
            continue
        score = payload.get("mean_pass_at_1", payload.get("mean_score"))
        cells[name] = lane_cell(
            score,
            int(payload["valid"]),
            int(payload["assigned"]),
            bool(payload.get("sealed")),
            path,
            f"{PHASE3_AGENTIC}/{bench}/{model.agentic_model}/",
            f"{payload.get('infra', 0)} infra, {payload.get('pending', 0)} pending",
        )
    return cells


def read_phase1_lane(dose: int) -> dict[str, dict[str, Any]]:
    """Reduce the Phase 1 seal of one dose to per-benchmark pass rates over its scored trials."""
    uri = PHASE1_BASE_SEAL if dose == 0 else f"{PHASE1_RECORDS}/seals-v1/n{dose}.json"
    payload = _read_json(uri)
    if payload is None:
        return {}
    cells: dict[str, dict[str, Any]] = {}
    for benchmark in PHASE1_LANE:
        coverage = payload["benchmarks"].get(benchmark)
        if coverage is None:
            continue
        scores = [
            row["score"] for row in payload["trials"] if row["benchmark"] == benchmark and row["score"] is not None
        ]
        assigned = int(coverage["assigned"])
        sources = [row["source"] for row in payload["trials"] if row["benchmark"] == benchmark]
        trace = sources[0].rsplit("/", 2)[0] + "/" if sources else uri.rsplit("/", 1)[0] + "/"
        cells[benchmark] = lane_cell(
            sum(scores) / len(scores) if scores else None,
            len(scores),
            assigned,
            bool(scores) and len(scores) >= SEAL_VALID_FRACTION * assigned,
            uri,
            trace,
        )
    return cells


def build_snapshot() -> dict[str, Any]:
    """Discover and score every stored result for the study, producing the page's input document."""
    configure_coreweave_s3()
    by_model: dict[str, dict[str, list[str]]] = {policy.key: {} for policy in POLICIES}
    unclaimed: dict[str, list[str]] = {}
    discovered = 0
    for policy in POLICIES:
        for directory in discover_policy_runs(policy):
            discovered += 1
            name, benchmark = split_run_id(directory.rsplit("/", 1)[-1], policy)
            model = model_for_name(name)
            if model is None:
                unclaimed.setdefault(name, []).append(directory)
            elif benchmark in policy.benchmarks:
                by_model[policy.key].setdefault(model.key, []).append(directory)
    models = []
    reference_diffs: list[dict[str, Any]] = []
    for model in MODELS:
        policies: dict[str, dict[str, Any]] = {}
        for policy in POLICIES:
            scored = score_model(
                by_model[policy.key].get(model.key, []), policy, REFERENCE.get(model.key, {}).get(policy.key, {})
            )
            summary: dict[str, str] = {}
            for failure in scored["policy_failures"]:
                if failure["benchmark"] in scored["policy"] or failure["benchmark"] in summary:
                    continue
                summary[failure["benchmark"]] = (
                    f"{failure['kind']} failed; no usable result"
                    if not failure["superseded"]
                    else f"{failure['kind']} failed, superseded"
                )
            pinned = REFERENCE.get(model.key, {}).get(policy.key, {})
            diffs = [
                {
                    "model": model.key,
                    "policy": policy.key,
                    "benchmark": benchmark,
                    "ours": cell["score"],
                    "theirs": entry["value"],
                    "delta": cell["score"] - entry["value"],
                }
                for benchmark, entry in pinned.items()
                if (cell := scored["policy"].get(benchmark)) is not None
                and cell["score"] is not None
                and "external" not in entry
                and abs(cell["score"] - entry["value"]) > 0.005
            ]
            reference_diffs.extend(diffs)
            policies[policy.key] = {
                "cells": scored["policy"],
                "failures": scored["policy_failures"],
                "failure_summary": summary,
                "runs": len(by_model[policy.key].get(model.key, [])),
            }
        entry: dict[str, Any] = {
            "key": model.key,
            "label": model.label,
            "phase": model.phase,
            "serving_name": model.serving_name,
            "location": model.location,
            "note": model.note,
            "pending": model.pending,
            "policies": policies,
            "policy_evals": sum(len(policies[policy.key]["cells"]) for policy in POLICIES),
            "lane": read_phase1_lane(model.phase1_dose) if model.phase1_dose is not None else read_phase3_lane(model),
        }
        models.append(entry)
    return {
        "generated_at": datetime.now(UTC).astimezone(EASTERN).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "policies": [policy.key for policy in POLICIES],
        "records_root": RECORDS_ROOT,
        "discovered_runs": discovered,
        "unclaimed_model_names": sorted(unclaimed),
        "reference_diffs": reference_diffs,
        "models": models,
    }


def report_lines(snapshot: dict[str, Any]) -> list[str]:
    """Render a compact, log-readable inventory so a result can be checked without storage access."""
    lines = [
        f"generated={snapshot['generated_at']} policies={snapshot['policies']} "
        f"run_directories={snapshot['discovered_runs']}",
        f"unclaimed_model_names={snapshot['unclaimed_model_names']}",
    ]
    seen: set[str] = set()
    for model in snapshot["models"]:
        counts = " ".join(f"{key.split('-')[-1]}={len(model['policies'][key]['cells'])}" for key in snapshot["policies"])
        lines.append(
            f"{model['key']:<20} policy_evals={model['policy_evals']:>2}/{TOTAL_POLICY_EVALS} {counts} "
            f"lane_cells={len(model['lane'])}"
        )
        for policy_key in snapshot["policies"]:
            block = model["policies"][policy_key]
            for benchmark in next(p.benchmarks for p in POLICIES if p.key == policy_key):
                cell = block["cells"].get(benchmark)
                if cell is None:
                    continue
                score = "None" if cell["score"] is None else f"{100 * cell['score']:.2f}"
                stop = "None" if cell["length_stop"] is None else f"{cell['length_stop']:.4f}"
                lines.append(
                    f"  {benchmark:<26} score={score:>6}% valid={cell['scored']}/{cell['attempted']} "
                    f"pop={cell['population']} len_stop={stop} sealed={int(cell['sealed'])} "
                    f"metric={cell['metric']} run={cell['run_id']}"
                )
                if benchmark not in seen:
                    seen.add(benchmark)
                    mrcr = sorted(name for name in cell["groups"] if name.startswith("cell="))
                    lines.append(
                        f"    group_metrics={len(cell['groups'])}" + (" mrcr_cells=" + ",".join(mrcr) if mrcr else "")
                    )
            for failure in block["failures"][:8]:
                lines.append(
                    f"  ! {policy_key.split('-')[-1]}/{failure['benchmark']:<22} {failure['kind']:<22} "
                    f"superseded={int(failure['superseded'])} {failure['detail'][:110]}"
                )
        for name, cell in model["lane"].items():
            score = "None" if cell["score"] is None else f"{100 * cell['score']:.2f}"
            lines.append(
                f"  lane {name:<21} score={score:>6} valid={cell['scored']}/{cell['assigned']} "
                f"sealed={int(cell['sealed'])} src={cell['source']}"
            )
    for diff in snapshot["reference_diffs"]:
        lines.append(
            f"DIFF {diff['model']:<14} {diff['policy'].split('-')[-1]:<6} {diff['benchmark']:<22} "
            f"ours={100 * diff['ours']:.2f} theirs={100 * diff['theirs']:.2f} "
            f"delta={100 * diff['delta']:+.2f} pt"
        )
    return lines


def _filer(uri: str) -> str:
    """The Filer browser link for one storage object."""
    return f"https://filer.marina.oa.dev/#{quote(uri, safe='')}"


def _heat(value: float | None, low: float, high: float) -> str:
    """Color a score by where it sits in its own column: lowest red, amber, highest green.

    ``low``/``high`` are that column's extremes across the rendered rows, so every benchmark is
    read against its own spread rather than against a shared 0-100 scale. Unscored cells stay plain.
    """
    if value is None:
        return ""
    span = high - low
    fraction = 0.5 if span <= 0 else max(0.0, min(1.0, (value - low) / span))
    return f' style="background: hsla({130 * fraction:.0f}, 70%, 45%, 0.18)"'


def _percent(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{100 * value:.{digits}f}%"


def _cell_html(
    cell: dict[str, Any] | None,
    reason: str,
    low: float = 0.0,
    high: float = 1.0,
    *,
    badge: str = "partial",
    show_stop: bool = True,
    divider: bool = False,
) -> str:
    """Render one policy cell: score, valid/total coverage, length-stop rate and its trace links.

    A cell with no usable number stays a bare dash; the reason lives in the tooltip only.
    """
    edge = " div" if divider else ""
    if cell is None:
        title = escape(reason) if reason else "not run yet"
        return f'<td class="missing{edge}" data-sort="-1" title="{title}">—</td>'
    if cell["score"] is None:
        title = f"{cell['metric']} unavailable; {cell['scored']}/{cell['attempted']} attempts graded"
        return f'<td class="missing{edge}" data-sort="-1" title="{escape(title)}">—</td>'
    if cell["scored"] is None:
        if cell.get("external"):
            meta = (
                f'<span class="meta">from <a href="{escape(cell["external"])}" '
                f'title="{escape(cell["note"])}">#10283</a></span>'
            )
        else:
            meta = f'<span class="meta" title="{escape(cell["note"])}">lane table</span>'
        links = (
            '<span class="links">'
            f'<a href="{escape(cell["results"])}" title="{escape(cell["results"])}">traces</a>'
            f'<a href="{_filer(cell["results"])}" title="{escape(cell["results"])}">filer</a></span>'
            if cell["results"]
            else f'<span class="links"><a href="{escape(cell["external"])}">issue</a></span>'
        )
        return (
            f'<td class="cell{edge}" data-sort="{cell["score"]:.6f}"{_heat(cell["score"], low, high)}>'
            f'<span class="score" title="{escape(cell["metric"])} from the lane table">'
            f'{_percent(cell["score"])}</span>{meta}{links}</td>'
        )
    stop = ""
    if show_stop and cell["length_stop"] is not None and cell["length_stop"] >= 0.005:
        stop = (
            f'<span class="stop" title="Share of attempts that hit the max-token limit before finishing">'
            f'cut off {_percent(cell["length_stop"], 0)}</span>'
        )
    seal = "" if cell["sealed"] else f'<span class="partial">{badge}</span>'
    links = (
        '<span class="links">'
        f'<a href="{escape(cell["results"])}" title="{escape(cell["results"])}">traces</a>'
        f'<a href="{_filer(cell["results"])}" title="{escape(cell["results"])}">filer</a></span>'
    )
    return (
        f'<td class="cell{edge}" data-sort="{cell["score"]:.6f}"{_heat(cell["score"], low, high)}>'
        f'<span class="score" title="{escape(cell["metric"])} over {cell["scored"]} graded attempts'
        f'{"; " + escape(cell["note"]) if cell.get("note") else ""}">'
        f'{_percent(cell["score"])}</span>'
        f'<span class="meta">{cell["scored"]}/{cell["attempted"]}{seal}</span>'
        f"{stop}{links}</td>"
    )


def _model_cell(model: dict[str, Any]) -> str:
    """The sticky first column of a model row: label, phase and the model's own links."""
    links = []
    if model["location"]:
        target = model["location"] if "://" in model["location"] else f"https://huggingface.co/{model['location']}"
        kind = "export" if "://" in model["location"] else "model card"
        links.append(f'<a href="{escape(target)}">{kind}</a>')
    cells = [cell for policy in POLICIES for cell in model["policies"][policy.key]["cells"].values()]
    if cells:
        newest = max(cells, key=lambda cell: cell["finished_at"])
        links.append(f'<a href="{_filer(newest["results"])}" title="Latest run results">latest results</a>')
    lane_sources = [cell["source"] for cell in model["lane"].values()]
    if lane_sources:
        root = lane_sources[0].rsplit("/", 2)[0] + "/"
        links.append(f'<a href="{_filer(root)}" title="Frozen lane results directory">lane results</a>')
    links.append(f'<a href="{_filer(f"{RECORDS_ROOT}/")}" title="December policy eval store">records</a>')
    return (
        f'<th scope="row" class="model"><span class="name">{escape(model["label"])}</span>'
        f'<span class="sub">{" · ".join(links)}</span></th>'
    )


LEGEND = (
    '<p class="legend"><strong>score</strong> = mean over graded attempts · '
    "<strong>n/m</strong> = graded/attempted · "
    "<strong>cut off</strong> = share of attempts that hit the max-token limit · "
    "colour runs red (lowest in that column) to green (highest) · <strong>—</strong> = no stored result</p>"
)


def _column_ranges(
    models: list[dict[str, Any]], columns: list[tuple[Policy, str]]
) -> dict[tuple[str, str], tuple[float, float]]:
    """Per-column score extremes across the rendered rows, keyed by policy and benchmark."""
    ranges = {}
    for policy, benchmark in columns:
        values = [
            model["policies"][policy.key]["cells"][benchmark]["score"]
            for model in models
            if (cell := model["policies"][policy.key]["cells"].get(benchmark)) is not None and cell["score"] is not None
        ]
        ranges[(policy.key, benchmark)] = (min(values), max(values)) if values else (0.0, 1.0)
    return ranges


def _table_head() -> tuple[str, str]:
    """The two-row header: one group per policy, then one cell per benchmark, with a divider."""
    groups = "".join(
        f'<th scope="col" class="group{" div" if index else ""}" colspan="{len(policy.benchmarks)}">'
        f"{escape(policy.heading)}</th>"
        for index, policy in enumerate(POLICIES)
    )
    benches = "".join(
        f'<th scope="col" class="bench{" div" if benchmark == policy.benchmarks[0] else ""}">'
        f"{escape(TITLES[benchmark])}</th>"
        for policy, benchmark in COLUMNS
    )
    return groups, benches


def _score_table(models: list[dict[str, Any]], column: str, title: str, note: str, legend: str = "") -> str:
    """Render one sortable matrix over every benchmark of both policies."""
    groups, benches = _table_head()
    ranges = _column_ranges(models, COLUMNS)
    rows = []
    for model in models:
        cells = []
        for policy, benchmark in COLUMNS:
            block = model["policies"][policy.key]
            cell = block["cells"].get(benchmark)
            reason = model["pending"] or block["failure_summary"].get(benchmark, "")
            first = benchmark == policy.benchmarks[0]
            if column == "score":
                low, high = ranges[(policy.key, benchmark)]
                cells.append(_cell_html(cell, reason, low, high, divider=first))
            elif column == "stop":
                cells.append(_stop_html(cell, divider=first))
            else:
                cells.append(_coverage_html(cell, divider=first))
        rows.append(f"<tr>{_model_cell(model)}{''.join(cells)}</tr>")
    if not rows:
        rows = [f'<tr><td class="missing" colspan="{len(COLUMNS) + 1}">No model has a stored result here yet.</td></tr>']
    return (
        f'<section class="wide"><h2>{escape(title)}</h2>{legend}<p class="note">{note}</p>'
        f'<div class="scroll"><table class="grid sortable"><thead><tr><th class="model"></th>{groups}</tr>'
        f'<tr><th scope="col" class="model">Model</th>{benches}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div></section>'
    )


def _stop_html(cell: dict[str, Any] | None, divider: bool = False) -> str:
    """Render the length-stop share of one policy cell's graded attempts."""
    edge = " div" if divider else ""
    if cell is None or cell["length_stop"] is None:
        return f'<td class="missing{edge}" data-sort="-1">—</td>'
    return f'<td class="cell{edge}" data-sort="{cell["length_stop"]:.6f}">{_percent(cell["length_stop"], 1)}</td>'


def _coverage_html(cell: dict[str, Any] | None, divider: bool = False) -> str:
    """Render one policy cell's graded/attempted coverage."""
    edge = " div" if divider else ""
    if cell is None or cell["scored"] is None:
        return f'<td class="missing{edge}" data-sort="-1">—</td>'
    return (
        f'<td class="cell{edge}" data-sort="{cell["scored"]}">{cell["scored"]}/{cell["attempted"]}'
        f'<span class="meta">of {cell["population"] if cell["population"] is not None else "?"} assigned</span></td>'
    )


def _mrcr_table(models: list[dict[str, Any]]) -> str:
    """Render MRCR accuracy per prompt-length bin and needle count, each column against its own spread."""
    columns = [(b, n) for b in MRCR_BINS for n in MRCR_NEEDLES]
    head = "".join(
        f'<th scope="col" class="bench">{b // 1024}k · {n} needle{"s" if n > 1 else ""}</th>' for b, n in columns
    )
    ranges = {}
    for b, n in columns:
        values = [
            value
            for model in models
            if (cell := model["policies"][POLICY]["cells"].get("mrcr")) is not None
            and (value := cell["groups"].get(f"cell={b}_{n}needle/accuracy")) is not None
        ]
        ranges[(b, n)] = (min(values), max(values)) if values else (0.0, 1.0)
    overall_values = [
        cell["score"]
        for model in models
        if (cell := model["policies"][POLICY]["cells"].get("mrcr")) is not None and cell["score"] is not None
    ]
    overall_range = (min(overall_values), max(overall_values)) if overall_values else (0.0, 1.0)
    rows = []
    for model in models:
        cell = model["policies"][POLICY]["cells"].get("mrcr")
        values = cell["groups"] if cell else {}
        tds = []
        for b, n in columns:
            value = values.get(f"cell={b}_{n}needle/accuracy")
            low, high = ranges[(b, n)]
            tds.append(
                f'<td data-sort="{value if value is not None else -1}"{_heat(value, low, high)}>{_percent(value)}</td>'
                if value is not None
                else '<td class="missing" data-sort="-1">—</td>'
            )
        overall = (
            f'<td data-sort="{cell["score"] if cell["score"] is not None else -1}"'
            f"{_heat(cell['score'], *overall_range)}>"
            f'<span class="score" title="{escape(cell["metric"])} over {cell["scored"]} graded attempts'
            f'{"; " + escape(cell["note"]) if cell.get("note") else ""}">'
            f'{_percent(cell["score"])}</span>'
            f'<span class="meta">{cell["scored"]}/{cell["attempted"]}</span></td>'
            if cell
            else '<td class="missing" data-sort="-1">—</td>'
        )
        rows.append(f"<tr>{_model_cell(model)}{overall}{''.join(tds)}</tr>")
    if not rows:
        rows = [
            f'<tr><td class="missing" colspan="{len(MRCR_BINS) * len(MRCR_NEEDLES) + 2}">'
            "No MRCR run has landed yet.</td></tr>"
        ]
    return (
        "<section><h2>MRCR by context bucket</h2>"
        '<p class="note">Accuracy per prompt-length bin and needle count, from the same runs as the table above. '
        "MRCR grades exact reproduction of many needles in a long prompt, so bins degrade as prompts grow.</p>"
        f'<div class="scroll"><table class="grid sortable"><thead><tr>'
        f'<th scope="col" class="model">Model</th>'
        f'<th scope="col" class="bench">Overall</th>{head}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div></section>'
    )


def _lane_table(
    models: list[dict[str, Any]],
    columns: tuple[str, ...],
    titles: dict[str, str],
    title: str,
    note: str,
) -> str:
    """Render one frozen cohort as its own policy section, in the same cell format as the score matrix."""
    head = "".join(f'<th scope="col" class="bench">{escape(titles[name])}</th>' for name in columns)
    ranges = {}
    for name in columns:
        values = [
            value
            for model in models
            if (cell := model["lane"].get(name)) is not None and (value := cell["score"]) is not None
        ]
        ranges[name] = (min(values), max(values)) if values else (0.0, 1.0)
    stamps = sorted(
        cell["sealed_at"]
        for model in models
        for name in columns
        if (cell := model["lane"].get(name)) is not None and cell["sealed_at"]
    )
    heading = f"{title} — sealed {stamps[-1][:10]}" if stamps else title
    rows = []
    for model in models:
        if not model["lane"]:
            continue
        cells = []
        for name in columns:
            cell = model["lane"].get(name)
            low, high = ranges[name]
            cells.append(_cell_html(cell, "", low, high, badge="unsealed"))
        rows.append(f"<tr>{_model_cell(model)}{''.join(cells)}</tr>")
    if not rows:
        rows = [f'<tr><td class="missing" colspan="{len(columns) + 1}">No frozen verdicts stored yet.</td></tr>']
    return (
        f'<section><h2>{escape(heading)}</h2><p class="note">{note}</p>'
        f'<div class="scroll"><table class="grid sortable"><thead><tr><th scope="col" class="model">Model</th>'
        f'{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div></section>'
    )


def _tail(uri: str, keep: int = 3) -> str:
    """The last few path segments of a long location, for visible prose."""
    parts = [part for part in uri.split("/") if part]
    return "…/" + "/".join(parts[-keep:])


def _sources(models: list[dict[str, Any]]) -> str:
    """Render the per-model evidence: every policy cell's record and archive, plus the frozen verdicts."""
    blocks = []
    for model in models:
        entries = []
        for policy in POLICIES:
            block = model["policies"][policy.key]
            for benchmark in policy.benchmarks:
                cell = block["cells"].get(benchmark)
                if cell is None:
                    continue
                entries.append(
                    f"<tr><td>{escape(policy.heading.split(' (')[0])}</td>"
                    f"<td>{escape(TITLES[benchmark])}</td>"
                    f'<td><a href="{_filer(cell["record"] or cell["results"])}" '
                    f'title="{escape(cell["record"] or cell["results"])}">record</a></td>'
                    f'<td><a href="{_filer(cell["results"])}" title="{escape(cell["results"])}">rollouts</a></td>'
                    f'<td class="when">{escape(cell["finished_at"])}</td></tr>'
                )
        for name, cell in model["lane"].items():
            entries.append(
                "<tr><td>lane cohort</td>"
                f"<td>{escape(PHASE3_LANE_TITLES.get(name, PHASE1_LANE_TITLES.get(name, name)))}</td>"
                f'<td><a href="{_filer(cell["source"])}" title="{escape(cell["source"])}">verdict</a></td>'
                f"<td></td><td></td></tr>"
            )
        failures = "".join(
            f'<li title="{escape(failure["detail"])}">'
            f'{escape(TITLES.get(failure["benchmark"], failure["benchmark"]))} — '
            f'{escape(failure["kind"])}'
            f'{" (superseded)" if failure["superseded"] else ""}</li>'
            for policy in POLICIES
            for failure in model["policies"][policy.key]["failures"]
        )
        policy_runs = sum(model["policies"][policy.key]["runs"] for policy in POLICIES)
        blocks.append(
            f"<details><summary>{escape(model['label'])}"
            f'<span class="sub">{model["policy_evals"]}/{TOTAL_POLICY_EVALS} policy evals from '
            f"{policy_runs} runs, {len(model['lane'])} frozen verdicts</span>"
            f"</summary>"
            + (
                f'<p class="note">{escape(model["note"])} Stored under '
                f"<code>{escape(_tail(model['location']))}</code>.</p>"
                if model["location"]
                else ""
            )
            + (
                '<table class="plain"><thead><tr><th>Policy</th><th>Benchmark</th><th>record</th>'
                f'<th>archived rollouts</th><th>created (UTC)</th></tr></thead><tbody>{"".join(entries)}</tbody></table>'
                if entries
                else '<p class="note">No stored runs yet.</p>'
            )
            + (f'<ul class="failures">{failures}</ul>' if failures else "")
            + "</details>"
        )
    header = '<p class="note">Every cell above is read from these objects. Open any path in Filer.</p>'
    return f'<section><h2>Sources</h2>{header}{"".join(blocks)}</section>'


STYLES = """
:root { color-scheme: light; --ink: #0f172a; --muted: #64748b; --line: #e2e8f0; --accent: #1d4ed8; }
body {
  margin: 0 auto; max-width: 100vw; padding: 32px 28px 64px; color: var(--ink);
  font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
}
h1 { font-size: 24px; margin: 0 0 6px; letter-spacing: -0.01em; }
h2 { font-size: 17px; margin: 36px 0 4px; }
p.lede { margin: 0 0 4px; color: var(--muted); max-width: 90ch; }
p.note { color: var(--muted); max-width: 110ch; margin: 4px 0 12px; }
p.legend {
  margin: 6px 0 8px; padding: 8px 12px; border: 1px solid var(--line); border-radius: 8px;
  background: #f8fafc; font-size: 12px; max-width: 120ch;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
code { font: 12px/1.4 ui-monospace, SFMono-Regular, monospace; }
div.scroll { overflow-x: auto; border: 1px solid var(--line); border-radius: 10px; }
table.grid { border-collapse: separate; border-spacing: 0; font-size: 12px; min-width: 100%; }
table.grid th, table.grid td {
  padding: 7px 9px; border-bottom: 1px solid var(--line); text-align: right; white-space: nowrap;
}
table.grid thead th {
  position: sticky; top: 0; z-index: 2; background: #f8fafc; font-weight: 600; cursor: pointer;
}
table.grid thead tr:nth-child(2) th { top: 33px; }
table.grid thead th.group { text-align: center; letter-spacing: 0.01em; background: #eef2f7; }
table.grid th.div, table.grid td.div { border-left: 2px solid #94a3b8; }
table.grid thead th:hover { background: #eef2ff; }
table.grid th.model { position: sticky; left: 0; z-index: 3; text-align: left; min-width: 230px; background: #fff; }
table.grid thead th.model { z-index: 4; }
table.grid th.model .name { display: block; font-weight: 600; font-size: 12.5px; }
table.grid th.model .sub { display: block; font-weight: 400; font-size: 11px; color: var(--muted); }
table.grid td { vertical-align: top; }
.score { display: block; font-variant-numeric: tabular-nums; font-weight: 600; }
.meta { display: block; font-size: 10.5px; color: var(--muted); font-variant-numeric: tabular-nums; }
.stop { display: block; font-size: 10.5px; color: #b45309; }
.partial { font-size: 10px; color: #b45309; margin-left: 4px; }
td.missing { color: #94a3b8; }
code, ul.failures, td.when, table.plain a { overflow-wrap: anywhere; }
span.links { display: block; font-size: 10px; margin-top: 2px; }
span.links a { margin-right: 5px; }
.pendingbox {
  border-left: 3px solid #f59e0b; background: #fffbeb; padding: 10px 14px; border-radius: 6px;
  max-width: 120ch;
}
details { margin: 10px 0; border: 1px solid var(--line); border-radius: 8px; padding: 8px 12px; }
details summary { cursor: pointer; font-weight: 600; }
details summary .sub { font-weight: 400; color: var(--muted); margin-left: 8px; font-size: 12px; }
table.plain { border-collapse: collapse; font-size: 11.5px; margin-top: 8px; width: 100%; }
table.plain th, table.plain td {
  border-bottom: 1px solid var(--line); padding: 4px 6px; text-align: left;
  overflow-wrap: anywhere;
}
ul.failures { color: #b91c1c; font-size: 12px; }
footer {
  margin-top: 40px; color: var(--muted); font-size: 12px; border-top: 1px solid var(--line);
  padding-top: 12px;
}
section.phone { display: none; }
table.phone { border-collapse: collapse; width: 100%; font-size: 12px; table-layout: fixed; }
table.phone th, table.phone td { padding: 5px 4px; border-bottom: 1px solid var(--line); text-align: right; }
table.phone thead th { position: sticky; top: 0; background: #f8fafc; font-size: 10.5px; font-weight: 600;
  white-space: normal; line-height: 1.2; vertical-align: bottom; }
table.phone th.bench { text-align: left; font-weight: 500; white-space: normal; width: 32%; }
table.phone tr.policy th { text-align: left; background: #eef2f7; font-size: 11.5px; font-weight: 600; }
table.phone td .score { font-size: 12px; }
table.phone td .stop { font-size: 9.5px; }
@media (max-width: 760px) {
  body { padding: 14px 10px 40px; font-size: 13px; }
  h1 { font-size: 19px; }
  section.wide { display: none; }
  section.phone { display: block; }
  p.legend, p.note { font-size: 11.5px; }
}
"""


def _short_label(label: str) -> str:
    """A model label short enough for a phone column header."""
    return re.sub(r"^Phase \d+ ", "", re.sub(r"\s*\(.*?\)", "", label)).strip()


def _phone_table(models: list[dict[str, Any]]) -> str:
    """The score matrix transposed for narrow screens: one row per benchmark, one column per model.

    Shown instead of the wide matrices below 760px; each cell keeps its score colour and cut-off share.
    """
    ranges = _column_ranges(models, COLUMNS)
    head = "".join(f'<th scope="col">{escape(_short_label(model["label"]))}</th>' for model in models)
    rows = []
    for policy in POLICIES:
        rows.append(f'<tr class="policy"><th colspan="{len(models) + 1}">{escape(policy.heading)}</th></tr>')
        for benchmark in policy.benchmarks:
            low, high = ranges[(policy.key, benchmark)]
            cells = []
            for model in models:
                cell = model["policies"][policy.key]["cells"].get(benchmark)
                if cell is None or cell["score"] is None:
                    cells.append('<td class="missing">—</td>')
                    continue
                stop = ""
                if cell.get("length_stop") is not None and cell["length_stop"] >= 0.05:
                    stop = f'<span class="stop">cut {_percent(cell["length_stop"], 0)}</span>'
                seal = "" if cell.get("sealed", True) else '<span class="partial">p</span>'
                cells.append(
                    f'<td{_heat(cell["score"], low, high)}><span class="score">{_percent(cell["score"])}</span>'
                    f"{seal}{stop}</td>"
                )
            rows.append(f'<tr><th scope="row" class="bench">{escape(TITLES[benchmark])}</th>{"".join(cells)}</tr>')
    return (
        '<section class="phone"><h2>Policy scores</h2>'
        '<p class="legend">Score per benchmark · colour runs red (lowest in that row) to green (highest) · '
        "<strong>cut</strong> = share cut off at the token limit (shown at 5% or more) · "
        "<strong>p</strong> = partial (&lt;90% valid) · — = no stored result. "
        "Open on a wider screen for coverage, trace links and sorting.</p>"
        f'<table class="phone"><thead><tr><th class="bench">Benchmark</th>{head}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></section>'
    )


def render_page(snapshot: dict[str, Any], site_version: str) -> str:
    """Render the single-file results page."""
    by_key = {model["key"]: model for model in snapshot["models"]}
    ordered = [by_key[key] for key in HEADLINE_ORDER if key in by_key]
    ordered += [model for model in snapshot["models"] if model["key"] not in HEADLINE_ORDER]
    policy_models = [model for model in ordered if model["policy_evals"]]
    pending_models = [model for model in ordered if not model["policy_evals"] and model["pending"]]
    phase1_models = [model for model in ordered if model["phase"] in ("Base", "Phase 1")]
    phase3_models = [model for model in ordered if model["phase"] == "Phase 3"]
    matrix_note = (
        f"The 48 evals: the 23 benchmarks of <code>{POLICY}</code> then the 25 of "
        f"<code>{OCTOBER_POLICY}</code> (which approximates the October 2026 policy, #10197). "
        "Each cell is the benchmark's primary metric over graded attempts, then graded/attempted, then the "
        "share of attempts cut off at the token limit when it is non-zero. A cell is marked <em>partial</em> "
        "below 90% valid attempts (#10197); an em dash means no stored record for that model and benchmark."
    )
    appendix = (
        '<details class="appendix"><summary>Lane cohorts (partial fragments, not policy evals)</summary>'
        '<p class="note">These are the lane\'s own partial cohorts, sealed while the study ran: they are '
        "fragments of a handful of benchmarks, not policy evaluations, and are not comparable to either "
        "policy matrix above. They are kept for the scaling story only.</p>"
        + _lane_table(
            phase1_models,
            PHASE1_LANE,
            PHASE1_LANE_TITLES,
            "Phase 1 within-recipe cohort (frozen seals)",
            "100 SWE-100 tasks, 123 BFCL, 60 AIME and Terminal-Bench, mean over scored trials. The base row's "
            "Terminal-Bench cell is the full 89-task cohort (250/267); the trained rows ran a two-task diagnostic, "
            "which the denominator shows.",
        )
        + _lane_table(
            phase3_models,
            PHASE3_LANE,
            PHASE3_LANE_TITLES,
            "Phase 3 long-CoT and agentic cohorts (frozen seals)",
            "1,596 IMO-AnswerBench attempts, 480 IMO-ProofBench, 1,000 HealthBench items, 445 TB2.1, "
            "472 SWE-bench Science, 642 SWE-bench Pro V2 and 60 PaperBench grades per model. Scores are the "
            "sealed verdicts, not a rescore; the cohorts never recorded cut-off counts. Unsealed cells keep "
            "their coverage and are marked.",
        )
        + "</details>"
    )
    body = [
        _phone_table(policy_models),
        _score_table(policy_models, "score", "Policy scores", matrix_note, LEGEND),
        _score_table(
            policy_models,
            "coverage",
            "Coverage (graded / attempted)",
            "Denominators for the matrix above. A benchmark can score lightly covered without being wrong: "
            "infrastructure errors are excluded from both the numerator and the denominator.",
        ),
        _score_table(
            policy_models,
            "stop",
            "Cut off by the token limit",
            "Share of graded attempts that hit the reply token cap (131,072 for chat benchmarks, 32,768 per "
            "turn for agent turns). A high share on a weak score usually means the model could not finish, "
            "not that it answered wrongly.",
        ),
        _mrcr_table(policy_models),
        appendix,
    ]
    if pending_models:
        body.insert(
            1,
            '<p class="pendingbox">Awaiting first results: '
            + "; ".join(
                f"<strong>{escape(model['label'])}</strong> — {escape(model['pending'])}" for model in pending_models
            )
            + " Their rows stay empty until their evaluations land; re-running the"
            " generator fills them in.</p>",
        )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(SITE_TITLE)}</title>
<style>{STYLES}</style>
</head>
<body>
<h1>{escape(SITE_TITLE)}</h1>
<p class="lede">Marin-logbooks <a href="https://github.com/marin-community/marin-logbooks/issues/134">#134</a>:
within-recipe agentic SFT data scaling on Snowball, the packed Snowball capstone, and the long-context arms.
Generated from the eval records in storage; nothing here is transcribed from a chat report.</p>
<p class="lede">Last updated <strong>{escape(snapshot["generated_at"])}</strong> ·
site version <code>{escape(site_version)}</code> ·
{len(policy_models)} model rows, {TOTAL_POLICY_EVALS} eval columns per row ({len(BENCHMARKS)} December,
{len(OCTOBER_BENCHMARKS)} October), {len(pending_models)} models awaiting first results.</p>
{"".join(body)}
{_sources(ordered)}
<footer>
Re-generate with <code>rerun.sh</code> from
<code>~/Documents/experiments/active/sftscale134-site</code>; its STATUS.md has the exact command.
Scores are recomputed from archived graded attempts; <code>record.canonical_metrics</code> is empty on this runtime
(marin #13698). Benchmarks the model was not scheduled on are absent, and no cell is ever filled from a report.
</footer>
<script>
document.querySelectorAll("table.sortable").forEach(function (table) {{
  var headerRow = table.tHead.rows[table.tHead.rows.length - 1];
  var body = table.tBodies[0];
  Array.from(headerRow.cells).forEach(function (th) {{
    if (th.classList.contains("model")) return;
    var index = th.cellIndex;
    var ascending = true;
    th.addEventListener("click", function () {{
      var rows = Array.from(body.rows);
      rows.sort(function (a, b) {{
        var x = parseFloat(a.cells[index].dataset.sort || "-1");
        var y = parseFloat(b.cells[index].dataset.sort || "-1");
        if (isNaN(x)) x = -1;
        if (isNaN(y)) y = -1;
        return ascending ? y - x : x - y;
      }});
      ascending = !ascending;
      rows.forEach(function (row) {{ body.appendChild(row); }});
    }});
  }});
}});
</script>
</body>
</html>
"""


def validate_page(page: str) -> None:
    """Check the rendered matrices so a broken table fails the job, not the reader."""
    grids = re.findall(r'<table class="grid sortable">.*?</table>', page, re.S)
    if len(grids) != 6:
        raise ValueError(f"Expected six result matrices, rendered {len(grids)}")
    for grid in grids:
        body = re.search(r"<tbody>(.*?)</tbody>", grid, re.S)
        if body is None:
            raise ValueError("A matrix has no body")
        rows = re.findall(r"<tr>.*?</tr>", body.group(1), re.S)
        if not rows:
            raise ValueError("A matrix body is empty")
        head = len(re.findall(r"<t[hd][\s>]", rows[0]))
        for row in rows:
            if "colspan=" in row:
                continue
            cells = len(re.findall(r"<t[hd][\s>]", row))
            if cells != head:
                raise ValueError(f"Row has {cells} cells against a {head}-cell row: {row[:160]}")
    visible = re.sub(r"<script>.*?</script>", "", page, flags=re.S)
    if re.search(r">(None|nan|NaN)<|\bnan%", visible):
        raise ValueError("Rendered page leaks a missing value")


def build(version: str) -> str:
    """Score every stored result, render the page, and store it beside its inventory document."""
    snapshot = build_snapshot()
    for line in report_lines(snapshot):
        print(line, flush=True)
    page = render_page(snapshot, version)
    validate_page(page)
    _write_text(f"{BUILD_ROOT}/{version}/index.html", page)
    _write_text(f"{BUILD_ROOT}/{version}/inventory.json", json.dumps(snapshot, indent=2) + "\n")
    print(f"built {BUILD_ROOT}/{version}/index.html ({len(page)} bytes)", flush=True)
    return f"{BUILD_ROOT}/{version}/index.html"


def publish(version: str) -> str:
    """Upload the already-built page to the public site bucket."""
    uri = f"{BUILD_ROOT}/{version}/index.html"
    fs, path = url_to_fs(uri)
    with TemporaryDirectory(prefix="sftscale134-site-") as directory:
        local = Path(directory) / "index.html"
        local.write_bytes(fs.cat_file(path))
        site = publish_site(
            local,
            user=SITE_USER,
            slug=SITE_SLUG,
            version=version,
            title=SITE_TITLE,
            summary="#134 Snowball SFT scaling and packed-capstone results under policy marin-2026-12-10",
        )
    print(f"published {site.url}", flush=True)
    return site.url


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inventory", "build", "publish", "probe"))
    parser.add_argument("--version", help="calendar version YYYY.MM.DD[.N] for the stored and published site")
    parser.add_argument("--prefix", nargs="+", help="probe mode: list immediate children under these S3 key prefixes")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    version = args.version or datetime.now(UTC).astimezone(EASTERN).strftime("%Y.%m.%d")
    if args.mode == "probe":
        configure_coreweave_s3()
        with ThreadPoolExecutor(max_workers=8) as pool:
            for stem, children in zip(args.prefix, pool.map(list_child_directories, args.prefix), strict=True):
                print(f"{stem} -> {len(children)}", flush=True)
                for child in children[:6]:
                    print(f"    {child.rsplit('/', 1)[-1]}", flush=True)
        return
    if args.mode == "inventory":
        snapshot = build_snapshot()
        for line in report_lines(snapshot):
            print(line, flush=True)
        payload = json.dumps(snapshot, indent=2) + "\n"
        _write_text(f"{BUILD_ROOT}/inventory.json", payload)
        print(f"inventory_bytes={len(payload)}")
        return
    if args.mode == "build":
        build(version)
        return
    publish(version)


if __name__ == "__main__":
    main()
