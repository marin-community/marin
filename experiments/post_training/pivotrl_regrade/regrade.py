# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regrade Mochi's PivotRL sampling archives with NeMo Gym's current pivot verifiers.

Each archive part becomes one Parquet file of per-trial verdicts beside the verdict the archive stored, and the run
ends with one per-candidate table. The verifiers are NVIDIA's own code (``nemo_gym/``):

- SWE: ``swe_pivot`` in binary mode (tool category, target, argument similarity at 0.8). The tool-category match,
  the PivotRL paper's criterion, is recorded beside it.
- Function calling and conversational: the argument comparator at the upstream word-count threshold of 0.1.
- Terminal: ``terminus_judge`` passes a reply whose keystroke similarity reaches 0.95 and sends the rest to an LLM
  equivalence judge. This job applies the string step and marks the rest as awaiting that judge.
"""

import importlib.util
import io
import json
import logging
import sys
import types
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import click
import pyarrow as pa
import pyarrow.parquet as pq
import zstandard
from evalrecords.rollout_results import ARCHIVE_SAMPLES_TABLE, terminal_attempts
from finestore.reader import ReadView
from pydantic import BaseModel
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3

logger = logging.getLogger(__name__)

NEMO_GYM = Path(__file__).parent / "nemo_gym"
SAMPLE_COLUMNS = ("doc_id", "doc", "extracted", "grading", "trial_id")
SWE_SIMILARITY_FULL_CREDIT = 0.8
ARGUMENT_WORD_COUNT_THRESHOLD = 0.1
TERMINAL_STRING_THRESHOLD = 0.95
TERMINAL_FAMILY = "terminal_pivot"
SWE_FAMILY = "swe_pivot"
AWAITS_JUDGE = "awaits_llm_judge"
"""A terminal reply below the string threshold, which ``terminus_judge`` sends to its LLM equivalence judge."""
TERMINAL_ZERO_REASONS = frozenset({"unparsed_reply", "task_incomplete", "no_output"})
"""Stored outcomes that ``terminus_judge`` also scores 0 before any similarity: schema and task-completion checks."""
SERVER_BASES = (
    "BaseResourcesServerConfig",
    "BaseRunRequest",
    "BaseVerifyRequest",
    "BaseVerifyResponse",
    "SimpleResourcesServer",
)
COUNT_COLUMNS = ("scored", "stored_passed", "nemo_passed", "nemo_awaits_judge", "tool_category_passed")


@dataclass(frozen=True)
class Verdict:
    """One trial under the stored grader and under NeMo Gym's."""

    family: str
    part: str
    doc_id: str
    source_row: str
    trial_id: str
    stored_score: float
    nemo_reward: float | None
    nemo_reason: str
    similarity: float | None
    tool_category_match: bool | None


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def nemo_modules() -> tuple[ModuleType, ModuleType]:
    """Load NeMo Gym's SWE pivot and argument-comparison verifiers.

    ``swe_pivot`` imports ``nemo_gym`` only for its server classes; its verification functions are pure, so the
    server bases are stood in by empty models.
    """
    runtime = types.ModuleType("nemo_gym.server_runtime")
    for base in SERVER_BASES:
        setattr(runtime, base, type(base, (BaseModel,), {"model_config": {"extra": "allow"}}))
    utils = types.ModuleType("nemo_gym.utils")
    utils.is_nemo_gym_fastapi_entrypoint = lambda *args, **kwargs: False
    sys.modules.update(
        {"nemo_gym": types.ModuleType("nemo_gym"), "nemo_gym.server_runtime": runtime, "nemo_gym.utils": utils}
    )
    return (
        _load("nemo_gym_swe_pivot", NEMO_GYM / "swe_pivot_app.py"),
        _load("nemo_gym_verification_utils", NEMO_GYM / "verification_utils.py"),
    )


def reply_calls(extracted: str | None) -> list[dict[str, str]]:
    """The reply's function calls as NeMo ``function_call`` items; empty when the reply holds none."""
    if extracted is None:
        return []
    try:
        calls = json.loads(extracted)
    except ValueError:
        return []
    if not isinstance(calls, list):
        return []
    items = []
    for call in calls:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict) or not isinstance(function.get("arguments"), str):
            return []
        items.append({"type": "function_call", "name": function["name"], "arguments": function["arguments"]})
    return items


def swe_verdict(
    swe: ModuleType, expected: dict[str, Any], calls: list[dict[str, str]]
) -> tuple[float, str, float | None, bool | None]:
    """``swe_pivot``'s binary cascade on the reply's first function call: reward, reason, similarity, category."""
    if not calls:
        return 0.0, "model_output_invalid", None, None
    e_name, e_cat, e_args = swe.extract_tool_info(expected)
    r_name, r_cat, r_args = swe.extract_tool_info(calls[0])
    if not swe.verify_tool_name_match(r_name, r_cat, e_name, e_cat):
        return 0.0, "tool_name_mismatch", None, False
    # Upstream ``verify`` scores any exception from its checks 0 as ``unknown_error``; arguments that parse to a
    # non-object (``null``, a list) raise there.
    try:
        target_match = swe.verify_target_match(r_cat, r_args, e_cat, e_args)
        similarity = swe.compute_argument_similarity(r_cat, r_args, e_cat, e_args) if target_match else None
    except Exception:
        return 0.0, "unknown_error", None, True
    if not target_match:
        return 0.0, "target_mismatch", None, True
    assert similarity is not None
    if similarity < SWE_SIMILARITY_FULL_CREDIT:
        return 0.0, "similarity_below_threshold", similarity, True
    return 1.0, "none", similarity, True


def argument_verdict(
    utils: ModuleType, comparator: Any, expected: dict[str, Any], calls: list[dict[str, str]]
) -> tuple[float, str]:
    """The argument comparator's reward and category for the reply."""
    if expected["type"] == "function_call_batch":
        expected_action = utils.FunctionCallBatchAction.model_validate(expected)
    else:
        expected_action = utils.FunctionCallAction.model_validate(expected)
    if not calls:
        actual: Any = utils.MessageAction(type="message", content="")
    elif len(calls) == 1:
        actual = utils.FunctionCallAction.model_validate(calls[0])
    else:
        actual = utils.FunctionCallBatchAction(type="function_call_batch", calls=calls)
    result = comparator.compare_action(expected_action, actual)
    return float(result.reward), str(result.category.name).lower()


def terminal_verdict(detail: dict[str, Any]) -> tuple[float | None, str, float | None]:
    """``terminus_judge``'s deterministic steps from the stored Terminus grade."""
    reason = detail.get("reason", "no_output")
    if reason in TERMINAL_ZERO_REASONS:
        return 0.0, reason, None
    similarity = float(detail["similarity"])
    if similarity >= TERMINAL_STRING_THRESHOLD:
        return 1.0, "string_similarity", similarity
    return None, AWAITS_JUDGE, similarity


def expected_actions(candidates: str) -> list[dict[str, Any] | None]:
    """Each candidate row's expected function-call action, in file order."""
    fs, path = filesystem_for(candidates)
    with fs.open(path, "rb") as raw:
        lines = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8")
        return [json.loads(line).get("expected_action") for line in lines]


def candidate_counts(verdicts: list[Verdict]) -> list[dict[str, Any]]:
    """Per-candidate trial counts under each grader."""
    counts: dict[str, dict[str, Any]] = {}
    for verdict in verdicts:
        row = counts.setdefault(
            verdict.doc_id,
            {
                "family": verdict.family,
                "part": verdict.part,
                "doc_id": verdict.doc_id,
                "source_row": verdict.source_row,
                **dict.fromkeys(COUNT_COLUMNS, 0),
            },
        )
        row["scored"] += 1
        row["stored_passed"] += verdict.stored_score == 1
        row["nemo_passed"] += verdict.nemo_reward == 1
        row["nemo_awaits_judge"] += verdict.nemo_reward is None
        row["tool_category_passed"] += bool(verdict.tool_category_match)
    return list(counts.values())


def regrade_part(
    family: str, part: str, archive: str, candidates: str, output: str, limit: int | None
) -> list[dict[str, Any]]:
    """Write one part's per-trial verdicts and return its per-candidate counts."""
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    swe, utils = nemo_modules()
    comparator = utils.ActionComparator(
        config=utils.ToolCallComparatorConfig(word_count_similarity_threshold=ARGUMENT_WORD_COUNT_THRESHOLD)
    )
    expected = expected_actions(candidates) if family != TERMINAL_FAMILY else []
    reader = ReadView(archive)
    trials = {
        (f"{row['dataset']}/{row['trial']}/{row['retry']}", row["task_id"]) for row in terminal_attempts(reader).values()
    }
    verdicts: list[Verdict] = []
    for row in reader.iter_rows(ARCHIVE_SAMPLES_TABLE, columns=list(SAMPLE_COLUMNS)):
        if (row["trial_id"], row["doc_id"]) not in trials or row["grading"]["score"] is None:
            continue
        source_row = json.loads(row["doc"])["source"]
        similarity = category = None
        if family == TERMINAL_FAMILY:
            reward, reason, similarity = terminal_verdict(json.loads(row["grading"]["detail"]).get("detail") or {})
        else:
            action = expected[int(source_row.rsplit(":", 1)[1])]
            assert action is not None, source_row
            calls = reply_calls(row["extracted"])
            if family == SWE_FAMILY:
                reward, reason, similarity, category = swe_verdict(swe, action, calls)
            else:
                reward, reason = argument_verdict(utils, comparator, action, calls)
        verdicts.append(
            Verdict(
                family=family,
                part=part,
                doc_id=row["doc_id"],
                source_row=source_row,
                trial_id=row["trial_id"],
                stored_score=float(row["grading"]["score"]),
                nemo_reward=reward,
                nemo_reason=reason,
                similarity=similarity,
                tool_category_match=category,
            )
        )
        if limit is not None and len(verdicts) >= limit:
            break
    fs, path = filesystem_for(f"{output}/trials/{family}/{part}.parquet")
    fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)
    with fs.open(path, "wb") as sink:
        pq.write_table(pa.Table.from_pylist([asdict(verdict) for verdict in verdicts]), sink, compression="zstd")
    counts = candidate_counts(verdicts)
    logger.info("%s/%s: %d trials, %d candidates", family, part, len(verdicts), len(counts))
    return counts


@click.command()
@click.option("--samples", required=True, help="Root of the per-corpus sampling archives.")
@click.option("--candidates", required=True, help="Root of the prepared candidate files the corpora were built from.")
@click.option("--output", required=True, help="Where the per-trial and per-candidate tables go.")
@click.option("--family", "families", multiple=True, required=True)
@click.option("--workers", type=int, required=True)
@click.option("--limit", type=int, default=None, help="Regrade only the first N trials of each part.")
def main(samples: str, candidates: str, output: str, families: tuple[str, ...], workers: int, limit: int | None) -> None:
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    fs, root = filesystem_for(samples)
    jobs = []
    for family in families:
        for entry in sorted(fs.ls(f"{root}/{family}", detail=False)):
            part = entry.rstrip("/").rsplit("/", 1)[1]
            jobs.append(
                (family, part, f"{samples}/{family}/{part}", f"{candidates}/{family}/{part}.jsonl.zst", output, limit)
            )
    logger.info("regrading %d archive parts with %d workers", len(jobs), workers)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(regrade_part, *job) for job in jobs]
        rows = [row for future in futures for row in future.result()]
    out_fs, out_path = filesystem_for(f"{output}/candidates.parquet")
    with out_fs.open(out_path, "wb") as sink:
        pq.write_table(pa.Table.from_pylist(rows), sink, compression="zstd")
    summary: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        summary[row["family"]]["candidates"] += 1
        for key in COUNT_COLUMNS:
            summary[row["family"]][key] += row[key]
    with out_fs.open(f"{out_path.rsplit('/', 1)[0]}/summary.json", "w") as sink:
        json.dump(summary, sink, indent=1)
    for family, counts in summary.items():
        logger.info("SUMMARY %s %s", family, json.dumps(counts))


if __name__ == "__main__":
    main()
