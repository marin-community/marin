# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project trainer sessions and published evaluation records onto checkpoint series."""

import hashlib
import json
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import pyarrow as pa
from evalrecords.eval_measurements import measurement_from_record
from evalrecords.records import EvalRunRecord, RunStatus, evaluation_identity, read_record
from finestore.rl.rl_progress import Comparison, ComparisonRole, EvalPoint
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.rl_scoring import score_answers, score_membership, score_slices

_SCORE_DIR = "checkpoint-scores"
_MINI_LITE = frozenset(
    "gpqa-diamond supergpqa-2500 longbench-v2 livecodebench-sample simpleqa-verified multichallenge "
    "physics-verified ifbench genomeqa facts-grounding-v2 tb2 ot-tblite ds-1000 swebench-multilingual "
    "swebench-pro-hard swebench-science".split()
)
_FULL_MINI = _MINI_LITE | {
    "arc-agi-2",
    "imo-answerbench",
    "imo-proofbench",
    "pdbthink",
    "frontierscience-olympiad",
    "frontierscience-research",
    "mrcr",
}


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def answer_points(
    suite: str,
    step: int,
    session: pa.Table,
    *,
    protocol: object,
    expected_tasks: str,
    tasks_match: bool,
    truncated: float | None,
    expected: int,
    status_rows: list[Comparison] | None = None,
) -> list[EvalPoint]:
    slices = score_slices(session)
    points = []
    n_scored = sum(session["scored"].to_pylist())
    for key, value in score_answers(session).items():
        statistic = key.removeprefix(suite + "/")
        rows = slices.get(key, ())
        if status_rows is not None:
            status_rows.append(
                Comparison(
                    metric=f"{suite}@{step}/{statistic}",
                    role=ComparisonRole.SLICE,
                    run=value,
                    n_run=1,
                    n_control=0,
                    tasks=len({row["task_id"] for row in rows}) if rows else None,
                )
            )
        if statistic in {"attempted", "scored", "scored_fraction", "aai_category_weight_coverage"} or statistic.endswith(
            "/weight"
        ):
            continue
        benchmark, _, metric = statistic.rpartition("/")
        points.append(
            EvalPoint(
                suite=suite,
                benchmark=benchmark or None,
                metric=metric,
                step=step,
                value=value,
                n_scored=len(rows) if benchmark else n_scored,
                n_expected=None if benchmark else expected,
                comparability=(
                    _digest((expected_tasks, protocol, score_membership(session, statistic))) if tasks_match else None
                ),
                truncated=None if benchmark else truncated,
            )
        )
    return points


class EvalRound(NamedTuple):
    step: int
    final: bool
    records: dict[str, EvalRunRecord | None]


def attempt_eval_records(
    run_output: str,
    attempt_id: str,
    cache: dict[str, EvalRunRecord] | None = None,
) -> list[EvalRound]:
    """Resolve evaluation records indexed by the attempt's score receipts."""
    cached = {} if cache is None else cache
    root = StoragePath(run_output) / _SCORE_DIR
    rounds = []
    for final, folder in [(False, root), (True, root / "final")]:
        for path in (folder / attempt_id / "[0-9]*.json").glob():
            step = path.name.removesuffix(".json")
            if not step.isdecimal():
                continue
            try:
                receipt = json.loads(path.read_text())
            except (FileNotFoundError, ValueError):
                continue
            scores = receipt.get("scores") if isinstance(receipt, dict) else None
            rows = {
                name: row.get("record_path") if isinstance(row, dict) else None
                for name, row in (scores.items() if isinstance(scores, dict) else ())
            }
            rounds.append((int(step), final, rows))

    def load(path: str) -> tuple[str, EvalRunRecord | None]:
        try:
            return path, read_record(path)
        except (OSError, ValueError):
            return path, None

    paths = {path for _, _, rows in rounds for path in rows.values() if isinstance(path, str)}
    missing = paths - cached.keys()
    records = {path: cached[path] for path in paths - missing}
    if missing:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for path, record in pool.map(load, missing):
                if record is not None:
                    records[path] = record
                    if record.status is RunStatus.SUCCEEDED:
                        cached[path] = record
    return [
        EvalRound(
            step, final, {name: records.get(path) if isinstance(path, str) else None for name, path in rows.items()}
        )
        for step, final, rows in rounds
    ]


def _record_point(record: EvalRunRecord, step: int, final: bool) -> EvalPoint:
    measured = measurement_from_record(record)
    coverage = measured.coverage if measured is not None else None
    return EvalPoint(
        suite=record.version or record.evaluation.name,
        panel="final" if final else None,
        benchmark=record.evaluation.name,
        metric=measured.metric if measured else "score",
        step=step,
        value=measured.value if measured and record.status is RunStatus.SUCCEEDED else None,
        n_scored=coverage.n_scored if coverage else None,
        n_expected=coverage.n_attempted if coverage else None,
        truncated=next(
            (value for metrics in record.metrics.values() if (value := metrics.get("length_stop_fraction")) is not None),
            None,
        ),
        comparability=_digest(evaluation_identity(record.evaluation)),
        record=record.run_id,
    )


def record_points(rounds: Iterable[EvalRound], attempt_id: str, native_run_id: str) -> list[EvalPoint]:
    """Project benchmark scores and pool the complete members of each checkpoint round."""
    groups: dict[tuple[str, bool], dict[int, dict[str, EvalPoint]]] = {}
    missing = {}
    for step, final, records in rounds:
        unplaced = set()
        observed = set()
        for name, record in records.items():
            ref = record.rl_attempt if record else None
            if (
                record is None
                or ref is None
                or (ref.run_id, ref.attempt_id, ref.step) != (native_run_id, attempt_id, step)
            ):
                unplaced.add(name)
                continue
            point = _record_point(record, step, final)
            observed.add(point.suite)
            groups.setdefault((point.suite, final), {}).setdefault(step, {})[record.evaluation.name] = point
        missing[step, final] = unplaced, observed

    points = []
    known_members = {(final, name) for (_, final), steps in groups.items() for rows in steps.values() for name in rows}
    for (suite, final), steps in groups.items():
        # Carry each member's last observed protocol across incomplete steps.
        identities = {
            name: point.comparability for _, rows in sorted(steps.items(), reverse=True) for name, point in rows.items()
        }
        panel_suites = {name for name, finished in groups if finished == final}
        for (step, finished), (absent, observed) in missing.items():
            if finished != final:
                continue
            permitted = observed or panel_suites
            named = absent & identities.keys()
            if named or not observed or suite in observed:
                steps.setdefault(step, {})
            if permitted == {suite}:
                for name in absent:
                    if (final, name) not in known_members:
                        identities.setdefault(name, None)
        for step, rows in sorted(steps.items()):
            points.extend(rows.values())
            complete = [point.value for point in rows.values() if point.complete and point.value is not None]
            identities.update({name: point.comparability for name, point in rows.items()})
            points.append(
                EvalPoint(
                    suite=suite,
                    suite_name=(
                        ("Full mini" if final else "Mini-lite")
                        if identities.keys() == (_FULL_MINI if final else _MINI_LITE)
                        else None
                    ),
                    panel="final" if final else None,
                    metric="benchmark_mean",
                    step=step,
                    value=sum(complete) / len(complete) if complete else None,
                    n_scored=len(complete),
                    n_expected=len(identities),
                    comparability=_digest((final, identities)),
                )
            )
    if not groups:
        points.extend(
            EvalPoint(suite="Evaluation", metric="benchmark_mean", step=step, value=None) for step, _ in missing
        )
    return points
