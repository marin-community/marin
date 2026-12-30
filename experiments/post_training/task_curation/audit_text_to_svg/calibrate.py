# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Calibrate the pinned vision-language judge on the re-graded #155 crawlshark rows, in region.

The re-grade records one row per attempt with the old and new deterministic grades and the rollout
parquet each attempt came from. This script counts the population from those grades, draws a
teacher-stratified sample, recovers each sampled attempt's transcript from its own rollout parquet, and
runs the shipped grader over it: the stated-constraint prechecks first, and the pinned judge on the
rendered drawing when they hold. A repeat subset is judged twice for self-agreement, and the source's
own reference drawings are judged to confirm they pass.

The judge connection is the approved Together serverless route; its key arrives as the
`TOGETHER_API_KEY` secret file Iris mounts into an in-region job.
"""

import argparse
import collections
import json
import random
import statistics
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from verifyit.spec import spec_to_table

from experiments.post_training.task_curation.audit_text_to_svg.grade import install_rasterizer
from experiments.post_training.task_curation.datasets import seed155_svg_figure as svg_figure
from experiments.post_training.task_curation.datasets import seed155_svg_vl_judge as svg_vl_judge

REGRADE = (
    "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic-v2/regrades/"
    "crawlshark-pr13953-1f47dc69-r4/regrade_results.parquet"
)
SAMPLES = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/audit-text-to-svg/20261228/samples.jsonl"
OUTPUT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/audit-text-to-svg/20261228/vl-calibration/"
JUDGE_BASE_URL = "https://api.together.ai/v1"
JUDGE_SECRET = "TOGETHER_API_KEY"
SEED = 20261228
SAMPLES_PER_TEACHER = 24
VALID_VOTES = frozenset({"PASS", "FAIL"})
"""The votes a judge call casts; an unavailable call casts none."""
REPEAT_ROWS = 32
REFERENCE_ROWS = 32
WORKERS = 8
HAND_READ = 10
ALTERNATE_JUDGE_MODEL = "thinkingmachines/Inkling-2-Small"
"""The other allowlisted vision model on the approved route, kept as the stability comparison."""
REGRADE_COLUMNS = (
    "task_id",
    "teacher",
    "parquet_path",
    "row_index",
    "old_grade",
    "old_outcome",
    "new_grade",
    "new_outcome",
    "new_reason",
    "ink",
    "forbid_text",
    "expected_canvas",
)
TRANSCRIPT = "transcript"


@dataclass(frozen=True)
class Row:
    """One re-graded attempt: its recorded grades and where its transcript lives."""

    task_id: str
    teacher: str
    path: str
    index: int
    before: bool
    passed: bool
    reason: str
    graded: bool = True
    recorded_ink: float | None = None
    prompt: str = ""
    answer: str = ""
    config: dict | None = None

    @property
    def key(self) -> str:
        """One attempt, distinct from other attempts at the same task."""
        return f"{self.path}#{self.index}"


def graded(record: dict, grade: str, outcome: str) -> bool | None:
    """Whether a recorded grade is a pass, or None when the row carries no grade at all."""
    if record[outcome] != "graded" or record[grade] is None:
        return None
    return float(record[grade]) >= 1.0


def read_population(path: str) -> tuple[list[Row], dict]:
    """Every re-graded row, plus per-teacher before/after population counts."""
    with StoragePath(path).open("rb") as handle:
        records = pq.ParquetFile(handle).read(columns=list(REGRADE_COLUMNS)).to_pylist()
    rows = []
    counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for record in records:
        before = graded(record, "old_grade", "old_outcome")
        after = graded(record, "new_grade", "new_outcome")
        rows.append(
            Row(
                task_id=str(record["task_id"]),
                teacher=str(record["teacher"]),
                path=str(record["parquet_path"]),
                index=int(record["row_index"]),
                before=bool(before),
                passed=bool(after),
                graded=after is not None,
                reason=str(record["new_reason"] or ""),
                recorded_ink=float(record["ink"]) if record["ink"] is not None else None,
                config={
                    "canvas": json.loads(record["expected_canvas"] or "null"),
                    "forbid_text": bool(record["forbid_text"]),
                    "min_ink": svg_figure.DEFAULT_MIN_INK,
                },
            )
        )
        counts[rows[-1].teacher]["rows"] += 1
        counts[rows[-1].teacher]["after_verdict" if after is not None else "after_no_verdict"] += 1
        if before is not None:
            counts[rows[-1].teacher]["before_verdict"] += 1
            counts[rows[-1].teacher]["before_pass" if before else "before_fail"] += 1
        counts[rows[-1].teacher]["after_pass" if after else "after_not_pass"] += 1
    return rows, {teacher: dict(count) for teacher, count in sorted(counts.items())}


def transcript_of(path: str, index: int) -> list[dict]:
    """One attempt's transcript, from the row group that holds its row."""
    with StoragePath(path).open("rb") as handle:
        parquet = pq.ParquetFile(handle)
        offset = index
        for group in range(parquet.metadata.num_row_groups):
            rows = parquet.metadata.row_group(group).num_rows
            if offset < rows:
                return json.loads(parquet.read_row_group(group, columns=[TRANSCRIPT]).column(TRANSCRIPT)[offset].as_py())
            offset -= rows
    raise IndexError(f"{path} has no row {index}")


def decoded_strings(value: object) -> list[str]:
    """Every text leaf in a transcript value, after undoing the JSON-in-string encoding it carries."""
    found = []
    stack = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
        elif isinstance(node, str):
            if node.lstrip()[:1] in {"{", "[", '"'}:
                try:
                    stack.append(json.loads(node))
                    continue
                except ValueError:
                    pass
            found.append(node)
    return found


def task_prompt(transcript: list[dict]) -> str:
    """The user prompt the campaign shipped: the transcript's first user message."""
    for message in transcript:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str) and content:
            return content
        if isinstance(content, dict) and content.get("text"):
            return str(content["text"])
        if isinstance(content, list):
            texts = [block["text"] for block in content if isinstance(block, dict) and block.get("text")]
            if texts:
                return "".join(texts)
    return ""


def message_sources(message: dict) -> list[object]:
    """The places a message can carry a drawing: its content, then its tool-call arguments."""
    sources: list[object] = [message.get("content")]
    sources.extend((call.get("function") or {}).get("arguments") for call in message.get("tool_calls") or [])
    return sources


def recover(row: Row) -> Row:
    """The attempt's prompt and the last drawing the transcript shows on a declared canvas.

    A campaign captures the file the agent left, and the agent sees it through its own reads, so the
    latest complete SVG document on a declared canvas is the answer the shipped grader scored.
    """
    transcript = transcript_of(row.path, row.index)
    answer = ""
    for message in reversed(transcript):
        if not isinstance(message, dict):
            continue
        for source in message_sources(message):
            documents = [match.group(0) for text in decoded_strings(source) for match in svg_figure.SVG.finditer(text)]
            parsed = [document for document in documents if svg_figure.canvas(document) is not None]
            if parsed:
                answer = parsed[-1]
                break
        if answer:
            break
    return Row(
        task_id=row.task_id,
        teacher=row.teacher,
        path=row.path,
        index=row.index,
        before=row.before,
        passed=row.passed,
        reason=row.reason,
        recorded_ink=row.recorded_ink,
        prompt=task_prompt(transcript),
        answer=answer,
        config=row.config,
    )


def stratify(rows: list[Row], per_teacher: int) -> list[Row]:
    """An even graded-pass/fail slice per teacher, from a seeded shuffle."""
    chosen: list[Row] = []
    by_teacher: dict[str, list[Row]] = collections.defaultdict(list)
    for row in rows:
        if row.graded:
            by_teacher[row.teacher].append(row)
    for teacher in sorted(by_teacher):
        group = by_teacher[teacher]
        for label in (True, False):
            subset = [row for row in group if row.passed is label]
            random.Random(f"{SEED}-{teacher}-{label}").shuffle(subset)
            chosen.extend(subset[: per_teacher // 2])
    return chosen


def reference_rows(path: str) -> list[Row]:
    """The frozen audit sample's crawlshark reference drawings, each as its own task's answer."""
    with StoragePath(path).open("rb") as handle:
        records = [json.loads(line) for line in handle.read().decode().splitlines() if line.strip()]
    rows = []
    for record in records:
        spec = record.get("spec") or {}
        if record.get("source") != "crawlshark_text_to_svg" or not spec.get("reference_svg"):
            continue
        grader_config = json.loads(((spec.get("grader") or {}).get("env") or {}).get("VERIFY_TASK_CONFIG") or "{}")
        rows.append(
            Row(
                task_id=record["task_id"],
                teacher=record["teacher"],
                path="reference",
                index=int(record["index"]),
                before=True,
                passed=True,
                reason="reference",
                prompt=spec.get("prompt") or "",
                answer=spec["reference_svg"],
                config={
                    "canvas": grader_config.get("canvas"),
                    "forbid_text": bool(grader_config.get("forbid_text")),
                    "min_ink": svg_figure.DEFAULT_MIN_INK,
                },
            )
        )
    return rows


def grade_row(row: Row, section: str, endpoint, workdir: Path) -> dict:
    """One row through the shipped prechecks and, when they hold, the pinned judge."""
    result = {
        "section": section,
        "attempt": row.key,
        "task_id": row.task_id,
        "teacher": row.teacher,
        "recorded_before_pass": row.before,
        "recorded_pass": row.passed,
        "recorded_reason": row.reason,
        "recorded_ink": row.recorded_ink,
        "prompt": row.prompt,
    }
    if not row.answer:
        return {**result, "replay": 0.0, "reward": 0.0, "reason": "no_svg", "judge": None}
    contract = spec_to_table(svg_vl_judge.judge_spec(row.prompt))
    try:
        reward, detail = svg_figure.score(row.answer, row.config or {}, workdir, contract, endpoint)
    except svg_figure.JudgeUnavailable as error:
        return {**result, "replay": None, "reward": None, "reason": "judge_unavailable", "error": str(error)}
    replay = 0.0 if detail["reason"] in PRE_FAILURES else 1.0
    return {
        **result,
        "replay": replay,
        "reward": reward,
        "reason": detail["reason"],
        "ink": detail.get("ink"),
        "answer_chars": len(row.answer),
        "judge": detail.get("judge"),
    }


PRE_FAILURES = frozenset({"no_svg", "no_canvas", "wrong_canvas", "does_not_render", "text_in_drawing", "blank_drawing"})


def run(section: str, rows: list[Row], endpoint, scratch_root: Path) -> list[dict]:
    """Grade one section concurrently; verdicts print as they land."""
    results: list[dict] = []
    lock = threading.Lock()

    def one(item: tuple[int, Row]) -> None:
        index, row = item
        result = grade_row(row, section, endpoint, scratch_root / f"{section}-{index}")
        with lock:
            results.append(result)
            print(
                "ROW "
                + json.dumps(
                    {
                        "section": section,
                        "teacher": row.teacher,
                        "recorded": row.passed,
                        "replay": result.get("replay"),
                        "reward": result.get("reward"),
                        "reason": result.get("reason"),
                        "label": (result.get("judge") or {}).get("label"),
                        "error": str(result.get("error") or "")[:400],
                        "chars": result.get("answer_chars"),
                    }
                ),
                flush=True,
            )

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        list(executor.map(one, enumerate(rows)))
    return results


def summarize(results: list[dict]) -> dict:
    """Replay agreement, per-teacher outcome counts, references, self-agreement and score spread."""
    answers = [result for result in results if result["section"] == "answer"]
    firsts = {result["attempt"]: result for result in answers}
    repeats = {result["attempt"]: result for result in results if result["section"] == "repeat"}
    by_teacher: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for result in answers:
        by_teacher[result["teacher"]][result["reason"]] += 1
    pairs = [
        (attempt, firsts[attempt]["judge"]["label"], repeat["judge"]["label"])
        for attempt, repeat in repeats.items()
        if attempt in firsts
        and (firsts[attempt].get("judge") or {}).get("label")
        and (repeat.get("judge") or {}).get("label")
    ]
    judged = [result for result in answers if (result.get("judge") or {}).get("label")]
    labels = sorted({result["judge"]["label"] for result in judged})
    references = [result for result in results if result["section"] == "reference"]
    return {
        "answers": len(answers),
        "answers_judged": len(judged),
        "answers_unavailable": sum(1 for result in answers if result["reason"] == "judge_unavailable"),
        "replay_agreement": sum(1 for result in answers if result["replay"] == result["recorded_pass"]),
        "ink_agreement": sum(
            1
            for result in answers
            if result.get("ink") is not None
            and result.get("recorded_ink") is not None
            and abs(result["ink"] - result["recorded_ink"]) <= 1e-3
        ),
        "per_teacher": {teacher: dict(sorted(counts.items())) for teacher, counts in sorted(by_teacher.items())},
        "judge_pass_rate": (sum(1 for result in judged if result["reward"] == 1.0) / len(judged)) if judged else None,
        "pass_rate_after_judge": (
            sum(1 for result in answers if result["reward"] == 1.0) / len(answers) if answers else None
        ),
        "median_ink_by_label": {
            label: statistics.median(
                [result.get("ink") or 0.0 for result in judged if result["judge"]["label"] == label]
            )
            for label in labels
        },
        "median_answer_chars_by_label": {
            label: statistics.median(
                [result.get("answer_chars") or 0 for result in judged if result["judge"]["label"] == label]
            )
            for label in labels
        },
        "references": {
            "rows": len(references),
            "passes": sum(1 for result in references if result["reward"] == 1.0),
            "failures": [
                {
                    "task_id": result["task_id"],
                    "reason": result["reason"],
                    "reply": (result.get("judge") or {}).get("reply"),
                }
                for result in references
                if result["reward"] != 1.0
            ],
        },
        "self_agreement": {
            "pairs": len(pairs),
            "agree": sum(1 for _, first, second in pairs if first == second),
            "disagreements": [
                {"attempt": attempt, "first": first, "second": second}
                for attempt, first, second in pairs
                if first != second
            ],
        },
    }


def hand_read(results: list[dict]) -> list[dict]:
    """A few pass and fail verdicts, with the judge's own reply, for a person to read."""
    judged = [result for result in results if result["section"] == "answer" and result.get("judge")]
    passes = [result for result in judged if result["reward"] == 1.0][: HAND_READ // 2]
    fails = [result for result in judged if result["reward"] == 0.0][: HAND_READ - len(passes)]
    return [
        {
            "task_id": result["task_id"],
            "teacher": result["teacher"],
            "prompt": result["prompt"][:600],
            "deterministic": result["reason"],
            "judge_label": result["judge"]["label"],
            "judge_reply": result["judge"]["reply"],
        }
        for result in [*passes, *fails]
    ]


def stability(rows: list[Row], models: list[str], votes: int, endpoint) -> dict:
    """Repeat the same judgement per model, to measure how far a single verdict can be trusted."""
    chosen = rows[: len(rows)] if len(rows) <= 12 else [rows[index] for index in range(0, len(rows), len(rows) // 12)]
    report_rows = []
    for row in chosen:
        contract = spec_to_table(svg_vl_judge.judge_spec(row.prompt))
        workdir = Path("/tmp/vl-stability") / row.task_id.replace(":", "-")
        reward, detail, raster = svg_figure.precheck(row.answer, {"min_ink": svg_figure.DEFAULT_MIN_INK}, workdir)
        if raster is None or reward != 1.0:
            print(f"STABILITY_SKIP {row.task_id} {detail['reason']}", flush=True)
            continue
        labels: dict[str, list[str]] = {}
        for model in models:
            votes_for_model = []
            for _ in range(votes):
                try:
                    verdict = svg_figure.judge_verdict(
                        contract,
                        raster,
                        svg_figure.JudgeEndpoint(endpoint.base_url, endpoint.api_key, model),
                    )
                    votes_for_model.append(verdict["label"])
                except svg_figure.JudgeUnavailable as error:
                    votes_for_model.append(f"unavailable:{error}"[:60])
            labels[model] = votes_for_model
        report_rows.append({"task_id": row.task_id, "teacher": row.teacher, "labels": labels})
        print("STABILITY_ROW " + json.dumps(report_rows[-1]), flush=True)

    def scored_votes(row: dict, model: str) -> list[str]:
        """The PASS/FAIL votes for one row; an unavailable call is not a vote."""
        return [vote for vote in row["labels"][model] if vote in VALID_VOTES]

    summary = {}
    for model in models:
        scored = [row for row in report_rows if scored_votes(row, model)]
        summary[model] = {
            "rows": len(scored),
            "unscored": len(report_rows) - len(scored),
            "unanimous": sum(1 for row in scored if len(set(scored_votes(row, model))) == 1),
            "majority_rate": sum(
                1
                for row in scored
                if collections.Counter(scored_votes(row, model)).most_common(1)[0][1] * 2 > len(scored_votes(row, model))
            ),
        }
    print("STABILITY_SUMMARY " + json.dumps(summary, indent=1), flush=True)
    return summary


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regrade", default=REGRADE)
    parser.add_argument("--samples", default=SAMPLES)
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--per-teacher", type=int, default=SAMPLES_PER_TEACHER)
    parser.add_argument("--repeat-rows", type=int, default=REPEAT_ROWS)
    parser.add_argument("--reference-rows", type=int, default=REFERENCE_ROWS)
    parser.add_argument("--inspect", action="store_true", help="print the input schema and exit")
    parser.add_argument("--report", action="store_true", help="read the written verdicts and print diagnostics")
    parser.add_argument("--stability", action="store_true", help="repeat one judgement per row and model")
    parser.add_argument("--votes", type=int, default=5)
    parser.add_argument("--alternate-model", default=ALTERNATE_JUDGE_MODEL)
    parser.add_argument(
        "--inspect-transcript", type=int, default=None, help="dump the structure of one attempt transcript"
    )
    return parser.parse_args(argv)


def report(results: list[dict]) -> None:
    """Diagnostics for reading the calibration: extraction coverage, references and failed calls."""
    answers = [result for result in results if result["section"] == "answer"]
    print("CROSSTAB recovery against the recorded #13953 verdict")
    counts: dict[tuple[str, str], int] = collections.defaultdict(int)
    for result in answers:
        counts[(result["recorded_reason"] or "pass", result["reason"])] += 1
    for (recorded, replayed), count in sorted(counts.items()):
        print(f"  recorded={recorded:<18} replayed={replayed:<18} n={count}")
    print("JUDGE_CALLS unavailable")
    for result in results:
        if result["reason"] == "judge_unavailable":
            print(f"  {result['section']} {result['task_id']}: {str(result.get('error'))[:400]}")
    print("REFERENCE_FAILURES")
    for result in results:
        if result["section"] == "reference" and result["reward"] != 1.0:
            print(f"  {result['task_id']}: {result['reason']} prompt={result['prompt'][:160]!r}")
            print(f"    reply={str((result.get('judge') or {}).get('reply'))[:600]!r}")
    consistent = [result for result in answers if result["replay"] == result["recorded_pass"]]
    recorded_passes = [result for result in consistent if result["recorded_pass"]]
    judged = [result for result in recorded_passes if (result.get("judge") or {}).get("label")]
    passes = sum(1 for result in judged if result["reward"] == 1.0)
    print(
        "JUDGE_RATES "
        + json.dumps(
            {
                "consistent_rows": len(consistent),
                "recorded_passes_replayed": len(recorded_passes),
                "judged": len(judged),
                "judge_pass": passes,
                "judge_pass_rate": (passes / len(judged)) if judged else None,
            }
        )
    )
    by_teacher: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for result in consistent:
        by_teacher[result["teacher"]][
            "judge_pass" if result["reward"] == 1.0 else ("judge_fail" if result["replay"] == 1.0 else "precheck_fail")
        ] += 1
    for teacher, teacher_counts in sorted(by_teacher.items()):
        print(f"TEACHER_SAMPLE {teacher} " + json.dumps(dict(sorted(teacher_counts.items()))))
    print("REPEAT_DISAGREEMENTS")
    firsts = {result["attempt"]: result for result in answers}
    for result in results:
        if result["section"] != "repeat":
            continue
        first = firsts.get(result["attempt"])
        if not first or not first.get("judge") or not result.get("judge"):
            continue
        if first["judge"]["label"] == result["judge"]["label"]:
            continue
        print(f"  {result['task_id']} {result['attempt']} {first['judge']['label']} -> {result['judge']['label']}")
        print(f"    prompt={first['prompt'][:200]!r}")
        print(f"    first={first['judge']['reply'][-500:]!r}")
        print(f"    second={result['judge']['reply'][-500:]!r}")


def describe_transcript(transcript: object) -> None:
    """Print one transcript's shape, for a person deciding how to recover the answer."""
    print(f"transcript type={type(transcript).__name__}")
    messages = transcript if isinstance(transcript, list) else []
    print(f"messages={len(messages)}")
    for index, message in enumerate(messages[:40]):
        if not isinstance(message, dict):
            print(f"{index} {type(message).__name__} {str(message)[:200]}")
            continue
        content = message.get("content")
        texts = content if isinstance(content, list) else [content]
        shapes = []
        for text in texts:
            if isinstance(text, str):
                shapes.append(f"str({len(text)}) open={'<svg' in text.lower()} close={'</svg>' in text.lower()}")
            elif isinstance(text, dict):
                shapes.append(f"dict keys={sorted(text)} text={str(text.get('text', ''))[:80]}")
            else:
                shapes.append(type(text).__name__)
        for call in message.get("tool_calls") or []:
            arguments = str((call.get("function") or {}).get("arguments") or "")
            shapes.append(
                f"call({len(arguments)}) open={'<svg' in arguments.lower()} close={'</svg>' in arguments.lower()}"
            )
        print(f"{index} role={message.get('role')} keys={sorted(message)} shapes={shapes}")
        print("    " + json.dumps(str(content)[:400]))
        for call in message.get("tool_calls") or []:
            arguments = str((call.get("function") or {}).get("arguments") or "")
            print("    CALL " + json.dumps(arguments[-300:]))


def main(argv: list[str] | None = None) -> None:
    arguments = parse_args(sys.argv[1:] if argv is None else argv)
    if arguments.inspect:
        with StoragePath(arguments.regrade).open("rb") as handle:
            parquet = pq.ParquetFile(handle)
            print("REGRADE " + ",".join(parquet.schema_arrow.names))
            print(
                "FIRST "
                + json.dumps(
                    {
                        key: str(value)[:120]
                        for key, value in parquet.read_row_group(0).slice(0, 1).to_pylist()[0].items()
                    }
                )
            )
        return
    if arguments.report:
        text = (StoragePath(arguments.output) / "verdicts.jsonl").read_bytes().decode()
        report([json.loads(line) for line in text.splitlines() if line.strip()])
        return
    rows, population = read_population(arguments.regrade)
    if arguments.inspect_transcript is not None:
        passing = [row for row in rows if row.passed]
        row = passing[arguments.inspect_transcript]
        print(f"row {row.task_id} teacher={row.teacher} path={row.path} index={row.index}")
        describe_transcript(transcript_of(row.path, row.index))
        return
    install_rasterizer()
    endpoint = svg_figure.JudgeEndpoint(JUDGE_BASE_URL, require_secret(JUDGE_SECRET), svg_vl_judge.JUDGE_MODEL)
    sampled = [recover(row) for row in stratify(rows, arguments.per_teacher)]
    if arguments.stability:
        answered = [row for row in sampled if row.answer]
        stability(answered, [svg_vl_judge.JUDGE_MODEL, arguments.alternate_model], arguments.votes, endpoint)
        return
    references = reference_rows(arguments.samples)[: arguments.reference_rows]
    repeats = sampled[: arguments.repeat_rows]
    print(
        "INPUT "
        + json.dumps(
            {
                "rows": len(rows),
                "teachers": sorted(population),
                "population": population,
                "sampled": len(sampled),
                "sampled_with_answer": sum(1 for row in sampled if row.answer),
                "repeats": len(repeats),
                "references": len(references),
            },
            indent=1,
        ),
        flush=True,
    )
    print(f"judge={svg_vl_judge.judge_pin()}", flush=True)
    print(f"judge_catalog_weights={svg_vl_judge.judge_catalog_weights()}", flush=True)
    scratch_root = Path("/tmp/vl-calibration")
    results = [
        *run("answer", sampled, endpoint, scratch_root),
        *run("repeat", repeats, endpoint, scratch_root),
        *run("reference", references, endpoint, scratch_root),
    ]
    summary = {
        "judge": svg_vl_judge.judge_pin(),
        "judge_catalog_weights": svg_vl_judge.judge_catalog_weights(),
        "population": population,
        **summarize(results),
    }
    root = StoragePath(arguments.output)
    (root / "verdicts.jsonl").write_bytes(("\n".join(json.dumps(result) for result in results) + "\n").encode())
    (root / "summary.json").write_bytes(json.dumps(summary, indent=1).encode())
    print("CALIBRATION_SUMMARY " + json.dumps(summary, indent=1), flush=True)
    for entry in hand_read(results):
        print("HAND_READ " + json.dumps(entry), flush=True)
    print(f"WROTE {arguments.output}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
