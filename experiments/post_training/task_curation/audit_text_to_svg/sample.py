# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze a teacher-stratified sample of the #155 SVG campaign rows, in region.

Scans the campaign's FineStore archives for `evaluation_attempts` rows of `crawlshark/text-to-svg` and
`alea-institute/alea-web-svg`, keeps six passes and six fails per crawlshark teacher plus five of each
for alea, and joins every kept row to its stored attempt record: the TaskSpec the campaign shipped
(prompt, grader source, grader configuration, reference drawing), the agent's captured answer file, the
final message, and the recorded grading detail. Archives written in the older SkyRL schema are read
through `rollout_attempts`. The JSONL it writes is the frozen input to `grade.py`.
"""

import base64
import collections
import gzip
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor

import fsspec
import pyarrow.parquet as pq
from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE, RolloutAttempt
from rigging.filesystem.s3_compat import configure_coreweave_s3

STORE = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic-v2"
CORPUS_PARQUET = (
    "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/seed_tasks.filtered.mode.graded.all.v19.parquet"
)
OUTPUT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/audit-text-to-svg/20261228/samples.jsonl"
CRAWLSHARK = "crawlshark_text_to_svg"
ALEA = "alea_institute_alea_web_svg"
PER_TEACHER = 6
ALEA_PER_OUTCOME = 5
SEED = 20261228
SCAN_LIMIT = 4000
ARCHIVE_WORKERS = 16
HEX_NAME = re.compile(r"[0-9a-f]{64}")
SHARD_TEACHER = re.compile(r"__(?P<teacher>[a-z0-9.\-]+)__[^_]+")
ATTEMPT_COLUMNS = (
    "task_id",
    "source_row",
    "trial",
    "retry",
    "outcome",
    "stop_reason",
    "prompt_tokens",
    "completion_tokens",
)
SAMPLE_COLUMNS = ("doc_id", "grading", "output")
DROPPED = collections.Counter()


def source_of(task_id: str) -> str:
    return task_id.split(":", 1)[0]


def teacher_of(source_row: str) -> str:
    match = SHARD_TEACHER.search(source_row or "")
    return match.group("teacher") if match else "unknown"


def modern_pool(view: ReadView) -> list[dict] | None:
    """Graded target rows from an archive that carries the campaign's evaluation tables."""
    attempts = view.scan("evaluation_attempts", columns=list(ATTEMPT_COLUMNS))
    if attempts is None:
        return None
    rows = [row for row in attempts.to_pylist() if source_of(row["task_id"]) in (CRAWLSHARK, ALEA)]
    if not rows:
        return []
    samples = view.scan("samples", columns=list(SAMPLE_COLUMNS))
    graded = {row["doc_id"]: row for row in ([] if samples is None else samples.to_pylist()) if row["grading"]}
    pool = []
    for row in rows:
        sample = graded.get(row["task_id"])
        if sample is None:
            suffix = row["task_id"].split(":", 1)[-1]
            sample = next((candidate for doc, candidate in graded.items() if suffix in str(doc)), None)
        if sample is None:
            DROPPED[f"{source_of(row['task_id'])}|{teacher_of(row['source_row'])}"] += 1
            continue
        score = sample["grading"].get("score")
        pool.append(
            {
                **row,
                "source": source_of(row["task_id"]),
                "teacher": teacher_of(row["source_row"]),
                "score": score,
                "graded": score is not None,
                "pass": score == 1.0,
                "output": sample["output"],
                "grading": sample["grading"],
                "schema": "campaign",
            }
        )
    return pool


def legacy_pool(view: ReadView) -> list[dict]:
    """Graded target rows from an archive written in the SkyRL rollout schema."""
    attempts = view.scan(ROLLOUT_ATTEMPTS_TABLE)
    if attempts is None:
        return []
    pool = []
    for row in attempts.to_pylist():
        if source_of(row["task_id"]) not in (CRAWLSHARK, ALEA):
            continue
        attempt = RolloutAttempt.model_validate(row)
        if attempt.outcome.status != "scored" or attempt.outcome.reward is None:
            continue
        pool.append(
            {
                "task_id": attempt.task_id,
                "attempt_id": attempt.attempt_id,
                "rollout_id": attempt.rollout_id,
                "source": source_of(attempt.task_id),
                "source_row": (attempt.input_row.identity if attempt.input_row else "") or "",
                "trial": attempt.repetition_index,
                "retry": attempt.retry_index,
                "outcome": attempt.outcome.status,
                "stop_reason": attempt.stop_reason,
                "prompt_tokens": None,
                "completion_tokens": None,
                "teacher": teacher_of(attempt.input_row.identity if attempt.input_row else ""),
                "score": attempt.outcome.reward,
                "graded": attempt.outcome.reward is not None,
                "pass": attempt.outcome.reward == 1.0,
                "output": None,
                "grading": {
                    "method": "campaign:rollouts",
                    "score": attempt.outcome.reward,
                    "reason": attempt.outcome.reason,
                },
                "schema": "rollout",
                "artifacts": [
                    {"path": artifact.path, "uri": artifact.uri, "size": artifact.size_bytes}
                    for artifact in attempt.artifacts
                ],
                "grades": [grade.model_dump() for grade in attempt.grades],
            }
        )
    return pool


def archive_pool(root: str) -> list[dict] | None:
    try:
        view = ReadView(f"s3://{root}")
    except Exception:
        return None
    try:
        pool = modern_pool(view)
    except Exception:
        pool = None
    if pool is None:
        pool = legacy_pool(view)
    return [{**row, "archive": root} for row in pool]


def complete(pool: dict[str, list[dict]], teachers: set[str]) -> bool:
    if len(teachers) < 7:
        return False
    for teacher in teachers:
        passes = sum(1 for row in pool[CRAWLSHARK] if row["teacher"] == teacher and row["pass"])
        fails = sum(1 for row in pool[CRAWLSHARK] if row["teacher"] == teacher and row["graded"] and not row["pass"])
        if passes < PER_TEACHER or fails < PER_TEACHER:
            return False
    alea_pass = sum(1 for row in pool[ALEA] if row["pass"])
    alea_fail = sum(1 for row in pool[ALEA] if row["graded"] and not row["pass"])
    return alea_pass >= ALEA_PER_OUTCOME and alea_fail >= ALEA_PER_OUTCOME


def scan_campaign(archives: list[str]) -> dict[str, list[dict]]:
    pool: dict[str, list[dict]] = {CRAWLSHARK: [], ALEA: []}
    unreadable = 0
    scanned = 0
    seen_teachers: set[str] = set()
    for index in range(0, min(len(archives), SCAN_LIMIT), ARCHIVE_WORKERS):
        batch = archives[index : index + ARCHIVE_WORKERS]
        with ThreadPoolExecutor(max_workers=ARCHIVE_WORKERS) as executor:
            results = list(executor.map(archive_pool, batch))
        scanned += len(batch)
        for rows in results:
            if rows is None:
                unreadable += 1
                continue
            for row in rows:
                pool[source_of(row["task_id"])].append(row)
        seen_teachers = {row["teacher"] for row in pool[CRAWLSHARK]}
        print(
            f"scanned={scanned} unreadable={unreadable} crawlshark={len(pool[CRAWLSHARK])} alea={len(pool[ALEA])}"
            f" teachers={sorted(seen_teachers)}",
            flush=True,
        )
        if complete(pool, seen_teachers):
            break
    return pool


def select(pool: dict[str, list[dict]]) -> list[dict]:
    chosen: list[dict] = []
    crawlshark = pool[CRAWLSHARK]
    for teacher in sorted({row["teacher"] for row in crawlshark}):
        passes = [row for row in crawlshark if row["teacher"] == teacher and row["pass"]]
        fails = [row for row in crawlshark if row["teacher"] == teacher and row["graded"] and not row["pass"]]
        random.Random(f"{SEED}-{teacher}-pass").shuffle(passes)
        random.Random(f"{SEED}-{teacher}-fail").shuffle(fails)
        chosen.extend(passes[:PER_TEACHER])
        chosen.extend(fails[:PER_TEACHER])
    alea = pool[ALEA]
    alea_pass = sorted((row for row in alea if row["pass"]), key=lambda row: row["task_id"])
    alea_fail = sorted((row for row in alea if row["graded"] and not row["pass"]), key=lambda row: row["task_id"])
    random.Random(f"{SEED}-alea-pass").shuffle(alea_pass)
    random.Random(f"{SEED}-alea-fail").shuffle(alea_fail)
    chosen.extend(alea_pass[:ALEA_PER_OUTCOME])
    chosen.extend(alea_fail[:ALEA_PER_OUTCOME])
    return chosen


def recorded_reason(grading: dict) -> str:
    """The shipped grader's own reason string from a stored grading record."""
    detail = grading.get("detail")
    if not detail:
        return "ungraded"
    try:
        payload = json.loads(detail)
    except ValueError:
        return "unreadable_detail"
    for line in str((payload.get("diagnostics") or {}).get("stdout") or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("{"):
            try:
                return str(json.loads(stripped).get("reason") or payload.get("status"))
            except ValueError:
                continue
    return str(payload.get("status") or "unknown")


def svg_strings(value: object, path: str = "") -> list[tuple[str, str]]:
    """Every string in a record that looks like an SVG document, with its JSON path."""
    found: list[tuple[str, str]] = []
    stack: list[tuple[object, str]] = [(value, path)]
    while stack:
        node, where = stack.pop()
        if isinstance(node, dict):
            for key, child in node.items():
                stack.append((child, f"{where}.{key}" if where else str(key)))
        elif isinstance(node, list):
            for index, child in enumerate(node):
                stack.append((child, f"{where}[{index}]"))
        elif isinstance(node, str) and "<svg" in node.lower() and "</svg>" in node.lower():
            found.append((where, node))
    return found


def describe_task(task: dict) -> dict:
    grader = dict(task["grader"])
    reference = None
    for resource in task.get("resources", {}).get("verifier", []):
        source = resource["source"]
        if source["kind"] == "inline_file" and resource["path"].endswith(".svg.gz"):
            reference = gzip.decompress(base64.b64decode(source["content_base64"])).decode()
    events = task["context"]["events"]
    return {
        "task_id": task["id"],
        "prompt": str(events[0].get("content")) if events else "",
        "grader": grader,
        "resource_paths": [resource["path"] for resource in task.get("resources", {}).get("verifier", [])],
        "reference_svg": reference,
        "output_paths": task.get("output_paths"),
        "answer_type": task.get("answer_type"),
        "answer_format": task.get("answer_format"),
        "tags": task.get("tags"),
        "labels": task.get("labels"),
    }


def corpus_specs(filesystem, task_ids: set[str]) -> dict[str, dict]:
    """TaskSpecs from the graded corpus parquet, for rows whose archive carries no TaskSpec."""
    specs: dict[str, dict] = {}
    with filesystem.open(CORPUS_PARQUET.removeprefix("s3://"), "rb") as handle:
        parquet = pq.ParquetFile(handle)
        column = parquet.schema_arrow.get_field_index("TASK_ID")
        assert column >= 0, "the graded corpus has no TASK_ID column"
        for group in range(parquet.metadata.num_row_groups):
            statistics = parquet.metadata.row_group(group).column(column).statistics
            if statistics is not None and statistics.has_min_max:
                if str(statistics.max) < min(task_ids) or str(statistics.min) > max(task_ids):
                    continue
            for row in parquet.read_row_group(group, columns=["TASK_ID", "task_spec"]).to_pylist():
                if row["TASK_ID"] in task_ids:
                    specs[row["TASK_ID"]] = describe_task(json.loads(row["task_spec"]))
            if len(specs) == len(task_ids):
                break
    return specs


def read_campaign_records(archive: str, rows: list[dict]) -> list[dict]:
    view = ReadView(f"s3://{archive}")
    names = view.scan("blobs", columns=["name"]).column("name").to_pylist()
    by_task: dict[str, list[tuple[str, dict]]] = collections.defaultdict(list)
    for name in names:
        if not name.endswith(".json"):
            continue
        payload = view.read_blob(name)
        if not payload:
            continue
        try:
            parsed = json.loads(payload)
        except ValueError:
            continue
        task_id = (parsed.get("task") or {}).get("id") if isinstance(parsed, dict) else None
        if task_id:
            by_task[task_id].append((name, parsed))
    records = []
    for row in rows:
        record = {**row, "archive": archive.removeprefix("s3://")}
        candidates = by_task.get(row["task_id"], [])
        record["attempt_blobs"] = [name for name, _parsed in candidates]
        record["spec"] = describe_task(candidates[0][1]["task"]) if candidates else None
        answers = []
        for name, parsed in candidates:
            for where, text in svg_strings(parsed):
                answers.append({"blob": name, "where": where, "length": len(text), "text": text})
        record["answer_candidates"] = answers
        records.append(record)
    return records


def read_rollout_records(archive: str, rows: list[dict]) -> list[dict]:
    view = ReadView(f"s3://{archive}")
    conversations = view.scan(
        "rollout_conversations", columns=["attempt_id", "rollout_id", "conversation_index", "messages"]
    )
    by_attempt: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for row in ([] if conversations is None else conversations.to_pylist()):
        by_attempt[(row["attempt_id"], row["rollout_id"])].append(row)
    records = []
    for row in rows:
        record = {**row, "archive": archive.removeprefix("s3://")}
        artifacts = record.pop("artifacts", [])
        attempt_id = record.pop("attempt_id")
        rollout_id = record.pop("rollout_id")
        record["spec"] = None
        answers = []
        for artifact in artifacts:
            payload = resolve_artifact(view, artifact)
            if payload:
                answers.append(
                    {
                        "blob": artifact["uri"],
                        "where": "artifact",
                        "length": len(payload),
                        "text": payload.decode("utf-8", "replace"),
                    }
                )
        for conversation in by_attempt.get((attempt_id, rollout_id), []):
            for where, text in svg_strings(
                conversation["messages"], f"conversation[{conversation['conversation_index']}]"
            ):
                answers.append({"blob": f"{attempt_id}/{rollout_id}", "where": where, "length": len(text), "text": text})
        record["answer_candidates"] = answers
        record["attempt_blobs"] = [artifact["uri"] for artifact in artifacts]
        records.append(record)
    return records


def resolve_artifact(view: ReadView, artifact: dict) -> bytes | None:
    uri = artifact.get("uri") or ""
    marker = "finestore://"
    if marker in uri:
        return view.read_blob(uri.split(marker, 1)[1])
    if uri.startswith("s3://"):
        root = view.root
        suffix = uri.removeprefix(root).lstrip("/")
        return view.read_blob(suffix)
    return None


def main() -> None:
    configure_coreweave_s3()
    filesystem = fsspec.filesystem("s3")
    store = STORE.removeprefix("s3://")
    archives = [
        entry for entry in sorted(filesystem.ls(f"{store}/archives")) if HEX_NAME.fullmatch(entry.rsplit("/", 1)[-1])
    ]
    random.Random(SEED).shuffle(archives)
    print(f"archives={len(archives)}", flush=True)
    pool = scan_campaign(archives)
    print(f"dropped_without_sample={dict(DROPPED)}", flush=True)
    chosen = select(pool)
    by_source = collections.Counter(source_of(row["task_id"]) for row in chosen)
    by_teacher = collections.Counter(row["teacher"] for row in chosen if source_of(row["task_id"]) == CRAWLSHARK)
    print(f"selected={len(chosen)} by_source={dict(by_source)} teachers={dict(by_teacher)}", flush=True)
    by_archive: dict[str, list[dict]] = collections.defaultdict(list)
    for row in chosen:
        by_archive[row["archive"]].append(row)
    records = []
    for archive, archive_rows in by_archive.items():
        if any(row["schema"] == "rollout" for row in archive_rows):
            records.extend(read_rollout_records(archive, archive_rows))
        else:
            records.extend(read_campaign_records(archive, archive_rows))
    missing = {record["task_id"] for record in records if not record["spec"]}
    if missing:
        specs = corpus_specs(filesystem, missing)
        for record in records:
            if not record["spec"]:
                record["spec"] = specs.get(record["task_id"])
        print(
            f"corpus_specs_filled={len(missing) - sum(1 for record in records if not record['spec'])} of {len(missing)}",
            flush=True,
        )
    records.sort(key=lambda record: (source_of(record["task_id"]), record["teacher"], record["task_id"]))
    for index, record in enumerate(records):
        record["index"] = index
    lines = [json.dumps(record) for record in records]
    with filesystem.open(OUTPUT.removeprefix("s3://"), "wb") as handle:
        handle.write(("\n".join(lines) + "\n").encode())
    summary = collections.Counter(
        "{}|{}|{}".format(
            source_of(record["task_id"]),
            record["teacher"],
            "pass" if record["pass"] else ("fail" if record["graded"] else "ungraded"),
        )
        for record in records
    )
    print("SAMPLE_SUMMARY " + json.dumps(dict(sorted(summary.items())), indent=1))
    population = collections.Counter()
    reasons = collections.Counter()
    for source, rows in pool.items():
        for row in rows:
            label = "pass" if row["pass"] else ("fail" if row["graded"] else "ungraded")
            population[f"{source}|{row['teacher']}|{label}"] += 1
            reasons[f"{source}|{row['teacher']}|{recorded_reason(row['grading'])}"] += 1
    print("POPULATION_SUMMARY " + json.dumps(dict(sorted(population.items())), indent=1))
    print("REASON_SUMMARY " + json.dumps(dict(sorted(reasons.items())), indent=1))
    with filesystem.open(OUTPUT.replace("samples.jsonl", "population.json"), "wb") as handle:
        handle.write(
            json.dumps(
                {"counts": dict(sorted(population.items())), "reasons": dict(sorted(reasons.items()))}, indent=1
            ).encode()
        )
    print(f"WROTE {OUTPUT} rows={len(records)}")
    print(
        "ANSWER_COVERAGE "
        + json.dumps(
            {
                "rows_with_attempt_blob": sum(1 for record in records if record["attempt_blobs"]),
                "rows_with_svg_candidate": sum(1 for record in records if record["answer_candidates"]),
                "rows_with_reference": sum(1 for record in records if (record["spec"] or {}).get("reference_svg")),
                "missing_spec": sum(1 for record in records if not record["spec"]),
            }
        )
    )


if __name__ == "__main__":
    main()
