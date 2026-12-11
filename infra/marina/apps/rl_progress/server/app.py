# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve RL progress records stored in Postgres."""

import gzip
import json
import math
import re
from collections.abc import Iterable, Iterator
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from finestore.rl.rl_progress import AttemptCompute, AttemptSummary, completed_controls, iris_window_seconds
from marina.http_encoding import API_GZIP_MIN_BYTES, accepts_encoding
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import ProgrammingError

_RETAINED_FIELDS = (
    "issue",
    "gate",
    "gate_result",
    "model",
    "grader_report",
    "is_control",
    "evaluation_data_identity",
    "native_run_id",
    "base_commit",
    "base_preset_version",
    "launch_config",
    "compute",
)
_TRACKER_STATISTIC = re.compile(r"family_mean|mean|family/[^/]+/mean")
_TRACKER_FIELDS = (
    "run_id",
    "native_run_id",
    "attempt_id",
    "label",
    "series",
    "model",
    "user",
    "branch",
    "commit",
    "base_commit",
    "pr_number",
    "dirty",
    "preset_version",
    "is_control",
    "status",
    "issue",
    "iris_job_id",
    "wandb_url",
    "grafana_url",
    "gate",
    "failed_facts",
    "run_date",
    "started_at",
    "completed_at",
    "planned_updates",
    "elapsed_seconds",
    "elapsed_excluding_eval_seconds",
    "optimizer_steps",
    "timing_scope",
    "artifact_uri",
)
_RUNS = text(
    """SELECT run_id, attempt_id,
    CASE WHEN jsonb_typeof(record) = 'object' THEN record - 'grader_report' - 'launch_config'
         ELSE record END AS record,
    COALESCE(record -> 'grader_report' <> 'null'::jsonb, false) AS has_grader_report,
    CASE WHEN :tracker THEN record #> '{launch_config,iris,allocation}' END AS allocation,
    COALESCE(record -> 'launch_config' <> 'null'::jsonb, false) AS has_launch_config
    FROM rl_runs WHERE NOT :tracker OR tracker_imported_at IS DISTINCT FROM imported_at
    ORDER BY run_id, attempt_id"""
)
_TRACKER_VERSION = text("SELECT count(*), max(imported_at) FROM rl_runs")
_TRACKER_ROWS = text(
    """SELECT COALESCE(jsonb_agg(tracker ORDER BY run_id, attempt_id), '[]'::jsonb)
    FROM rl_runs WHERE tracker_imported_at = imported_at"""
)
_STORE_TRACKER = text(
    """UPDATE rl_runs SET record = COALESCE(CAST(:record AS jsonb), record),
    tracker = CAST(:tracker AS jsonb), tracker_imported_at = imported_at
    WHERE run_id = :run_id AND attempt_id = :attempt_id"""
)
_UPSERT = text(
    """INSERT INTO rl_runs (run_id, attempt_id, record, imported_at)
    VALUES (:run_id, :attempt_id, CAST(:record AS jsonb), clock_timestamp())
    ON CONFLICT (run_id, attempt_id) DO UPDATE
      SET imported_at = EXCLUDED.imported_at, record = CASE
        WHEN EXCLUDED.record ->> 'status' = 'running'
          AND rl_runs.record ->> 'status' IN ('succeeded', 'failed') THEN rl_runs.record
        WHEN :older_publication
          AND rl_runs.record -> 'commit' IS NOT NULL
          AND rl_runs.record ->> 'status' IN ('succeeded', 'failed') THEN rl_runs.record || jsonb_build_object(
            'issue', COALESCE(NULLIF(rl_runs.record -> 'issue', 'null'::jsonb), EXCLUDED.record -> 'issue')
          )
        ELSE EXCLUDED.record || (
            SELECT jsonb_object_agg(key, COALESCE(NULLIF(EXCLUDED.record -> key, 'null'::jsonb),
                                                  rl_runs.record -> key, 'null'::jsonb))
            FROM unnest(CAST(:retained_fields AS text[])) AS retained(key)
        )
      END
    RETURNING record"""
)


def migrate(connection: Connection) -> None:
    connection.execute(
        text(
            """
        CREATE TABLE IF NOT EXISTS rl_runs (
            run_id text NOT NULL,
            attempt_id text NOT NULL,
            record jsonb NOT NULL,
            imported_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (run_id, attempt_id)
        )
    """
        )
    )
    connection.execute(
        text(
            "ALTER TABLE rl_runs ADD COLUMN IF NOT EXISTS tracker jsonb, "
            "ADD COLUMN IF NOT EXISTS tracker_imported_at timestamptz"
        )
    )
    connection.execute(
        text(
            "UPDATE rl_runs SET tracker_imported_at = NULL "
            "WHERE tracker_imported_at IS NOT NULL AND NOT (tracker ?| ARRAY['compute', 'error'])"
        )
    )
    projections = [
        {
            "run_id": record["run_id"],
            "attempt_id": record["attempt_id"],
            "record": None,
            "tracker": json.dumps(record, allow_nan=False),
        }
        for record, _ in _records(connection, tracker=True)
    ]
    if projections:
        connection.execute(_STORE_TRACKER, projections)


def _validated_record(row) -> tuple[dict, AttemptSummary]:
    record = row["record"]
    if isinstance(record, dict) and record.get("issue") == "opted_out":
        record = {**record, "issue": None}
    summary = AttemptSummary.model_validate_json(json.dumps(record, allow_nan=False), strict=True)
    if (summary.run_id, summary.attempt_id) != (row["run_id"], row["attempt_id"]):
        raise ValueError("Stored key disagrees with the record identity")
    return record, summary


def _tracker_record(record: dict, summary: AttemptSummary, allocation: object) -> dict:
    result = {field: record[field] for field in _TRACKER_FIELDS if field in record}
    compute = summary.compute
    if compute is None:
        iris_seconds = iris_window_seconds(summary.started_at, summary.completed_at)
        training_seconds = None
        if (
            iris_seconds is not None
            and summary.elapsed_seconds is not None
            and math.isclose(summary.elapsed_seconds, iris_seconds, rel_tol=0, abs_tol=0.001)
        ):
            training_seconds = summary.elapsed_excluding_eval_seconds
        compute = AttemptCompute.from_allocation(
            allocation, reserved_seconds=iris_seconds, training_seconds=training_seconds
        )
    result["compute"] = compute.model_dump(mode="json", exclude={"step_gpu_hours"}) if compute else None
    result["evaluations"] = [
        {"run": evaluation.get("run"), "evaluation_score": evaluation["evaluation_score"]}
        for evaluation in record.get("evaluations", ())
        if (score := evaluation.get("evaluation_score"))
        and score["final"]
        and _TRACKER_STATISTIC.fullmatch(score["statistic"])
    ]
    if report := record.get("gate_result"):
        result["gate_result"] = {
            field: report[field] for field in ("verdict", "effect", "reason", "replicates", "invariants")
        }
        result["gate_result"]["comparisons"] = [row for row in report["comparisons"] if row["role"] != "slice"]
    return result


def _records(connection: Connection, *, tracker: bool) -> Iterator[tuple[dict, AttemptSummary | None]]:
    for row in connection.execute(_RUNS, {"tracker": tracker}).mappings():
        try:
            record, summary = _validated_record(row)
        except (ValidationError, ValueError) as error:
            reason = (
                "; ".join(
                    f"{'.'.join(map(str, item['loc']))}: {item['type']}" for item in error.errors(include_input=False)
                )
                if isinstance(error, ValidationError)
                else str(error)
            )
            yield {"run_id": row["run_id"], "attempt_id": row["attempt_id"], "error": reason}, None
            continue
        if tracker:
            record = _tracker_record(record, summary, row["allocation"])
        record["has_grader_report"] = row["has_grader_report"]
        record["has_launch_config"] = row["has_launch_config"]
        yield record, summary


def _listing(entries: Iterable[tuple[dict, AttemptSummary | None]], *, tracker: bool) -> dict:
    records = []
    summaries = []
    skipped = []
    for record, summary in entries:
        if "error" in record and summary is None:
            skipped.append(record)
            continue
        if summary is not None:
            summaries.append(summary)
        elif record.get("is_control"):
            summaries.append(AttemptSummary.model_construct(**record))
        if tracker:
            record.pop("base_commit", None)
        records.append(record)
    controls = {(summary.run_id, summary.attempt_id) for summary in completed_controls(summaries)}
    for record in records:
        record["is_main_control"] = (record["run_id"], record["attempt_id"]) in controls
    return {"runs": records, "skipped_records": skipped}


def create_api(services):
    api = FastAPI()
    engine = services.engine()
    cache_lock = Lock()
    cached: tuple[str, bytes, bytes | None] | None = None

    @api.post("/runs")
    def publish(record: dict[str, Any]) -> dict:
        older_publication = "evaldash_run_ids" in record and "commit" not in record
        record.pop("evaldash_run_ids", None)
        try:
            encoded = json.dumps(record, allow_nan=False)
            summary = AttemptSummary.model_validate_json(encoded, extra="forbid")
        except ValidationError as error:
            raise HTTPException(
                422, detail=error.errors(include_input=False, include_context=False, include_url=False)
            ) from error
        except ValueError as error:
            raise HTTPException(422, detail=str(error)) from error
        try:
            with engine.begin() as connection:
                # Assign import times in commit order across publisher processes.
                connection.execute(text("LOCK TABLE rl_runs IN SHARE ROW EXCLUSIVE MODE"))
                incoming = summary.model_dump(mode="json")
                if older_publication:
                    del incoming["commit"]
                stored = connection.execute(
                    _UPSERT,
                    {
                        "run_id": summary.run_id,
                        "attempt_id": summary.attempt_id,
                        "record": json.dumps(incoming, allow_nan=False),
                        "older_publication": older_publication,
                        "retained_fields": list(_RETAINED_FIELDS),
                    },
                ).scalar_one()
                repaired = dict(stored)
                for field in _RETAINED_FIELDS:
                    if incoming.get(field) is None:
                        try:
                            json.dumps(repaired.get(field), allow_nan=False)
                        except ValueError:
                            repaired[field] = None
                try:
                    summary = AttemptSummary.model_validate_json(json.dumps(repaired, allow_nan=False), strict=True)
                except ValidationError as error:
                    invalid = {item["loc"][0] for item in error.errors() if item["loc"]}
                    for field in _RETAINED_FIELDS:
                        if field in invalid and incoming.get(field) is None:
                            repaired[field] = None
                    summary = AttemptSummary.model_validate_json(json.dumps(repaired, allow_nan=False), strict=True)
                normalized = summary.model_dump(mode="json")
                if "commit" not in stored:
                    del normalized["commit"]
                iris = (summary.launch_config or {}).get("iris")
                allocation = iris.get("allocation") if isinstance(iris, dict) else None
                tracker = _tracker_record(normalized, summary, allocation)
                tracker["has_grader_report"] = summary.grader_report is not None
                tracker["has_launch_config"] = summary.launch_config is not None
                connection.execute(
                    _STORE_TRACKER,
                    {
                        "run_id": summary.run_id,
                        "attempt_id": summary.attempt_id,
                        "record": json.dumps(normalized, allow_nan=False) if normalized != stored else None,
                        "tracker": json.dumps(tracker, allow_nan=False),
                    },
                )
                if older_publication:
                    response = {key: normalized.get(key, incoming.get(key)) for key in record}
                    groups = (
                        response.get("evaluations") or (),
                        (response.get("gate_result") or {}).get("comparisons") or (),
                    )
                    for group in groups:
                        for comparison in group:
                            comparison.pop("evaluation_score", None)
                else:
                    response = normalized
        except ProgrammingError as error:
            details = error.orig.args[0]
            if not isinstance(details, dict) or details.get("C") not in {"22P02", "22P05"}:
                raise
            raise HTTPException(422, detail="Record contains text PostgreSQL cannot store as JSON.") from error
        return response

    @api.get("/runs")
    def runs(request: Request, tracker: bool = False):
        if not tracker:
            with engine.connect() as connection:
                return _listing(_records(connection, tracker=False), tracker=False)
        nonlocal cached
        with cache_lock, engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
            count, imported_at = connection.execute(_TRACKER_VERSION).one()
            tag = f'"{services.version}-{count}-{imported_at.isoformat() if imported_at else "empty"}"'
            headers = {"ETag": f"W/{tag}", "Cache-Control": "private, no-cache", "Vary": "Accept-Encoding"}
            candidates = request.headers.get("if-none-match", "").split(",")
            if any(value.strip().removeprefix("W/") in ("*", tag) for value in candidates):
                return Response(status_code=304, headers=headers)
            if cached is None or cached[0] != tag:
                aggregate = connection.execute(_TRACKER_ROWS).scalar_one()
                stored = [(record, None) for record in aggregate]
                if len(stored) != count:
                    stored.extend(_records(connection, tracker=True))
                    stored.sort(key=lambda entry: (entry[0]["run_id"], entry[0]["attempt_id"]))
                listing = _listing(stored, tracker=True)
                body = json.dumps(listing, separators=(",", ":")).encode()
                zipped = gzip.compress(body, compresslevel=6, mtime=0) if len(body) > API_GZIP_MIN_BYTES else None
                cached = (tag, body, zipped)
            _, body, zipped = cached
        if zipped is not None and accepts_encoding(request.headers.get("accept-encoding", ""), "gzip"):
            body = zipped
            headers["Content-Encoding"] = "gzip"
        return Response(body, media_type="application/json", headers=headers)

    @api.get("/attempt")
    def attempt(run_id: str, attempt_id: str):
        with engine.connect() as connection:
            row = (
                connection.execute(
                    text(
                        """SELECT run_id, attempt_id,
                    CASE WHEN jsonb_typeof(record) = 'object' THEN record - 'grader_report' - 'launch_config'
                         ELSE record END AS record
                    FROM rl_runs WHERE run_id = :run_id AND attempt_id = :attempt_id"""
                    ),
                    {"run_id": run_id, "attempt_id": attempt_id},
                )
                .mappings()
                .one_or_none()
            )
        if row is None:
            raise HTTPException(404, detail="No record for this attempt")
        try:
            record, _ = _validated_record(row)
        except ValueError as error:
            raise HTTPException(422, detail="Stored attempt failed validation") from error
        return record

    @api.get("/configuration")
    def configuration(run_id: str, attempt_id: str):
        with engine.connect() as connection:
            config = connection.execute(
                text(
                    "SELECT record -> 'launch_config' FROM rl_runs WHERE run_id = :run_id AND attempt_id = :attempt_id"
                ),
                {"run_id": run_id, "attempt_id": attempt_id},
            ).scalar_one_or_none()
        if config is None:
            raise HTTPException(404, detail="No configuration recorded for this attempt")
        return config

    @api.get("/graders")
    def graders(run_id: str, attempt_id: str):
        with engine.connect() as connection:
            row = (
                connection.execute(
                    text(
                        "SELECT record ->> 'label' AS label, record -> 'grader_report' AS report "
                        "FROM rl_runs WHERE run_id = :run_id AND attempt_id = :attempt_id"
                    ),
                    {"run_id": run_id, "attempt_id": attempt_id},
                )
                .mappings()
                .one_or_none()
            )
        if row is None:
            raise HTTPException(404, detail="Unknown native attempt")
        return dict(row)

    return api
