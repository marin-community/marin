# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve RL progress records stored in Postgres."""

import json
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from finestore.rl.rl_progress import AttemptSummary, completed_controls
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
)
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
    "elapsed_excluding_eval_seconds",
    "optimizer_steps",
    "timing_scope",
    "artifact_uri",
)
_RUNS = text(
    """SELECT run_id, attempt_id,
    CASE WHEN jsonb_typeof(record) <> 'object' THEN record
         WHEN :tracker AND COALESCE(jsonb_typeof(record -> 'evaluations'), 'array') = 'array'
             THEN (record - ARRAY['grader_report', 'launch_config', 'evaluations'])
             || jsonb_build_object('evaluations', jsonb_path_query_array(record,
                 '$.evaluations[*] ? (@.type() != "object" || !exists(@.metric) || @.metric.type() != "string" ||
                     (@.evaluation_score.final == true &&
                      @.evaluation_score.statistic like_regex "^(family_mean|mean|family/[^/]+/mean)$"))'))
         ELSE record - 'grader_report' - 'launch_config' END AS record,
    COALESCE(record -> 'grader_report' <> 'null'::jsonb, false) AS has_grader_report,
    COALESCE(record -> 'launch_config' <> 'null'::jsonb, false) AS has_launch_config
    FROM rl_runs ORDER BY run_id, attempt_id"""
)
_TRACKER_VERSION = text("SELECT count(*), max(imported_at) FROM rl_runs")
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


def _validated_record(row) -> tuple[dict, AttemptSummary]:
    record = row["record"]
    if isinstance(record, dict) and record.get("issue") == "opted_out":
        record = {**record, "issue": None}
    summary = AttemptSummary.model_validate_json(json.dumps(record, allow_nan=False), strict=True)
    if (summary.run_id, summary.attempt_id) != (row["run_id"], row["attempt_id"]):
        raise ValueError("Stored key disagrees with the record identity")
    return record, summary


def _tracker_record(record: dict) -> dict:
    result = {field: record[field] for field in _TRACKER_FIELDS if field in record}
    result["evaluations"] = [
        {"run": evaluation.get("run"), "evaluation_score": evaluation["evaluation_score"]}
        for evaluation in record["evaluations"]
    ]
    if report := record.get("gate_result"):
        result["gate_result"] = {
            field: report[field] for field in ("verdict", "effect", "reason", "replicates", "invariants")
        }
        result["gate_result"]["comparisons"] = [row for row in report["comparisons"] if row["role"] != "slice"]
    return result


def create_api(services):
    api = FastAPI()
    engine = services.engine()
    cache_lock = Lock()
    cached: tuple[str, bytes] | None = None

    def tracker_response() -> tuple[str, bytes]:
        nonlocal cached
        with cache_lock, engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
            count, imported_at = connection.execute(_TRACKER_VERSION).one()
            etag = f'"{services.version}-{count}-{imported_at.isoformat() if imported_at else "empty"}"'
            if cached is None or cached[0] != etag:
                cached = (etag, json.dumps(collect_runs(connection, tracker=True), separators=(",", ":")).encode())
            return cached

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
                if normalized != stored:
                    connection.execute(
                        text(
                            "UPDATE rl_runs SET record = CAST(:record AS jsonb) "
                            "WHERE run_id = :run_id AND attempt_id = :attempt_id"
                        ),
                        {
                            "run_id": summary.run_id,
                            "attempt_id": summary.attempt_id,
                            "record": json.dumps(normalized, allow_nan=False),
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
        tracker_response()
        return response

    def collect_runs(connection: Connection, *, tracker: bool) -> dict:
        records = []
        summaries = []
        skipped = []
        for row in connection.execute(_RUNS, {"tracker": tracker}).mappings():
            try:
                record, summary = _validated_record(row)
            except (ValidationError, ValueError) as error:
                reason = (
                    "; ".join(
                        f"{'.'.join(map(str, item['loc']))}: {item['type']}"
                        for item in error.errors(include_input=False)
                    )
                    if isinstance(error, ValidationError)
                    else str(error)
                )
                skipped.append({"run_id": row["run_id"], "attempt_id": row["attempt_id"], "error": reason})
                continue
            if tracker:
                record = _tracker_record(record)
            record["has_grader_report"] = row["has_grader_report"]
            record["has_launch_config"] = row["has_launch_config"]
            records.append(record)
            summaries.append(summary)
        controls = {(summary.run_id, summary.attempt_id) for summary in completed_controls(summaries)}
        for record in records:
            record["is_main_control"] = (record["run_id"], record["attempt_id"]) in controls
        return {"runs": records, "skipped_records": skipped}

    @api.get("/runs")
    def runs(request: Request, tracker: bool = False):
        if not tracker:
            with engine.connect() as connection:
                return collect_runs(connection, tracker=False)
        etag, body = tracker_response()
        headers = {"ETag": etag, "Cache-Control": "private, no-cache"}
        candidates = request.headers.get("if-none-match", "").split(",")
        if any(value.strip().removeprefix("W/") in ("*", etag) for value in candidates):
            return Response(status_code=304, headers=headers)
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

    tracker_response()
    return api
