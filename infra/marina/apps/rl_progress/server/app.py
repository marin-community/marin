# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve RL progress records stored in Postgres."""

import gzip
import json
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from functools import partial
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from finestore.rl.rl_progress import (
    CONTROL_COUNT,
    GB200_H100_EQUIVALENT,
    AttemptCompute,
    AttemptSummary,
    ControlHealth,
    completed_controls,
    iris_allocation,
    iris_window_seconds,
)
from marina.http_encoding import API_GZIP_MIN_BYTES, accepts_encoding
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import ProgrammingError

from .analytics import chain, configuration_changes, preset_view, tracker_points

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
    "comparison_config",
    "compute",
    "diagnostics",
    "evals",
    "training_steps",
    "result_step",
    "resumed_from",
)
_TRACKER_FIELDS = (
    "run_id",
    "native_run_id",
    "attempt_id",
    "model",
    "series",
    "label",
    "settings",
    "status",
    "branch",
    "commit",
    "dirty",
    "is_control",
    "base_commit",
    "preset_version",
    "artifact_uri",
    "started_at",
    "completed_at",
    "run_date",
    "user",
    "pr_number",
    "issue",
    "iris_job_id",
    "wandb_url",
    "grafana_url",
    "gate",
    "failed_facts",
    "planned_updates",
    "result_step",
    "resumed_from",
)
_PROJECTION_VERSION = 6
_LANDING_PRESET = ("mochi", "big-mochi")
_COMPACT_RECORD = """CASE WHEN jsonb_typeof(record) = 'object'
    THEN record - ARRAY['grader_report', 'launch_config', 'comparison_config', 'evals', 'training_steps']
    ELSE record END AS record"""
_RUNS = text(
    f"""SELECT run_id, attempt_id, {_COMPACT_RECORD},
    COALESCE(record -> 'grader_report' <> 'null'::jsonb, false) AS has_grader_report,
    CASE WHEN :tracker THEN record #> '{{launch_config,iris,allocation}}' END AS allocation,
    CASE WHEN :tracker THEN record -> 'evals' END AS evals,
    COALESCE(record -> 'launch_config' <> 'null'::jsonb, false) AS has_launch_config
    FROM rl_runs WHERE NOT :tracker OR tracker_imported_at IS DISTINCT FROM imported_at
    ORDER BY run_id, attempt_id"""
)

_EVAL_CHAIN = text(
    """
    WITH RECURSIVE lineage(run_id, attempt_id, parent) AS (
        SELECT run_id, attempt_id, record #>> '{resumed_from,attempt_id}' FROM rl_runs
        WHERE run_id = :run_id AND attempt_id = :attempt_id
        UNION
        SELECT r.run_id, r.attempt_id, r.record #>> '{resumed_from,attempt_id}'
        FROM rl_runs r JOIN lineage l ON :ancestors AND r.attempt_id = l.parent
        WHERE NOT EXISTS (
            SELECT 1 FROM rl_runs duplicate WHERE duplicate.attempt_id = r.attempt_id AND duplicate.run_id <> r.run_id
        )
    )
    SELECT run_id, attempt_id, tracker, CAST(imported_at AS text) AS revision,
        CASE WHEN :pooled THEN jsonb_path_query_array(analysis -> 'evals', '$[*] ? (!exists(@.benchmark))')
             ELSE record -> 'evals' END AS evals,
        record -> 'compute' AS compute, record -> 'optimizer_steps' AS optimizer_steps,
        CASE WHEN :ancestors AND :training THEN record -> 'training_steps' END AS training_steps,
        CASE WHEN NOT (record ? 'evals') AND record ? 'evaluations' THEN record END AS legacy
    FROM rl_runs JOIN lineage USING (run_id, attempt_id)
"""
)


def _attempt_row(connection: Connection, columns: str, run_id: str, attempt_id: str):
    return (
        connection.execute(
            text(f"SELECT {columns} FROM rl_runs WHERE run_id = :run_id AND attempt_id = :attempt_id"),
            {"run_id": run_id, "attempt_id": attempt_id},
        )
        .mappings()
        .one_or_none()
    )


_TRACKER_VERSION = text("SELECT count(*), max(imported_at) FROM rl_runs")
_TRACKER_ROWS = text(
    """SELECT COALESCE(jsonb_agg(tracker ORDER BY run_id, attempt_id), '[]'::jsonb)
    FROM rl_runs WHERE tracker_imported_at = imported_at"""
)
_STORE_TRACKER = text(
    """UPDATE rl_runs SET record = COALESCE(CAST(:record AS jsonb), record),
    tracker = CAST(:tracker AS jsonb), analysis = CAST(:analysis AS jsonb), tracker_imported_at = imported_at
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
        ) || CASE
            WHEN jsonb_typeof(EXCLUDED.record -> 'diagnostics') = 'object'
            THEN jsonb_build_object('diagnostics', EXCLUDED.record -> 'diagnostics' ||
              jsonb_strip_nulls(jsonb_build_object(
                'storage_bytes', COALESCE(NULLIF(EXCLUDED.record #> '{diagnostics,storage_bytes}', 'null'::jsonb),
                    rl_runs.record #> '{diagnostics,storage_bytes}'),
                'inference_activity', COALESCE(
                    NULLIF(EXCLUDED.record #> '{diagnostics,inference_activity}', 'null'::jsonb),
                    rl_runs.record #> '{diagnostics,inference_activity}'))))
            ELSE '{}'::jsonb END
      END
    RETURNING record"""
)
_VIEW_MODEL = "COALESCE(tracker->>'model', '')"
_VIEW_PRESET = "COALESCE(tracker->>'series', '')"
_VIEW_GROUP = f"{_VIEW_MODEL}, {_VIEW_PRESET}"
_VIEW_ROWS = text(
    f"""SELECT {_VIEW_GROUP}, jsonb_agg(analysis) FROM rl_runs
    WHERE tracker_imported_at = imported_at AND analysis IS NOT NULL
        AND (CAST(:model AS text) IS NULL OR ({_VIEW_GROUP}) = (:model, :preset))
    GROUP BY {_VIEW_GROUP}"""
)
_MARKER_CONFIGS = text(
    """SELECT run_id, attempt_id, record -> 'launch_config' AS launch_config,
        record -> 'comparison_config' AS comparison_config FROM rl_runs
    JOIN jsonb_to_recordset(CAST(:attempts AS jsonb)) AS keys(run_id text, attempt_id text)
    USING (run_id, attempt_id)"""
)


def _marker_configs(connection: Connection, keys: set[tuple[str, str]]) -> dict[tuple[str, str], dict]:
    attempts = [{"run_id": run_id, "attempt_id": attempt_id} for run_id, attempt_id in keys]
    rows = connection.execute(_MARKER_CONFIGS, {"attempts": json.dumps(attempts)}).mappings()
    return {(row["run_id"], row["attempt_id"]): dict(row) for row in rows}


_VIEW_UPSERT = text(
    """INSERT INTO rl_tracker_views (model, preset, projection)
    VALUES (:model, :preset, CAST(:projection AS jsonb))
    ON CONFLICT (model, preset) DO UPDATE SET projection = EXCLUDED.projection"""
)


def _update_views(connection: Connection, model: str | None = None, preset: str | None = None) -> None:
    groups = connection.execute(_VIEW_ROWS, {"model": model, "preset": preset}).all()
    if model is not None and not groups:
        connection.execute(
            text("DELETE FROM rl_tracker_views WHERE model = :model AND preset = :preset"),
            {"model": model, "preset": preset},
        )
    for name, series, rows in groups:
        projection = preset_view(rows, partial(_marker_configs, connection))
        connection.execute(_VIEW_UPSERT, {"model": name, "preset": series, "projection": json.dumps(projection)})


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
            "ADD COLUMN IF NOT EXISTS tracker_imported_at timestamptz, ADD COLUMN IF NOT EXISTS analysis jsonb"
        )
    )
    connection.execute(
        text(
            "UPDATE rl_runs SET tracker_imported_at = NULL "
            "WHERE tracker_imported_at IS NOT NULL AND NOT jsonb_exists(tracker, 'error') "
            "AND tracker ->> 'projection_version' IS DISTINCT FROM :version"
        ),
        {"version": str(_PROJECTION_VERSION)},
    )
    projections = [
        {
            "run_id": record["run_id"],
            "attempt_id": record["attempt_id"],
            "record": None,
            "tracker": json.dumps(record, allow_nan=False),
            "analysis": _analysis_record(record, summary),
        }
        for record, summary in _records(connection, tracker=True)
    ]
    if projections:
        connection.execute(_STORE_TRACKER, projections)
    connection.execute(
        text(
            """CREATE TABLE IF NOT EXISTS rl_tracker_views (
            model text NOT NULL, preset text NOT NULL, projection jsonb NOT NULL,
            PRIMARY KEY (model, preset)
        )"""
        )
    )
    connection.execute(
        text(
            """CREATE TABLE IF NOT EXISTS rl_control_health (
            model text NOT NULL, preset text NOT NULL, report jsonb NOT NULL,
            PRIMARY KEY (model, preset)
        )"""
        )
    )
    connection.execute(text(f"CREATE INDEX IF NOT EXISTS rl_runs_preset ON rl_runs (({_VIEW_MODEL}), ({_VIEW_PRESET}))"))
    connection.execute(text("CREATE INDEX IF NOT EXISTS rl_runs_attempt ON rl_runs (attempt_id)"))
    _update_views(connection)


def _validated_record(row) -> tuple[dict, AttemptSummary]:
    record = row["record"]
    if isinstance(record, dict) and record.get("issue") == "opted_out":
        record = {**record, "issue": None}
    if isinstance(record, dict) and (evals := row.get("evals")) is not None:
        record = {**record, "evals": evals}
    summary = AttemptSummary.model_validate_json(json.dumps(record, allow_nan=False), strict=True)
    if (summary.run_id, summary.attempt_id) != (row["run_id"], row["attempt_id"]):
        raise ValueError("Stored key disagrees with the record identity")
    return record, summary


def _compute(summary: AttemptSummary, allocation: object) -> dict | None:
    compute = summary.compute
    if compute is None:
        iris_seconds = iris_window_seconds(summary.started_at, summary.completed_at)
        training_seconds = None
        if iris_seconds is not None and (
            summary.timing_scope == "native_job_start_to_finish"
            or (summary.timing_scope == "checkpoint_lineage_native_jobs" and summary.elapsed_seconds == iris_seconds)
        ):
            training_seconds = summary.elapsed_excluding_eval_seconds
        compute = AttemptCompute.from_allocation(
            allocation, reserved_seconds=iris_seconds, training_seconds=training_seconds
        )
    return compute.model_dump(mode="json", exclude={"step_gpu_hours"}) if compute else None


def _tracker_record(record: dict, summary: AttemptSummary, allocation: object) -> dict:
    result = {field: record[field] for field in _TRACKER_FIELDS if field in record}
    result.update(
        projection_version=_PROJECTION_VERSION,
        compute=_compute(summary, allocation),
        points=tracker_points(
            {
                **record,
                "result_step": summary.result_step,
                "evals": [point.model_dump(exclude_none=True) for point in summary.evals],
            }
        ),
    )
    if summary.result_step is not None:
        result["result_step"] = summary.result_step
    if diagnostics := summary.diagnostics.model_dump(
        mode="json", include={"failure", "rollout_archive", "storage_bytes", "inference_activity"}, exclude_defaults=True
    ):
        result["diagnostics"] = diagnostics
    if report := summary.gate_result:
        objective = next((row.metric for row in report.comparisons if row.role == "objective"), None)
        result["gate_result"] = {"verdict": report.verdict, "objective": objective}
    return result


def _analysis_record(tracker: dict, summary: AttemptSummary | None) -> str | None:
    if summary is None:
        return None
    return json.dumps(
        dict(
            tracker,
            base_preset_version=summary.base_preset_version,
            elapsed_excluding_eval_seconds=summary.elapsed_excluding_eval_seconds,
            optimizer_steps=summary.optimizer_steps,
            timing_scope=summary.timing_scope,
            diagnostics=summary.diagnostics.model_dump(mode="json", exclude_defaults=True),
            evals=[
                point.model_dump(exclude_none=True)
                for point in summary.evals
                if point.benchmark is None or point.step in (0, summary.result_step)
            ],
        ),
        allow_nan=False,
    )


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
        else:
            record.pop("evaluations", None)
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
            record.pop("projection_version", None)
        records.append(record)
    controls = {(summary.run_id, summary.attempt_id) for summary in completed_controls(summaries)}
    for record in records:
        record["is_main_control"] = (record["run_id"], record["attempt_id"]) in controls
    result: dict[str, Any] = {"runs": records, "skipped_records": skipped}
    if tracker:
        result["gb200_h100_equivalent"] = GB200_H100_EQUIVALENT
    return result


def _preset_choices(runs: list[dict]) -> list[tuple[str, str]]:
    """Return a stable preset order for selecting the landing chart."""
    models = {row.get("model") for row in runs if row.get("is_control") and row.get("branch") == "main"}
    choices = {
        (row["model"], row["series"])
        for row in runs
        if row.get("model")
        and row.get("series")
        and (
            (row["model"], row["series"]) == _LANDING_PRESET
            or any("/" in key for key in row.get("points", {}))
            or (
                row["model"] in models
                and (
                    row.get("is_control")
                    or (
                        row.get("branch") not in (None, "", "main")
                        and (
                            row.get("gate")
                            or row.get("gate_result")
                            or "required_gate_report" in (row.get("failed_facts") or ())
                        )
                    )
                )
            )
        )
    }
    return sorted(choices, key=lambda pair: (pair != _LANDING_PRESET, " · ".join(pair).casefold(), pair))


def create_api(services):
    api = FastAPI()
    engine = services.engine()
    cache_lock = Lock()
    cached: tuple[str, dict[str, dict | tuple[bytes, bytes | None]]] | None = None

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
                identity = {"run_id": summary.run_id, "attempt_id": summary.attempt_id}
                previous_group = connection.execute(
                    text(f"SELECT {_VIEW_GROUP} FROM rl_runs WHERE run_id = :run_id AND attempt_id = :attempt_id"),
                    identity,
                ).one_or_none()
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
                tracker = _tracker_record(normalized, summary, iris_allocation(summary.launch_config))
                tracker["has_grader_report"] = summary.grader_report is not None
                tracker["has_launch_config"] = summary.launch_config is not None
                connection.execute(
                    _STORE_TRACKER,
                    {
                        "run_id": summary.run_id,
                        "attempt_id": summary.attempt_id,
                        "record": json.dumps(normalized, allow_nan=False) if normalized != stored else None,
                        "tracker": json.dumps(tracker, allow_nan=False),
                        "analysis": _analysis_record(tracker, summary),
                    },
                )
                group = summary.model or "", summary.series or ""
                _update_views(connection, *group)
                if previous_group is not None and tuple(previous_group) != group:
                    _update_views(connection, *previous_group)
                if older_publication:
                    response = {key: normalized.get(key, record[key]) for key in record}
                else:
                    response = normalized
        except ProgrammingError as error:
            details = error.orig.args[0]
            if not isinstance(details, dict) or details.get("C") not in {"22P02", "22P05"}:
                raise
            raise HTTPException(422, detail="Record contains text PostgreSQL cannot store as JSON.") from error
        return response

    def compact_response(request: Request, view: str) -> Response:
        nonlocal cached
        with cache_lock, engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
            count, imported_at = connection.execute(_TRACKER_VERSION).one()
            revision = f'{services.version}-{count}-{imported_at.isoformat() if imported_at else "empty"}'
            tag = f'"{revision}-{view}"'
            headers = {"ETag": f"W/{tag}", "Cache-Control": "private, no-cache", "Vary": "Accept-Encoding"}
            candidates = request.headers.get("if-none-match", "").split(",")
            if any(value.strip().removeprefix("W/") in ("*", tag) for value in candidates):
                return Response(status_code=304, headers=headers)
            if cached is None or cached[0] != revision:
                aggregate = connection.execute(_TRACKER_ROWS).scalar_one()
                stored = [(record, None) for record in aggregate]
                if len(stored) != count:
                    stored.extend(_records(connection, tracker=True))
                    stored.sort(key=lambda entry: (entry[0]["run_id"], entry[0]["attempt_id"]))
                listing = _listing(stored, tracker=True)
                choices = _preset_choices(listing["runs"])
                first = _LANDING_PRESET if _LANDING_PRESET in choices else choices[0] if choices else None
                rows = [row for row in listing["runs"] if (row.get("model"), row.get("series")) == first]
                listing["choices"] = choices
                if _LANDING_PRESET in choices:
                    listing["landing_preset"] = _LANDING_PRESET
                cached = (revision, {"runs": listing, "landing": {**listing, "runs": rows}})
            payload = cached[1][view]
            if isinstance(payload, dict):
                body = json.dumps(payload, separators=(",", ":")).encode()
                zipped = gzip.compress(body, compresslevel=6, mtime=0) if len(body) > API_GZIP_MIN_BYTES else None
                payload = cached[1][view] = (body, zipped)
            body, zipped = payload
        if zipped is not None and accepts_encoding(request.headers.get("accept-encoding", ""), "gzip"):
            body = zipped
            headers["Content-Encoding"] = "gzip"
        return Response(body, media_type="application/json", headers=headers)

    @api.get("/runs")
    def runs(request: Request, tracker: bool = False):
        if tracker:
            return compact_response(request, "runs")
        with engine.connect() as connection:
            return _listing(_records(connection, tracker=False), tracker=False)

    @api.get("/landing")
    def landing(request: Request):
        return compact_response(request, "landing")

    @api.get("/attempt")
    def attempt(run_id: str, attempt_id: str):
        with engine.connect() as connection:
            columns = (
                f"run_id, attempt_id, {_COMPACT_RECORD}, record #> '{{launch_config,iris,allocation}}' AS allocation"
            )
            row = _attempt_row(connection, columns, run_id, attempt_id)
            if row is None:
                raise HTTPException(404, detail="No record for this attempt")
            try:
                record, summary = _validated_record(row)
            except ValueError as error:
                raise HTTPException(422, detail="Stored attempt failed validation") from error
            if summary.compute is None and (compute := _compute(summary, row["allocation"])):
                record["compute"] = compute
        return record

    @api.get("/configuration")
    def configuration(run_id: str, attempt_id: str):
        with engine.connect() as connection:
            row = _attempt_row(connection, "record -> 'launch_config' AS config", run_id, attempt_id)
        if row is None or row["config"] is None:
            raise HTTPException(404, detail="No configuration recorded for this attempt")
        return row["config"]

    @api.get("/evals")
    def evals(
        request: Request,
        run_id: str,
        attempt_id: str,
        ancestors: bool = True,
        pooled: bool = False,
        training: bool = True,
    ):
        with engine.connect() as connection:
            rows = (
                connection.execute(
                    _EVAL_CHAIN,
                    {
                        "run_id": run_id,
                        "attempt_id": attempt_id,
                        "ancestors": ancestors,
                        "pooled": pooled,
                        "training": training,
                    },
                )
                .mappings()
                .all()
            )
        attempts, head = {}, None
        for row in rows:
            item = {
                **(row["tracker"] or {}),
                "run_id": row["run_id"],
                "attempt_id": row["attempt_id"],
                "evals": row["evals"] or [],
                "optimizer_steps": row["optimizer_steps"],
                "revision": row["revision"],
            }
            if row["compute"] is not None:
                item["compute"] = row["compute"]
            if row["training_steps"]:
                item["training_steps"] = row["training_steps"]
            if row["legacy"]:
                try:
                    legacy = AttemptSummary.model_validate_json(json.dumps(row["legacy"]), strict=True)
                except ValueError as error:
                    raise HTTPException(422, detail="Stored evaluation failed validation") from error
                item["evals"] = [
                    point.model_dump(exclude_none=True)
                    for point in legacy.evals
                    if not pooled or point.benchmark is None
                ]
                item["result_step"] = legacy.result_step
            attempts[row["attempt_id"]] = item
            if (row["run_id"], row["attempt_id"]) == (run_id, attempt_id):
                head = item
        if head is None:
            raise HTTPException(404, detail="No record for this attempt")
        attempts[attempt_id] = head
        payload = {"attempts": [{**row, "through_step": bound} for row, bound in chain(attempts, attempt_id)]}
        body = json.dumps(payload, separators=(",", ":")).encode()
        headers = {"Vary": "Accept-Encoding"}
        if len(body) > API_GZIP_MIN_BYTES and accepts_encoding(request.headers.get("accept-encoding", ""), "gzip"):
            body = gzip.compress(body, compresslevel=1, mtime=0)
            headers["Content-Encoding"] = "gzip"
        return Response(body, media_type="application/json", headers=headers)

    @api.get("/graders")
    def graders(run_id: str, attempt_id: str):
        with engine.connect() as connection:
            row = _attempt_row(
                connection, "record ->> 'label' AS label, record -> 'grader_report' AS report", run_id, attempt_id
            )
        if row is None:
            raise HTTPException(404, detail="Unknown native attempt")
        return dict(row)

    @api.get("/trend")
    def trend(model: str, preset: str, scores: bool = False) -> Response:
        with engine.connect() as connection:
            stored = connection.execute(
                text(
                    "SELECT CAST(projection - CAST(:omit AS text[]) AS text) FROM rl_tracker_views "
                    "WHERE model = :model AND preset = :preset"
                ),
                {"model": model, "preset": preset, "omit": ["health"] if scores else ["health", "series"]},
            ).scalar_one_or_none()
        return Response(stored or '{"trend":[]}', media_type="application/json")

    @api.get("/compute")
    def compute():
        with engine.connect() as connection:
            return [
                (model, preset, resources)
                for model, preset, resources in connection.execute(
                    text("SELECT model, preset, projection -> 'resources' FROM rl_tracker_views ORDER BY model, preset")
                )
            ]

    @api.post("/control-health")
    def publish_control_health(report: ControlHealth):
        with engine.begin() as connection:
            connection.execute(
                text(
                    """INSERT INTO rl_control_health (model, preset, report)
                VALUES (:model, :preset, CAST(:report AS jsonb))
                ON CONFLICT (model, preset) DO UPDATE SET
                    report = rl_control_health.report || EXCLUDED.report"""
                ),
                {"model": report.model, "preset": report.preset, "report": report.model_dump_json(exclude_none=True)},
            )
        return report

    @api.get("/control-health")
    def control_health():
        with engine.connect() as connection:
            rows = connection.execute(
                text(
                    """SELECT model, preset, COALESCE(projection -> 'health', '{}'::jsonb),
                    COALESCE(report, '{}'::jsonb), COALESCE(report ->> 'version', projection #>> '{health,version}')
                FROM rl_tracker_views FULL JOIN rl_control_health USING (model, preset)
                WHERE COALESCE(report ->> 'version', projection #>> '{health,version}') IS NOT NULL
                ORDER BY model, preset"""
                )
            )
            now = datetime.now(UTC)
            return [
                {
                    "model": model,
                    "preset": preset,
                    "version": version,
                    "succeeded": min(CONTROL_COUNT, view.get("succeeded", {}).get(version, 0)),
                    "failed": view.get("failed", {}).get(version, 0),
                    "target": CONTROL_COUNT,
                    "pending": report.get("pending"),
                    "description": report.get("description"),
                    "summary": report.get("summary"),
                    "nightly_at": report.get("nightly_at"),
                    "nightly_result": report.get("nightly_result"),
                    "stale": [item[:3] for item in view.get("stale_after", ()) if datetime.fromisoformat(item[3]) < now],
                }
                for model, preset, view, report, version in rows
            ]

    @api.get("/compare")
    def compare(left_run: str, left_attempt: str, right_run: str, right_attempt: str):
        with engine.connect() as connection:
            columns = "record -> 'launch_config' AS launch_config, record -> 'comparison_config' AS comparison_config"
            left = _attempt_row(connection, columns, left_run, left_attempt)
            right = _attempt_row(connection, columns, right_run, right_attempt)
        if left is None or right is None:
            raise HTTPException(404, detail="No record for one of the selected attempts")
        return {"configuration_changes": configuration_changes(dict(left), dict(right))}

    return api
