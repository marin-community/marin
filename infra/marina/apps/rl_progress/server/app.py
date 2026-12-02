# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve RL progress records stored in Postgres."""

import json
from itertools import islice
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from finestore.rl.rl_progress import AttemptSummary, completed_controls
from finestore.rl.rollouts import iter_rollout_summaries, read_rollout
from pydantic import ValidationError
from rigging.filesystem.storage_path import StoragePath
from sqlalchemy import text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import ProgrammingError
from starlette.responses import Response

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
    "rollout_export_root",
)
_UPSERT = text(
    """INSERT INTO rl_runs (run_id, attempt_id, record)
    VALUES (:run_id, :attempt_id, CAST(:record AS jsonb))
    ON CONFLICT (run_id, attempt_id) DO UPDATE
      SET record = CASE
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


def create_api(services):
    api = FastAPI()
    engine = services.engine()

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
                    return response
                return normalized
        except ProgrammingError as error:
            details = error.orig.args[0]
            if not isinstance(details, dict) or details.get("C") not in {"22P02", "22P05"}:
                raise
            raise HTTPException(422, detail="Record contains text PostgreSQL cannot store as JSON.") from error

    @api.get("/runs")
    def runs():
        records = []
        summaries = []
        skipped = []
        with engine.connect() as connection:
            rows = connection.execute(
                text(
                    """SELECT run_id, attempt_id,
                    CASE WHEN jsonb_typeof(record) = 'object' THEN record - 'grader_report' - 'launch_config'
                         ELSE record END AS record,
                    COALESCE(record -> 'grader_report' <> 'null'::jsonb, false) AS has_grader_report
                    FROM rl_runs ORDER BY run_id, attempt_id"""
                )
            ).mappings()
            for row in rows:
                try:
                    record = row["record"]
                    if isinstance(record, dict) and record.get("issue") == "opted_out":
                        record = {**record, "issue": None}
                    encoded = json.dumps(record, allow_nan=False)
                    summary = AttemptSummary.model_validate_json(encoded, strict=True)
                    if (summary.run_id, summary.attempt_id) != (row["run_id"], row["attempt_id"]):
                        raise ValueError("Stored key disagrees with the record identity")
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
                record["has_grader_report"] = row["has_grader_report"]
                records.append(record)
                summaries.append(summary)
        controls = {(summary.run_id, summary.attempt_id) for summary in completed_controls(summaries)}
        for record in records:
            record["is_main_control"] = (record["run_id"], record["attempt_id"]) in controls
        return {"runs": records, "skipped_records": skipped}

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

    @api.get("/rollouts")
    def rollouts(
        run_id: str,
        attempt_id: str,
        phase: Literal["train", "eval"] | None = None,
        rollout_id: str | None = None,
        offset: int = 0,
    ):
        with engine.connect() as connection:
            export_root = connection.execute(
                text(
                    "SELECT record ->> 'rollout_export_root' FROM rl_runs "
                    "WHERE run_id = :run_id AND attempt_id = :attempt_id"
                ),
                {"run_id": run_id, "attempt_id": attempt_id},
            ).scalar_one_or_none()
        if export_root is None:
            raise HTTPException(404, detail="No rollout archive recorded for this attempt")
        root = StoragePath.parse(export_root)
        if (
            root.scheme not in ("gs", "s3")
            or not root.netloc.startswith("marin-")
            or root.segments[-1:] != ("exports",)
            or ".." in root.segments
        ):
            raise HTTPException(404, detail="No Marin rollout archive for this attempt")
        if rollout_id is not None:
            rollout = read_rollout(export_root, attempt_id=attempt_id, rollout_id=rollout_id)
            if rollout is None:
                raise HTTPException(404, detail="Unknown rollout ID for this attempt")
            return Response(
                rollout.model_dump_json(
                    exclude={
                        "arrays": {"__all__": {"data"}},
                        "outputs": {"__all__": {"data"}},
                    },
                ),
                media_type="application/json",
            )
        start = max(0, offset)
        page_size = 25
        summaries = iter_rollout_summaries(export_root, attempt_id=attempt_id, phase=phase)
        rows = list(islice(summaries, start, start + page_size + 1))
        return {
            "rollouts": [row.model_dump(mode="json") for row in rows[:page_size]],
            "next_offset": start + page_size if len(rows) > page_size else None,
        }

    return api
