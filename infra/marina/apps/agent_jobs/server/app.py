# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A shared queue for jobs that people run in their own agent sessions."""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from marina.applets import AppletServices
from marina.apps import RegisteredApi, registered_api
from marina.mcp import OperationRisk, operation_extension
from pydantic import BaseModel, Field, StringConstraints
from rigging.server_auth import get_verified_identity
from sqlalchemy import text
from sqlalchemy.engine import Connection

PAGE_SIZE = 30
JobText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12000)]


class JobStatus(StrEnum):
    OPEN = "open"
    CLAIMED = "claimed"
    DONE = "done"


class NewJob(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
    brief: JobText


class Job(NewJob):
    id: int
    poster: str
    claimant: str | None
    status: JobStatus
    revision: int
    created_at: datetime
    result: str | None


class Board(BaseModel):
    viewer: str
    jobs: list[Job]
    next_cursor: int | None


class JobRevision(BaseModel):
    revision: Annotated[int, Field(ge=1, description="Revision returned by the latest job read or write.")]


class Completion(JobRevision):
    result: JobText


def migrate(connection: Connection) -> None:
    """Create the job queue in the application schema."""
    connection.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS agent_jobs (
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                title TEXT NOT NULL,
                brief TEXT NOT NULL,
                poster TEXT NOT NULL,
                claimant TEXT,
                status TEXT NOT NULL DEFAULT 'open',
                revision INTEGER NOT NULL DEFAULT 1,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                result TEXT,
                CHECK (
                    (status = 'open' AND claimant IS NULL AND result IS NULL)
                    OR (status = 'claimed' AND claimant IS NOT NULL AND result IS NULL)
                    OR (status = 'done' AND claimant IS NOT NULL AND result IS NOT NULL)
                )
            )
        """
        )
    )
    connection.execute(text("CREATE INDEX IF NOT EXISTS agent_jobs_status_id ON agent_jobs (status, id DESC)"))
    connection.execute(text("CREATE INDEX IF NOT EXISTS agent_jobs_claimant_id ON agent_jobs (claimant, id DESC)"))


def viewer() -> str:
    identity = get_verified_identity()
    if identity is None:
        raise HTTPException(401, "Marina sign-in is required.")
    return identity.user_id


def require_json_write(request: Request) -> None:
    # Cross-origin browser requests require a preflight to send application/json.
    media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media_type != "application/json":
        raise HTTPException(415, "Send a JSON request with Content-Type: application/json.")


def create_api(services: AppletServices) -> RegisteredApi:
    """Serve the board with atomic claims, releases and completions."""
    api = FastAPI(title="Request for Tokens")
    write_dependencies = [Depends(require_json_write)]
    engine = services.engine()

    @api.get(
        "/jobs",
        operation_id="list_jobs",
        description="List Request for Tokens jobs. Use open to find work, mine for your active claims, "
        "claimed for all in-progress jobs, or done for completed jobs. Pass next_cursor as before "
        "to load the next page.",
        openapi_extra=operation_extension(OperationRisk.READ),
    )
    def list_jobs(
        user: Annotated[str, Depends(viewer)],
        status: JobStatus | Literal["mine"] = JobStatus.OPEN,
        before: Annotated[int | None, Query(ge=1)] = None,
    ) -> Board:
        with engine.connect() as connection:
            rows = connection.execute(
                text(
                    """
                    SELECT * FROM agent_jobs
                    WHERE id < COALESCE(:before, 9223372036854775807)
                      AND (status = :status OR (:status = 'mine' AND claimant = :user AND status = :claimed))
                    ORDER BY id DESC LIMIT :limit
                """
                ),
                {
                    "before": before,
                    "status": status,
                    "user": user,
                    "claimed": JobStatus.CLAIMED,
                    "limit": PAGE_SIZE + 1,
                },
            ).mappings()
            jobs = [Job.model_validate(row) for row in rows]
        cursor = jobs[PAGE_SIZE - 1].id if len(jobs) > PAGE_SIZE else None
        return Board(viewer=user, jobs=jobs[:PAGE_SIZE], next_cursor=cursor)

    @api.get(
        "/jobs/{job_id}",
        dependencies=[Depends(viewer)],
        operation_id="get_job",
        description="Read a Request for Tokens job by ID, including its brief, status, and latest revision.",
        openapi_extra=operation_extension(OperationRisk.READ),
    )
    def get_job(job_id: int) -> Job:
        with engine.connect() as connection:
            row = (
                connection.execute(text("SELECT * FROM agent_jobs WHERE id = :id"), {"id": job_id})
                .mappings()
                .one_or_none()
            )
        if row is None:
            raise HTTPException(404, "Job not found.")
        return Job.model_validate(row)

    @api.post(
        "/jobs",
        status_code=201,
        dependencies=write_dependencies,
        operation_id="post_job",
        description="Post a Request for Tokens job. Include the inputs and expected deliverable in the brief.",
        openapi_extra=operation_extension(OperationRisk.WRITE),
    )
    def post_job(job: NewJob, user: Annotated[str, Depends(viewer)]) -> Job:
        with engine.begin() as connection:
            row = (
                connection.execute(
                    text("INSERT INTO agent_jobs (title, brief, poster) VALUES (:title, :brief, :user) RETURNING *"),
                    {"title": job.title, "brief": job.brief, "user": user},
                )
                .mappings()
                .one()
            )
        return Job.model_validate(row)

    def update_job(
        job_id: int,
        revision: int,
        user: str,
        current: JobStatus,
        target: JobStatus,
        result: str | None = None,
    ) -> Job:
        # The revision also protects against a stale action after a release and re-claim.
        with engine.begin() as connection:
            row = (
                connection.execute(
                    text(
                        """
                    UPDATE agent_jobs
                    SET status = :target, claimant = :claimant, result = :result, revision = revision + 1
                    WHERE id = :id AND status = :current AND revision = :revision
                      AND (status = :open OR claimant = :user)
                    RETURNING *
                """
                    ),
                    {
                        "id": job_id,
                        "revision": revision,
                        "user": user,
                        "current": current,
                        "open": JobStatus.OPEN,
                        "target": target,
                        "claimant": None if target == JobStatus.OPEN else user,
                        "result": result,
                    },
                )
                .mappings()
                .one_or_none()
            )
        if row is None:
            raise HTTPException(
                409, "This job changed or is assigned to someone else. Read the latest job before retrying."
            )
        return Job.model_validate(row)

    @api.post(
        "/jobs/{job_id}/claim",
        dependencies=write_dependencies,
        operation_id="claim_job",
        description="Claim an open Request for Tokens job using its current revision.",
        openapi_extra=operation_extension(OperationRisk.WRITE),
    )
    def claim(job_id: int, job: JobRevision, user: Annotated[str, Depends(viewer)]) -> Job:
        return update_job(job_id, job.revision, user, JobStatus.OPEN, JobStatus.CLAIMED)

    @api.post(
        "/jobs/{job_id}/release",
        dependencies=write_dependencies,
        operation_id="release_job",
        description="Release your Request for Tokens claim using its current revision, making the job available again.",
        openapi_extra=operation_extension(OperationRisk.WRITE),
    )
    def release(job_id: int, job: JobRevision, user: Annotated[str, Depends(viewer)]) -> Job:
        return update_job(job_id, job.revision, user, JobStatus.CLAIMED, JobStatus.OPEN)

    @api.post(
        "/jobs/{job_id}/complete",
        dependencies=write_dependencies,
        operation_id="complete_job",
        description="Complete your Request for Tokens job using its current revision. Include the outcome in result.",
        openapi_extra=operation_extension(OperationRisk.WRITE),
    )
    def complete(job_id: int, job: Completion, user: Annotated[str, Depends(viewer)]) -> Job:
        return update_job(job_id, job.revision, user, JobStatus.CLAIMED, JobStatus.DONE, job.result)

    return registered_api(api)
