# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A shared queue for jobs that people run in their own agent sessions."""

import re
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from marina.applets import AppletServices
from marina.apps import RegisteredApi, registered_api
from marina.mcp import OperationRisk, operation_extension
from pydantic import AfterValidator, BaseModel, Field, StringConstraints
from rigging.server_auth import get_verified_identity
from sqlalchemy import text
from sqlalchemy.engine import Connection

PAGE_SIZE = 30
TITLE_LIMIT = 120
EXCLUSION_REASON_LIMIT = 500
JobText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12000)]
GITHUB_ISSUE_URL = re.compile(r"https://github\.com/[\w.-]+/[\w.-]+/(issues|pull)/\d+")
# Provider and model names compare in lowercase so "OpenAI" and "openai" are one entry.
AgentName = Annotated[str, StringConstraints(strip_whitespace=True, to_lower=True, min_length=1, max_length=80)]
ExclusionList = Annotated[list[AgentName], Field(max_length=20), AfterValidator(lambda names: sorted(set(names)))]


def validated_issue_url(url: str) -> str:
    if not GITHUB_ISSUE_URL.fullmatch(url):
        raise ValueError("Use a GitHub issue or pull request URL, such as https://github.com/OWNER/REPO/issues/123.")
    return url


class JobStatus(StrEnum):
    OPEN = "open"
    CLAIMED = "claimed"
    DONE = "done"


class JobSize(StrEnum):
    """Rough token cost, so a volunteer can match a job to their spare quota."""

    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"
    HUGE = "huge"


# Smallest first: the board draws a job's size as its position in this scale.
SIZE_RANGES = {
    JobSize.SMALL: "under 1M tokens",
    JobSize.MEDIUM: "1M to 10M tokens",
    JobSize.LARGE: "10M to 100M tokens",
    JobSize.HUGE: "over 100M tokens",
}
DEFAULT_SIZE = JobSize.MEDIUM


class NewJob(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=TITLE_LIMIT)]
    brief: JobText
    size: Annotated[
        JobSize,
        Field(description="Rough token cost: " + ", ".join(f"{size} is {SIZE_RANGES[size]}" for size in JobSize) + "."),
    ] = DEFAULT_SIZE
    issue_url: Annotated[
        Annotated[str, AfterValidator(validated_issue_url)] | None,
        Field(description="GitHub issue or pull request that this job belongs to."),
    ] = None
    excluded_providers: Annotated[
        ExclusionList,
        Field(description="Model providers that must not run this job, such as openai or google."),
    ] = []
    excluded_models: Annotated[
        ExclusionList,
        Field(description="Models that must not run this job. An entry matches any model name that contains it."),
    ] = []
    exclusion_reason: Annotated[
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=EXCLUSION_REASON_LIMIT)] | None,
        Field(description="Why the exclusions apply, such as a term of service or a data licence."),
    ] = None


class Job(NewJob):
    id: int
    poster: str
    claimant: str | None
    claimed_provider: str | None
    claimed_model: str | None
    status: JobStatus
    revision: int
    created_at: datetime
    result: str | None


class BoardCounts(BaseModel):
    open: int
    mine: int
    claimed: int
    done: int


class Board(BaseModel):
    viewer: str
    jobs: list[Job]
    next_cursor: int | None
    counts: BoardCounts


class SizeOption(BaseModel):
    size: JobSize
    tokens: str


class JobForm(BaseModel):
    """What a client needs to build a valid job: the size scale, the default size and the text limits."""

    sizes: list[SizeOption]
    default_size: JobSize
    title_limit: int
    exclusion_reason_limit: int


class JobRevision(BaseModel):
    revision: Annotated[int, Field(ge=1, description="Revision returned by the latest job read or write.")]


class Claim(JobRevision):
    provider: Annotated[
        AgentName | None,
        Field(description="Provider of the model that will do the work. Required when the job excludes providers."),
    ] = None
    model: Annotated[
        AgentName | None,
        Field(description="Model that will do the work. Required when the job excludes models."),
    ] = None


class Completion(JobRevision):
    result: JobText


def exclusion_violation(job: Job, claim: Claim) -> str | None:
    """Explain why the claim's provider or model may not run the job, if it may not."""
    reason = f" Reason: {job.exclusion_reason}" if job.exclusion_reason else ""
    if job.excluded_providers:
        if claim.provider is None:
            return "This job excludes some providers. Name the provider of the model that will do the work."
        if claim.provider in job.excluded_providers:
            return f"This job excludes the provider {claim.provider}.{reason}"
    if job.excluded_models:
        if claim.model is None:
            return "This job excludes some models. Name the model that will do the work."
        blocked = next((name for name in job.excluded_models if name in claim.model), None)
        if blocked is not None:
            return f"This job excludes models matching {blocked}.{reason}"
    return None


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
    connection.execute(
        text(
            f"""
            ALTER TABLE agent_jobs
                ADD COLUMN IF NOT EXISTS size TEXT NOT NULL DEFAULT '{DEFAULT_SIZE}',
                ADD COLUMN IF NOT EXISTS issue_url TEXT,
                ADD COLUMN IF NOT EXISTS excluded_providers TEXT[] NOT NULL DEFAULT '{{}}',
                ADD COLUMN IF NOT EXISTS excluded_models TEXT[] NOT NULL DEFAULT '{{}}',
                ADD COLUMN IF NOT EXISTS exclusion_reason TEXT,
                ADD COLUMN IF NOT EXISTS claimed_provider TEXT,
                ADD COLUMN IF NOT EXISTS claimed_model TEXT
        """
        )
    )
    # Retained revisions share this table and claim without naming an agent. The constraint refuses
    # their claims on a job with exclusions, so only a backend that checks the exclusions can claim it.
    connection.execute(text("ALTER TABLE agent_jobs DROP CONSTRAINT IF EXISTS agent_jobs_claim_names_agent"))
    connection.execute(
        text(
            f"""
            ALTER TABLE agent_jobs ADD CONSTRAINT agent_jobs_claim_names_agent CHECK (
                status = '{JobStatus.OPEN}'
                OR (
                    (cardinality(excluded_providers) = 0 OR claimed_provider IS NOT NULL)
                    AND (cardinality(excluded_models) = 0 OR claimed_model IS NOT NULL)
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
        "/job-form",
        dependencies=[Depends(viewer)],
        operation_id="job_form",
        description="Read the size scale, default size and text limits for posting a Request for Tokens job.",
        openapi_extra=operation_extension(OperationRisk.READ),
    )
    def job_form() -> JobForm:
        return JobForm(
            sizes=[SizeOption(size=size, tokens=tokens) for size, tokens in SIZE_RANGES.items()],
            default_size=DEFAULT_SIZE,
            title_limit=TITLE_LIMIT,
            exclusion_reason_limit=EXCLUSION_REASON_LIMIT,
        )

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
            counts = (
                connection.execute(
                    text(
                        """
                        SELECT count(*) FILTER (WHERE status = :open) AS open,
                               count(*) FILTER (WHERE status = :claimed AND claimant = :user) AS mine,
                               count(*) FILTER (WHERE status = :claimed) AS claimed,
                               count(*) FILTER (WHERE status = :done) AS done
                        FROM agent_jobs
                    """
                    ),
                    {"user": user, "open": JobStatus.OPEN, "claimed": JobStatus.CLAIMED, "done": JobStatus.DONE},
                )
                .mappings()
                .one()
            )
        cursor = jobs[PAGE_SIZE - 1].id if len(jobs) > PAGE_SIZE else None
        return Board(viewer=user, jobs=jobs[:PAGE_SIZE], next_cursor=cursor, counts=BoardCounts.model_validate(counts))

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
        description="Post a Request for Tokens job. Include the inputs and expected deliverable in the brief. "
        "Set size to the rough token cost, link the GitHub issue, and list any providers or models that must "
        "not run the job.",
        openapi_extra=operation_extension(OperationRisk.WRITE),
    )
    def post_job(job: NewJob, user: Annotated[str, Depends(viewer)]) -> Job:
        with engine.begin() as connection:
            row = (
                connection.execute(
                    text(
                        """
                        INSERT INTO agent_jobs (
                            title, brief, poster, size, issue_url,
                            excluded_providers, excluded_models, exclusion_reason
                        ) VALUES (
                            :title, :brief, :poster, :size, :issue_url,
                            CAST(:excluded_providers AS TEXT[]), CAST(:excluded_models AS TEXT[]), :exclusion_reason
                        ) RETURNING *
                    """
                    ),
                    {**job.model_dump(), "poster": user},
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
        claim: Claim | None = None,
    ) -> Job:
        # The revision also protects against a stale action after a release and re-claim.
        with engine.begin() as connection:
            row = (
                connection.execute(
                    text(
                        """
                    UPDATE agent_jobs
                    SET status = :target, claimant = :claimant, result = :result, revision = revision + 1,
                        claimed_provider = CASE WHEN :target = :open THEN NULL
                                                ELSE COALESCE(:provider, claimed_provider) END,
                        claimed_model = CASE WHEN :target = :open THEN NULL
                                             ELSE COALESCE(:model, claimed_model) END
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
                        "provider": claim.provider if claim else None,
                        "model": claim.model if claim else None,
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
        description="Claim an open Request for Tokens job using its current revision. If the job lists "
        "excluded providers, name the provider that will do the work. If it lists excluded models, name the "
        "model. Do not claim a job your model is excluded from.",
        openapi_extra=operation_extension(OperationRisk.WRITE),
    )
    def claim(job_id: int, claim: Claim, user: Annotated[str, Depends(viewer)]) -> Job:
        # Exclusions never change after posting, so this read cannot go stale before the guarded update.
        violation = exclusion_violation(get_job(job_id), claim)
        if violation is not None:
            raise HTTPException(403, violation)
        return update_job(job_id, claim.revision, user, JobStatus.OPEN, JobStatus.CLAIMED, claim=claim)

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
