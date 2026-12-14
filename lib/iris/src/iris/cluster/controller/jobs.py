# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Controller operations for job admission, observation, and lifecycle."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Protocol

from connectrpc.code import Code
from connectrpc.errors import ConnectError
from connectrpc.request import RequestContext
from rigging.openbao import iris_jwt_auth_path
from rigging.openbao_secrets import (
    expand_user_secret_ref,
    secret_groups_for_refs,
    user_owner_for_secret_ref,
    validate_openbao_user_segment,
)
from rigging.secrets import COREWEAVE_SECRET_NAMES, validate_secret_name
from rigging.server_auth import ANONYMOUS_ADMIN, VerifiedIdentity, get_verified_identity, require_identity
from rigging.timing import Duration, ExponentialBackoff, Timestamp
from sqlalchemy import Row, bindparam, func, select

from iris.cluster.bundle import MAX_BUNDLE_SIZE_BYTES, BundleStore, BundleUploadError
from iris.cluster.config import user_admitted
from iris.cluster.constraints import (
    Constraint,
    cluster_directive,
    constraints_from_resources,
    merge_constraints,
    validate_tpu_request,
)
from iris.cluster.controller import ops, reads, writes
from iris.cluster.controller.auth import ADMIN_ROLE, TASK_ROLE, ControllerAuth, authorize_owner_if_configured
from iris.cluster.controller.autoscaler.status import PendingHint
from iris.cluster.controller.backend import (
    BackendCapability,
    BackendKind,
    BackendObservation,
    EgressAllowlistMode,
    JobFeasibilityRequest,
    TaskBackend,
)
from iris.cluster.controller.codec import proto_from_json, reconstruct_launch_job_request, resource_spec_from_job_row
from iris.cluster.controller.db import ControllerDB, Tx
from iris.cluster.controller.federation_budget import FederationBudgets
from iris.cluster.controller.projections.attempt_counts import AttemptCountsProjection
from iris.cluster.controller.reads import TaskJobSummary
from iris.cluster.controller.reconcile.policy import MAX_ACTIVE_TASKS_PER_USER
from iris.cluster.controller.schema import jobs_table, tasks_table
from iris.cluster.controller.storage_creds import (
    StorageCredsDependencies,
    broker_configured,
    mint_storage_credentials_for_user,
    require_active_attempt_uid,
    require_active_task_attempt,
)
from iris.cluster.egress import MAX_EGRESS_RULES, format_egress_rule, parse_egress_rules, validate_egress_rules
from iris.cluster.federation.manager import FederationManager
from iris.cluster.federation.router import RoutingRequest, SubmitDisposition, SubmitPlan
from iris.cluster.federation.store import HandoffState
from iris.cluster.redaction import redact_request_env_vars
from iris.cluster.runtime.sandbox import resolve_egress_policy, task_isolation
from iris.cluster.secrets import validate_task_credentials
from iris.cluster.types import (
    GH_ISSUE_URL,
    LOCAL_ADMIN_SUBMITTER,
    MAX_JOB_DESCRIPTION_CHARS,
    TERMINAL_JOB_STATES,
    USER_JOB_STATES,
    CoschedulingConfig,
    JobCategory,
    JobName,
    is_federated,
    is_job_finished,
)
from iris.preemption import TERMINATION_GRACE_ENV, resolve_termination_grace
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.auth import FEDERATION_PEER_ROLE, AuthzAction, authorize, authorize_resource_owner
from iris.rpc.proto_display import (
    ADMIN_PRIORITY_BAND_VALUES,
    CONTAINER_PROFILE_VALUES,
    PRIORITY_BAND_VALUES,
    job_state_friendly,
    priority_band_name,
    priority_band_rank,
    resolve_container_profile,
    task_state_friendly,
)
from iris.time_proto import timestamp_to_proto
from iris.version import client_revision_date

logger = logging.getLogger(__name__)

WORKDIR_FILE_OFFLOAD_THRESHOLD = 10 * 1024
_JOB_REPLACEMENT_DRAIN_WAIT = Duration.from_seconds(120)
_LOCAL_ADMIN_FEDERATION_DENIED = (
    "A local_admin (CIDR/loopback) identity cannot submit a federated job. "
    "Federating to a remote cluster requires an authenticated user — log in via "
    "IAP or present a user token so the submission carries your identity."
)
_SUBMITTABLE_PRIORITY_BANDS = frozenset((job_pb2.PRIORITY_BAND_INHERIT, *PRIORITY_BAND_VALUES))
FRESHNESS_WINDOW = timedelta(days=14)
MAX_LIST_JOBS_LIMIT = 500
MAX_LIST_JOBS_OFFSET = 5000
_PROTO_INT32_MAX = (1 << 31) - 1
_EMPTY_TASK_SUMMARY = TaskJobSummary(job_id=JobName.from_wire("/_/_empty"))


class JobRuntime(Protocol):
    @property
    def backend(self) -> TaskBackend: ...

    @property
    def backend_observation(self) -> BackendObservation: ...

    @property
    def federation(self) -> FederationManager: ...

    def wake(self) -> None: ...

    def get_job_scheduling_diagnostics(self, job_wire_id: str) -> str | None: ...


@dataclass(frozen=True, slots=True)
class JobDependencies:
    db: ControllerDB
    runtime: JobRuntime
    bundles: BundleStore
    auth: ControllerAuth
    budgets: FederationBudgets
    storage_creds: StorageCredsDependencies | None = None


class JobStatusRow(Protocol):
    job_id: JobName
    state: int
    submitted_at_ms: Timestamp | None
    started_at_ms: Timestamp | None
    finished_at_ms: Timestamp | None
    error: str | None
    exit_code: int | None
    num_tasks: int
    name: str
    backend_id: str | None
    cluster: str


def submitting_user_for_root(
    identity: VerifiedIdentity | None, request: controller_pb2.Controller.LaunchJobRequest
) -> str:
    """Return the submitting principal recorded for a root job."""
    if request.HasField("federation"):
        return request.federation.submitting_user
    if identity is None or identity.user_id == ANONYMOUS_ADMIN.user_id:
        return LOCAL_ADMIN_SUBMITTER
    return identity.user_id


def _child_federation_refusal(job_id: JobName, peer_id: str) -> str:
    """The message refusing to federate child ``job_id`` to ``peer_id``, naming the remedy."""
    return (
        f"Job {job_id} requests a shape no local backend provides, and peer {peer_id!r} advertises it, "
        "but only whole root jobs are federated to a peer — a child job stays on the cluster that "
        f"runs its parent. Submit the root job to {peer_id!r} instead, so its whole tree runs there: "
        f"iris job run --target-cluster {peer_id} -- <command>"
    )


def _check_client_freshness(client_date_str: str, controller_date_str: str, today: date) -> None:
    """Reject an identifiable root client older than the freshness window."""
    if not client_date_str:
        return
    try:
        client_date = date.fromisoformat(client_date_str)
    except ValueError as err:
        raise ConnectError(
            Code.INVALID_ARGUMENT,
            f"client_revision_date must be ISO YYYY-MM-DD, got {client_date_str!r}",
        ) from err
    reference = date.fromisoformat(controller_date_str) if controller_date_str else today
    floor = reference - FRESHNESS_WINDOW
    if client_date < floor:
        measured = (
            f"this controller runs {controller_date_str}" if controller_date_str else "today is " + today.isoformat()
        )
        raise ConnectError(
            Code.FAILED_PRECONDITION,
            f"marin-iris client is too old: your build is {client_date.isoformat()}, "
            f"{measured}, and the oldest client accepted is {floor.isoformat()} "
            f"({FRESHNESS_WINDOW.days} days). A build date is the last commit touching "
            f"lib/iris. From a checkout, merge or rebase onto a newer main; from an "
            f"installed marin-iris, upgrade it and re-run `uv sync`.",
        )


def _clamp_int32(value: int, *, job_id: JobName, field: str) -> int:
    if value > _PROTO_INT32_MAX:
        logger.warning(
            "JobStatus.%s for %s overflowed int32 (%d > %d); clamping. "
            "Investigate the upstream counter — this usually means a task row "
            "has a corrupted failure_count/preemption_count.",
            field,
            job_id.to_wire(),
            value,
            _PROTO_INT32_MAX,
        )
        return _PROTO_INT32_MAX
    return value


def apply_job_status_counts(
    status: job_pb2.JobStatus,
    summary: TaskJobSummary | None,
    job_id: JobName,
    *,
    pre_sync_task_count: int = 0,
) -> None:
    s = summary or _EMPTY_TASK_SUMMARY
    task_count = s.task_count if summary is not None else pre_sync_task_count
    status.failure_count = _clamp_int32(s.failure_count, job_id=job_id, field="failure_count")
    status.preemption_count = _clamp_int32(s.preemption_count, job_id=job_id, field="preemption_count")
    status.task_count = _clamp_int32(task_count, job_id=job_id, field="task_count")
    status.completed_count = _clamp_int32(s.completed_count, job_id=job_id, field="completed_count")
    status.task_state_counts.update(
        {
            task_state_friendly(state): _clamp_int32(count, job_id=job_id, field=f"task_state_counts[{state}]")
            for state, count in s.task_state_counts.items()
        }
    )


def peer_status(cluster: str, handoff_state: int | None, has_reported_tasks: bool) -> int:
    """Return the peer handoff posture for a local or federated job."""
    if not is_federated(cluster):
        return job_pb2.PEER_STATUS_NONE
    if handoff_state == int(HandoffState.HANDOFF_REJECTED):
        return job_pb2.PEER_STATUS_REJECTED
    if has_reported_tasks:
        return job_pb2.PEER_STATUS_SYNCED
    # QUEUED (awaiting a peer with capacity) and PENDING (awaiting the peer's ack) are
    # both pre-registration on the peer, so both read as PENDING_SCHEDULING.
    if handoff_state in (int(HandoffState.PENDING_HANDOFF), int(HandoffState.QUEUED_HANDOFF)):
        return job_pb2.PEER_STATUS_PENDING_SCHEDULING
    return job_pb2.PEER_STATUS_ASSIGNED


def _federated_pending_reason(cluster: str, handoff_state: int | None, peer_status: int, peer_reachable: bool) -> str:
    """Return the user-visible reason for a pending federated job."""
    if handoff_state == int(HandoffState.QUEUED_HANDOFF):
        if not cluster:
            return "Queued for a federation peer to report free capacity"
        if not peer_reachable:
            return f"Peer {cluster} is unreachable; queued until it reconnects"
        return f"Queued for peer {cluster} to report free capacity"
    if peer_status == job_pb2.PEER_STATUS_PENDING_SCHEDULING:
        return f"Awaiting acceptance by peer {cluster}"
    if peer_status == job_pb2.PEER_STATUS_ASSIGNED:
        return f"Handed off to peer {cluster}; awaiting first status report"
    return f"Pending on peer {cluster}"


def _resolve_state_filter(state_filter: str) -> tuple[int, ...] | None:
    """Resolve a ``JobQuery.state_filter`` string into concrete state ids.

    Returns ``USER_JOB_STATES`` when no filter is set, a single-element tuple
    when it matches a known user-visible state, or ``None`` when the filter
    does not match any known state (caller should return an empty page).
    """
    if not state_filter:
        return USER_JOB_STATES
    normalized = state_filter.lower()
    for st in USER_JOB_STATES:
        if job_state_friendly(st) == normalized:
            return (st,)
    return None


def _query_jobs(
    tx,
    query: controller_pb2.Controller.JobQuery,
    state_ids: tuple[int, ...],
) -> tuple[list, int]:
    if query.scope == controller_pb2.Controller.JOB_QUERY_SCOPE_CHILDREN and not query.parent_job_id:
        raise ConnectError(
            Code.INVALID_ARGUMENT,
            "query.parent_job_id is required for JOB_QUERY_SCOPE_CHILDREN",
        )
    return reads.list_jobs(tx, query, state_ids)


def _query_from_list_jobs_request(
    request: controller_pb2.Controller.ListJobsRequest,
) -> controller_pb2.Controller.JobQuery:
    """Return the request's ``JobQuery`` with paging clamped to safe bounds."""
    query = controller_pb2.Controller.JobQuery()
    if request.HasField("query"):
        query.CopyFrom(request.query)

    # Clamp paging: 0 (unset) or out-of-range values default to MAX. Unbounded
    # listing is not supported because downstream per-page work
    # (task_summaries_for_jobs, parent_ids_with_children) grows an IN-clause
    # with one placeholder per returned row.
    if query.limit <= 0 or query.limit > MAX_LIST_JOBS_LIMIT:
        query.limit = MAX_LIST_JOBS_LIMIT
    if query.offset < 0:
        query.offset = 0
    if query.offset > MAX_LIST_JOBS_OFFSET:
        raise ConnectError(
            Code.INVALID_ARGUMENT,
            f"query.offset={query.offset} exceeds MAX_LIST_JOBS_OFFSET={MAX_LIST_JOBS_OFFSET}; "
            "narrow the result set with state_filter/name_filter/parent_job_id instead of paging deeper.",
        )
    return query


def _inject_resource_constraints(
    request: controller_pb2.Controller.LaunchJobRequest,
) -> controller_pb2.Controller.LaunchJobRequest:
    """Merge auto-generated device constraints into a job submission request.

    Constraints derived from ResourceSpecProto.device (device-type, device-variant)
    are merged with any explicit user constraints on the request.  For canonical
    keys the user's explicit constraints replace auto-generated ones, so e.g.
    a user-provided multi-variant IN constraint overrides the single-variant
    EQ constraint from the resource spec.
    """
    auto = constraints_from_resources(request.resources)
    if not auto:
        return request

    user = [Constraint.from_proto(c) for c in request.constraints]
    merged = merge_constraints(auto, user)

    new_request = controller_pb2.Controller.LaunchJobRequest()
    new_request.CopyFrom(request)
    del new_request.constraints[:]
    for c in merged:
        new_request.constraints.append(c.to_proto())
    return new_request


def _get_autoscaler_pending_hints(dependencies: JobDependencies) -> dict[str, PendingHint]:
    return dependencies.runtime.backend_observation.pending_hints


def _task_caller_parent(dependencies: JobDependencies, job_id: JobName) -> Row | None:
    """The parent's job row when a task of that parent launches ``job_id``, else None.

    A task may give its child the admin-gated band or profile its parent already
    holds: inheriting it grants nothing the parent's submitter did not. The
    token's ``job_id`` claim must name the parent, so a task cannot borrow the
    privileges of another job with the same owner.
    """
    identity = get_verified_identity()
    if identity is None or identity.role != TASK_ROLE or job_id.parent is None:
        return None
    if identity.job_id != job_id.parent.to_wire():
        return None
    with dependencies.db.read_snapshot() as snapshot:
        return reads.get_job_detail(snapshot, job_id.parent)


def _profile_is_elevated(profile: int) -> bool:
    return resolve_container_profile(profile) in (
        job_pb2.CONTAINER_PROFILE_DOCKER_ACCESS,
        job_pb2.CONTAINER_PROFILE_PRIVILEGED,
    )


def _authorize_federation_handoff(
    dependencies: JobDependencies,
    identity: VerifiedIdentity | None,
    request: controller_pb2.Controller.LaunchJobRequest,
    job_id: JobName,
) -> None:
    """Authorize an inbound federation handoff (the ``federation`` field is set).

    Only reached with an auth provider configured. A verified federation peer (its
    token yields the ``federation-peer`` role) is admitted only under its own signed
    requester id and only for a submitter this cluster's allowlist permits; a local
    admin (loopback/trusted) is also honored. Any other caller setting ``federation``
    is forging a handoff to run a job as another user. ``local_admin`` is never a
    valid federation submitter, regardless of the allowlist.
    """
    if request.federation.submitting_user == LOCAL_ADMIN_SUBMITTER:
        raise ConnectError(
            Code.PERMISSION_DENIED,
            "A federated job cannot be submitted as local_admin — a CIDR/loopback identity is "
            "never a valid federation submitter. The submitting user must be an authenticated "
            "principal (an IAP or JWT user).",
        )
    if identity is not None and identity.role == FEDERATION_PEER_ROLE:
        if request.federation.requester_id != identity.user_id:
            raise ConnectError(
                Code.PERMISSION_DENIED,
                f"Federation requester {request.federation.requester_id!r} does not match "
                f"the authenticated peer {identity.user_id!r}",
            )
        if not user_admitted(dependencies.auth.allowed_submitters, request.federation.submitting_user):
            raise ConnectError(
                Code.PERMISSION_DENIED,
                f"Submitter {request.federation.submitting_user!r} is not admitted for federation to this cluster",
            )
    elif identity is None or identity.role != ADMIN_ROLE:
        raise ConnectError(Code.PERMISSION_DENIED, "The federation handoff field may only be set by a trusted peer.")
    if not job_id.is_root:
        raise ConnectError(Code.INVALID_ARGUMENT, "A federation handoff must be a root job.")


def _authorize_job_actor(dependencies: JobDependencies, job_id: JobName) -> None:
    """Authorize an owner, admin, or originating federation peer for a job."""
    if not dependencies.auth.provider:
        return
    identity = get_verified_identity()
    if identity is not None and identity.role == FEDERATION_PEER_ROLE:
        with dependencies.db.read_snapshot() as snapshot:
            handoff = reads.received_handoff(snapshot, job_id)
        if handoff is not None and handoff.requester_id == identity.user_id:
            return
        raise ConnectError(Code.PERMISSION_DENIED, f"Peer {identity.user_id!r} did not federate job {job_id}")
    authorize_resource_owner(job_id.user)


def _wait_until_job_drained(dependencies: JobDependencies, job_id: JobName, wait: Duration) -> bool:
    """Wait until a job has no unfinished worker-bound attempts."""

    def drained() -> bool:
        with dependencies.db.read_snapshot() as tx:
            return not reads.has_unfinished_worker_attempts(tx, job_id)

    return ExponentialBackoff(initial=1.0, maximum=10.0, factor=2).wait_until(drained, timeout=wait)


def _replace_finished_job(
    cur: Tx,
    job_id: JobName,
    *,
    record_tombstone: bool = True,
) -> bool:
    """Remove a terminal job, returning whether unfinished attempts require a drain."""
    if reads.has_unfinished_worker_attempts(cur, job_id):
        return True
    ops.job.remove_finished(cur, job_id, record_tombstone=record_tombstone)
    return False


def _admit_federated_resubmit(
    cur: Tx,
    job_id: JobName,
    request: controller_pb2.Controller.LaunchJobRequest,
) -> controller_pb2.Controller.LaunchJobResponse | None:
    """Federation-aware admission for a handoff whose job id already exists.

    A delivery repeating the stored nonce from the same requester is an
    idempotent replay: return the existing job and re-report its state, so a
    parent whose sync cursor already consumed this job's deltas still
    converges. The same requester with a new nonce is a fresh incarnation
    (the parent replaced its finished job and resubmitted): return ``None``
    and the caller applies the generic ``existing_job_policy``. Anything
    else — a local job, a different requester's job, or a SENT handle — is a
    collision: raise ``ALREADY_EXISTS``.
    """
    handoff = reads.received_handoff(cur, job_id)
    if handoff is None or handoff.requester_id != request.federation.requester_id:
        raise ConnectError(
            Code.ALREADY_EXISTS,
            f"Job {job_id} already exists and was not handed off by {request.federation.requester_id!r}",
        )
    if handoff.handoff_nonce != request.federation.handoff_nonce:
        return None
    writes.record_federation_change(cur, job_id)
    return controller_pb2.Controller.LaunchJobResponse(job_id=job_id.to_wire())


def _queue_federated_job(
    dependencies: JobDependencies,
    job_id: JobName,
    request: controller_pb2.Controller.LaunchJobRequest,
    pinned_peer_id: str,
    submitting_user: str,
) -> controller_pb2.Controller.LaunchJobResponse:
    """Queue a root job for federation and return its stable job ID."""
    assert job_id.is_root, f"only whole root jobs may be federated to a peer; got {job_id}"
    dependencies.runtime.federation.queue_federated(
        local_job_id=job_id,
        request=request,
        pinned_peer_id=pinned_peer_id,
        owner_principal=job_id.user,
        submitting_user=submitting_user,
    )
    return controller_pb2.Controller.LaunchJobResponse(job_id=job_id.to_wire())


@dataclass(frozen=True, slots=True)
class LaunchIdentity:
    job_id: JobName
    received_handoff: bool
    submitting_user: str
    budget_user: str


def _validate_openbao_submitting_user(submitting_user: str) -> str:
    """Require an authenticated, ACL-safe submitting user identity for OpenBao secret refs."""
    if not submitting_user or submitting_user == LOCAL_ADMIN_SUBMITTER:
        raise ConnectError(
            Code.PERMISSION_DENIED,
            "OpenBao secret_refs require an authenticated user identity (local_admin is not permitted)",
        )
    try:
        return validate_openbao_user_segment(submitting_user)
    except ValueError as error:
        raise ConnectError(Code.PERMISSION_DENIED, str(error)) from None


def _validate_secret_ref_access(
    dependencies: JobDependencies,
    secret_refs: Sequence[str],
    submitting_user: str,
) -> tuple[str, ...]:
    """Validate ownership and team membership for validated ``secret_refs``.

    Returns all secret groups that ``submitting_user`` is admitted to under
    ``auth.secret_group_members`` so concurrent logins for the same user on one
    OpenBao mount never strip each other's external group memberships.
    """
    validated_user = _validate_openbao_submitting_user(submitting_user)
    try:
        required_groups = secret_groups_for_refs(secret_refs)
    except ValueError as error:
        raise ConnectError(Code.INVALID_ARGUMENT, str(error)) from None

    for ref in secret_refs:
        owner = user_owner_for_secret_ref(ref)
        if owner is not None and owner != validated_user:
            raise ConnectError(
                Code.PERMISSION_DENIED,
                f"OpenBao secret ref {ref!r} belongs to {owner!r}, not submitting user {validated_user!r}",
            )

    admitted_groups = tuple(
        sorted(
            group
            for group, allowed_members in dependencies.auth.secret_group_members.items()
            if allowed_members and user_admitted(allowed_members, validated_user)
        )
    )
    admitted_set = frozenset(admitted_groups)
    for group in required_groups:
        if group not in admitted_set:
            raise ConnectError(
                Code.PERMISSION_DENIED,
                f"User {validated_user!r} is not authorized for OpenBao secret group {group!r}",
            )
    return admitted_groups


def _resolve_launch_secret_refs(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.LaunchJobRequest,
    launch: LaunchIdentity,
) -> None:
    """Inherit parent ``secret_refs`` for non-isolated children, expand ``users/me/``, and enforce access."""
    if (
        launch.job_id.parent is not None
        and request.container_profile != job_pb2.CONTAINER_PROFILE_SANDBOX
        and request.environment.secret_behavior != job_pb2.SECRET_BEHAVIOR_ISOLATE
    ):
        with dependencies.db.read_snapshot() as snapshot:
            parent = reads.get_job_detail(snapshot, launch.job_id.parent)
        if parent is not None and parent.environment_json:
            parent_env = proto_from_json(parent.environment_json, job_pb2.EnvironmentConfig)
            if parent_env.secret_refs:
                merged = list(dict.fromkeys((*parent_env.secret_refs, *request.environment.secret_refs)))
                del request.environment.secret_refs[:]
                request.environment.secret_refs.extend(merged)

    if not request.environment.secret_refs:
        return

    validated_user = _validate_openbao_submitting_user(launch.submitting_user)
    try:
        expanded = list(
            dict.fromkeys(expand_user_secret_ref(ref, validated_user) for ref in request.environment.secret_refs)
        )
    except ValueError as error:
        raise ConnectError(Code.INVALID_ARGUMENT, str(error)) from None
    del request.environment.secret_refs[:]
    request.environment.secret_refs.extend(expanded)
    _validate_secret_ref_access(dependencies, request.environment.secret_refs, validated_user)


def _validate_launch_request(
    request: controller_pb2.Controller.LaunchJobRequest,
) -> JobName:
    if TERMINATION_GRACE_ENV in request.environment.env_vars:
        raise ConnectError(Code.INVALID_ARGUMENT, f"{TERMINATION_GRACE_ENV} is reserved for Iris runtime metadata")
    try:
        validate_task_credentials(request.environment.env_vars, request.environment.secrets)
        for name in request.environment.secrets:
            validate_secret_name(name)
        requested_grace = (
            Duration.from_ms(request.termination_grace.milliseconds) if request.HasField("termination_grace") else None
        )
        grace = resolve_termination_grace(requested_grace)
    except ValueError as error:
        raise ConnectError(Code.INVALID_ARGUMENT, str(error)) from None
    request.termination_grace.milliseconds = grace.to_ms()
    if not request.name:
        raise ConnectError(Code.INVALID_ARGUMENT, "Job name is required")
    if request.tags.category and request.tags.category not in JobCategory:
        raise ConnectError(
            Code.INVALID_ARGUMENT,
            f"Job tag category {request.tags.category!r} is not one of {', '.join(JobCategory)}",
        )
    if len(request.description) > MAX_JOB_DESCRIPTION_CHARS:
        raise ConnectError(
            Code.INVALID_ARGUMENT,
            f"Job description has {len(request.description)} characters; the limit is {MAX_JOB_DESCRIPTION_CHARS}",
        )
    if request.tags.gh_issue and not GH_ISSUE_URL.fullmatch(request.tags.gh_issue):
        raise ConnectError(
            Code.INVALID_ARGUMENT,
            f"Job tag gh_issue {request.tags.gh_issue!r} is not https://github.com/<owner>/<repo>/issues/<n> "
            "with a lowercase owner and repository",
        )
    if request.HasField("coscheduling"):
        try:
            CoschedulingConfig(
                group_by=request.coscheduling.group_by,
                group_sizes=tuple(request.coscheduling.group_sizes),
            ).validate(request.replicas)
        except ValueError as error:
            raise ConnectError(Code.INVALID_ARGUMENT, str(error)) from None
    return JobName.from_wire(request.name)


def _authorize_task_launch(
    dependencies: JobDependencies,
    identity: VerifiedIdentity,
    requested_job_id: JobName,
) -> None:
    """Restrict a task token's LaunchJob calls to descendants of its active job and attempt.

    Task tokens stay valid for 30 days and cannot be revoked, and a finished job's
    name can be reused. Requiring subtree containment, a non-terminal caller job,
    and an active attempt_uid (when present, or unconditionally on Kubernetes and
    broker-configured clusters) prevents a finished task from launching root or
    unrelated jobs or triggering fresh storage credential mints.
    """
    if not identity.job_id:
        raise ConnectError(Code.PERMISSION_DENIED, "task token does not name a job")
    try:
        caller_job_id = JobName.from_wire(identity.job_id)
    except ValueError as exc:
        raise ConnectError(Code.PERMISSION_DENIED, f"task token has invalid job_id {identity.job_id!r}") from exc

    if not caller_job_id.is_ancestor_of(requested_job_id, include_self=False):
        raise ConnectError(
            Code.PERMISSION_DENIED,
            f"task token for {caller_job_id} may only launch descendant jobs, not {requested_job_id}",
        )

    attempt_uid = identity.attempt_uid
    require_attempt_uid = dependencies.runtime.backend.descriptor.kind == BackendKind.KUBERNETES or broker_configured(
        dependencies.storage_creds
    )
    if attempt_uid is None and require_attempt_uid:
        raise ConnectError(Code.PERMISSION_DENIED, "task token does not name an attempt")

    with dependencies.db.read_snapshot() as snapshot:
        caller_state = reads.get_job_state(snapshot, caller_job_id)
        if caller_state is None or caller_state in TERMINAL_JOB_STATES:
            raise ConnectError(Code.PERMISSION_DENIED, f"task token job {caller_job_id} is not active")
        if attempt_uid is not None:
            require_active_attempt_uid(
                snapshot,
                attempt_uid,
                expected_job_id=caller_job_id,
                expected_user_id=identity.user_id,
            )


def _authorize_launch(
    dependencies: JobDependencies,
    identity: VerifiedIdentity | None,
    request: controller_pb2.Controller.LaunchJobRequest,
    context: RequestContext | None,
    requested_job_id: JobName,
    received_handoff: bool,
) -> None:
    if received_handoff and dependencies.auth.provider:
        _authorize_federation_handoff(dependencies, identity, request, requested_job_id)
    if dependencies.auth.provider and not received_handoff and identity is not None and identity.role == TASK_ROLE:
        _authorize_task_launch(dependencies, identity, requested_job_id)
    if requested_job_id.is_root and context is not None and not received_handoff:
        _check_client_freshness(request.client_revision_date, client_revision_date(), date.today())


def _launch_job_id(
    dependencies: JobDependencies,
    identity: VerifiedIdentity | None,
    requested_job_id: JobName,
    received_handoff: bool,
) -> JobName:
    job_id = requested_job_id
    if (
        dependencies.auth.provider
        and identity is not None
        and job_id.is_root
        and identity.role != ADMIN_ROLE
        and not received_handoff
    ):
        job_id = JobName.root(identity.user_id, job_id.name)
    if dependencies.auth.provider and identity is not None and not job_id.is_root:
        authorize_owner_if_configured(dependencies.auth, job_id.user)
    return job_id


def _launch_submitting_user(
    dependencies: JobDependencies,
    identity: VerifiedIdentity | None,
    request: controller_pb2.Controller.LaunchJobRequest,
    job_id: JobName,
) -> str:
    submitting_user = submitting_user_for_root(identity, request)
    if job_id.parent is None:
        return submitting_user
    with dependencies.db.read_snapshot() as snapshot:
        root_submitting_user = reads.get_job_submitting_user(snapshot, job_id.root_job)
    if root_submitting_user is not None:
        return root_submitting_user
    return submitting_user


def _launch_identity(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.LaunchJobRequest,
    context: RequestContext | None,
    requested_job_id: JobName,
) -> LaunchIdentity:
    """Authorize the caller and resolve the owner and budget identities."""
    identity = get_verified_identity()
    received_handoff = request.HasField("federation")
    _authorize_launch(dependencies, identity, request, context, requested_job_id, received_handoff)
    job_id = _launch_job_id(dependencies, identity, requested_job_id, received_handoff)
    submitting_user = _launch_submitting_user(dependencies, identity, request, job_id)
    return LaunchIdentity(
        job_id=job_id,
        received_handoff=received_handoff,
        submitting_user=submitting_user,
        budget_user=job_id.user,
    )


def _resolve_launch_priority(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.LaunchJobRequest,
    launch: LaunchIdentity,
) -> int:
    """Resolve INHERIT and enforce the caller's priority ceiling."""
    if request.priority_band not in _SUBMITTABLE_PRIORITY_BANDS:
        raise ConnectError(
            Code.INVALID_ARGUMENT,
            f"Unknown priority_band {int(request.priority_band)}; "
            f"expected one of {sorted(_SUBMITTABLE_PRIORITY_BANDS)}",
        )
    inherited_band: int | None = None
    if request.priority_band == job_pb2.PRIORITY_BAND_INHERIT and launch.job_id.parent is not None:
        with dependencies.db.read_snapshot() as snapshot:
            inherited_band = reads.get_priority_bands(snapshot, [launch.job_id.parent])[launch.job_id.parent]
    max_band = dependencies.budgets.snapshot().user(launch.budget_user).max_band
    band = ops.job.resolve_priority_band(int(request.priority_band), inherited_band, max_band)
    request.priority_band = band
    if launch.received_handoff and (
        not dependencies.budgets.parent_id or request.federation.requester_id == dependencies.budgets.parent_id
    ):
        return band
    if band in ADMIN_PRIORITY_BAND_VALUES and dependencies.auth.provider and not launch.received_handoff:
        parent = _task_caller_parent(dependencies, launch.job_id)
        if parent is None or priority_band_rank(band) < priority_band_rank(int(parent.priority_band)):
            authorize(AuthzAction.MANAGE_BUDGETS)
        return band
    if priority_band_rank(band) < priority_band_rank(max_band):
        raise ConnectError(
            Code.PERMISSION_DENIED,
            f"Budget identity {launch.budget_user} cannot submit {priority_band_name(band)} jobs "
            f"(max band: {priority_band_name(max_band)}). "
            f"Resubmit with `--priority {priority_band_name(max_band).lower()}` "
            f"(e.g. `--priority batch`) to launch opportunistically, or ping @Helw150 "
            f"to request a higher band for {launch.budget_user}.",
        )
    return band


def _validate_launch_profile(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.LaunchJobRequest,
    launch: LaunchIdentity,
) -> None:
    """Authorize elevated profiles and reject unsupported runtime combinations."""
    # Backends treat an unrecognized profile as DEFAULT, which would silently drop
    # the isolation a newer client asked for.
    if resolve_container_profile(request.container_profile) not in CONTAINER_PROFILE_VALUES:
        raise ConnectError(
            Code.INVALID_ARGUMENT, f"Unknown container profile {request.container_profile}; upgrade the controller"
        )
    if _profile_is_elevated(request.container_profile):
        if dependencies.auth.provider and not launch.received_handoff:
            parent = _task_caller_parent(dependencies, launch.job_id)
            if parent is None or resolve_container_profile(parent.container_profile) != resolve_container_profile(
                request.container_profile
            ):
                authorize(AuthzAction.SET_CONTAINER_PROFILE)
        logger.info(
            "Job %s using elevated container profile %s",
            launch.job_id.to_wire(),
            job_pb2.ContainerProfile.Name(request.container_profile),
        )
    if (
        resolve_container_profile(request.container_profile) == job_pb2.CONTAINER_PROFILE_DOCKER_ACCESS
        and BackendCapability.WORKER_FLEET not in dependencies.runtime.backend.descriptor.capabilities
    ):
        raise ConnectError(
            Code.INVALID_ARGUMENT,
            "Container profile docker_access requires the docker worker backend (it mounts the "
            "host docker socket); this cluster's backend does not support it. Use a privileged "
            "profile with an in-pod runtime, or submit to a docker-worker cluster.",
        )
    if request.container_profile in (
        job_pb2.CONTAINER_PROFILE_GVISOR,
        job_pb2.CONTAINER_PROFILE_SANDBOX,
        job_pb2.CONTAINER_PROFILE_USERNS,
    ) and (request.resources.device.WhichOneof("device") in ("gpu", "tpu")):
        raise ConnectError(
            Code.INVALID_ARGUMENT,
            "SANDBOX, USERNS, and legacy GVISOR container profiles are CPU-only: Iris does not pass a GPU "
            "or TPU into those profiles. Use the default or privileged profile for accelerator tasks.",
        )
    if request.container_profile == job_pb2.CONTAINER_PROFILE_SANDBOX and (request.bundle_blob or request.bundle_id):
        raise ConnectError(
            Code.INVALID_ARGUMENT,
            "Container profile sandbox runs a self-contained image and accepts no workspace bundle; "
            "submit without a workspace.",
        )
    _validate_egress(request)
    if request.container_profile == job_pb2.CONTAINER_PROFILE_GVISOR:
        logger.warning(
            "Job %s uses deprecated CONTAINER_PROFILE_GVISOR; upgrade the submitter to SANDBOX",
            launch.job_id.to_wire(),
        )


def _validate_egress(request: controller_pb2.Controller.LaunchJobRequest) -> None:
    """Validate the requested egress.

    Rejects an unknown policy, a SANDBOX job on a policy that reaches the
    controller, a malformed or excessive rule list, and rules alongside an
    explicit policy other than ALLOWLIST. An UNSPECIFIED policy is left
    unresolved; its rules take effect only if it resolves to ALLOWLIST.
    """
    try:
        validate_egress_rules(request.egress_allow)
        if request.egress_policy == job_pb2.EGRESS_POLICY_UNSPECIFIED:
            return
        if request.egress_allow and request.egress_policy != job_pb2.EGRESS_POLICY_ALLOWLIST:
            raise ValueError("Egress rules require egress policy allowlist")
        resolve_egress_policy(request.container_profile, request.egress_policy)
    except ValueError as e:
        raise ConnectError(Code.INVALID_ARGUMENT, str(e)) from e


def _resolve_egress(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.LaunchJobRequest,
    launch: LaunchIdentity,
) -> None:
    """Resolve the egress policy in place for a job that runs here.

    A child job with an UNSPECIFIED policy inherits its parent's policy and
    rules, so a job tree that opted out of the allowlist, or added rules,
    keeps that choice. A root job, and a SANDBOX child, takes the cluster's
    default: ALLOWLIST where the backend defaults to it and the job is not
    SANDBOX, otherwise its profile's default. A job on ALLOWLIST that the
    backend cannot enforce for it runs on CLUSTER instead, with a warning, so
    the stored policy is the one the job runs under. A job queued for a
    federation peer is not resolved here; the peer resolves it.
    """
    mode = dependencies.runtime.backend.egress_allowlist_mode(request)
    if request.egress_policy == job_pb2.EGRESS_POLICY_UNSPECIFIED:
        _resolve_unspecified_egress(dependencies, request, launch, mode)
    if request.egress_policy == job_pb2.EGRESS_POLICY_ALLOWLIST and mode is EgressAllowlistMode.UNAVAILABLE:
        logger.warning(
            "Job %s uses egress policy allowlist, which this cluster cannot enforce for it; "
            "it runs on the cluster network",
            launch.job_id.to_wire(),
        )
        request.egress_policy = job_pb2.EGRESS_POLICY_CLUSTER


def _resolve_unspecified_egress(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.LaunchJobRequest,
    launch: LaunchIdentity,
    mode: EgressAllowlistMode,
) -> None:
    parent_id = launch.job_id.parent
    if parent_id is not None and request.container_profile != job_pb2.CONTAINER_PROFILE_SANDBOX:
        with dependencies.db.read_snapshot() as snapshot:
            parent = reads.get_job_detail(snapshot, parent_id)
        if parent is not None and parent.egress_policy != job_pb2.EGRESS_POLICY_UNSPECIFIED:
            request.egress_policy = parent.egress_policy
            _inherit_egress_rules(request, parse_egress_rules(parent.egress_allow_json))
            return
    if request.container_profile != job_pb2.CONTAINER_PROFILE_SANDBOX and mode is EgressAllowlistMode.DEFAULT:
        request.egress_policy = job_pb2.EGRESS_POLICY_ALLOWLIST
        return
    request.egress_policy = resolve_egress_policy(request.container_profile, job_pb2.EGRESS_POLICY_UNSPECIFIED)


def _inherit_egress_rules(
    request: controller_pb2.Controller.LaunchJobRequest, parent_rules: list[job_pb2.EgressRule]
) -> None:
    """Add the parent's rules that the job does not already declare, within ``MAX_EGRESS_RULES``."""
    declared = {format_egress_rule(rule) for rule in request.egress_allow}
    inherited = {format_egress_rule(rule): rule for rule in parent_rules}
    for key in declared:
        inherited.pop(key, None)
    if len(request.egress_allow) + len(inherited) > MAX_EGRESS_RULES:
        raise ConnectError(
            Code.INVALID_ARGUMENT,
            f"Job declares {len(request.egress_allow)} egress rules and inherits {len(inherited)} more from its "
            f"parent; at most {MAX_EGRESS_RULES} are allowed",
        )
    request.egress_allow.extend(inherited.values())


def _validate_launch_capacity(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.LaunchJobRequest,
    launch: LaunchIdentity,
) -> None:
    """Enforce the active-task cap and require a live parent for child jobs."""
    incoming_tasks = int(request.replicas)
    if incoming_tasks > 0:
        with dependencies.db.read_snapshot() as snapshot:
            active_tasks = reads.count_active_tasks_for_budget_user(snapshot, launch.budget_user)
        if active_tasks + incoming_tasks > MAX_ACTIVE_TASKS_PER_USER:
            raise ConnectError(
                Code.RESOURCE_EXHAUSTED,
                f"Budget identity {launch.budget_user} has {active_tasks} active task(s); submitting "
                f"{incoming_tasks} more would exceed the per-user cap of "
                f"{MAX_ACTIVE_TASKS_PER_USER}. Wait for running tasks to finish, or "
                f"structure the work as a launcher job that admits tasks gradually.",
            )

    if launch.job_id.parent is None:
        return
    with dependencies.db.read_snapshot() as snapshot:
        parent_state = reads.get_job_state(snapshot, launch.job_id.parent)
    if parent_state is None:
        raise ConnectError(
            Code.FAILED_PRECONDITION,
            f"Cannot submit job: parent job {launch.job_id.parent} is absent from the database",
        )
    if parent_state in TERMINAL_JOB_STATES:
        raise ConnectError(
            Code.FAILED_PRECONDITION,
            f"Cannot submit job: parent job {launch.job_id.parent} has terminated "
            f"(state={job_pb2.JobState.Name(parent_state)})",
        )


def _prepare_job_slot(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.LaunchJobRequest,
    launch: LaunchIdentity,
) -> controller_pb2.Controller.LaunchJobResponse | None:
    """Apply the existing-job policy and drain a predecessor when necessary."""
    needs_drain = False
    record_tombstone = not launch.received_handoff
    with dependencies.db.transaction() as cur:
        existing_state = reads.get_job_state(cur, launch.job_id)
        if existing_state is None:
            return None
        if launch.received_handoff:
            replay = _admit_federated_resubmit(cur, launch.job_id, request)
            if replay is not None:
                return replay
        policy = request.existing_job_policy
        if policy == job_pb2.EXISTING_JOB_POLICY_ERROR:
            raise ConnectError(
                Code.ALREADY_EXISTS,
                f"Job {launch.job_id} already exists (state={job_pb2.JobState.Name(existing_state)})",
            )
        if policy == job_pb2.EXISTING_JOB_POLICY_KEEP:
            if not is_job_finished(existing_state):
                return controller_pb2.Controller.LaunchJobResponse(job_id=launch.job_id.to_wire())
            needs_drain = _replace_finished_job(cur, launch.job_id, record_tombstone=record_tombstone)
        elif policy == job_pb2.EXISTING_JOB_POLICY_RECREATE:
            if not is_job_finished(existing_state):
                if dependencies.runtime.backend.descriptor.kind is BackendKind.KUBERNETES:
                    raise ConnectError(
                        Code.FAILED_PRECONDITION,
                        f"Cannot recreate active Kubernetes job {launch.job_id}: cancel it, verify its pods have "
                        "disappeared, then submit the replacement",
                    )
                ops.job.cancel(cur, job_id=launch.job_id, reason="Replaced by new submission")
                needs_drain = True
            else:
                needs_drain = _replace_finished_job(cur, launch.job_id, record_tombstone=record_tombstone)
        elif is_job_finished(existing_state):
            logger.info(
                "Replacing finished job %s (state=%s) with new submission",
                launch.job_id,
                job_pb2.JobState.Name(existing_state),
            )
            needs_drain = _replace_finished_job(cur, launch.job_id, record_tombstone=record_tombstone)
        else:
            raise ConnectError(Code.ALREADY_EXISTS, f"Job {launch.job_id} already exists and is still running")

    if not needs_drain:
        return None
    dependencies.runtime.wake()
    if not _wait_until_job_drained(dependencies, launch.job_id, _JOB_REPLACEMENT_DRAIN_WAIT):
        logger.warning(
            "Job %s did not drain within %ss; force-reaping predecessor and proceeding",
            launch.job_id,
            _JOB_REPLACEMENT_DRAIN_WAIT.to_seconds(),
        )
    with dependencies.db.transaction() as cur:
        ops.job.remove_finished(cur, launch.job_id, record_tombstone=record_tombstone)
    return None


def _store_launch_payload(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.LaunchJobRequest,
) -> controller_pb2.Controller.LaunchJobRequest:
    """Store large bundle and workdir payloads and return the normalized request."""
    if request.bundle_blob:
        bundle_size = len(request.bundle_blob)
        if bundle_size > MAX_BUNDLE_SIZE_BYTES:
            bundle_size_mb = bundle_size / (1024 * 1024)
            max_size_mb = MAX_BUNDLE_SIZE_BYTES / (1024 * 1024)
            raise ConnectError(
                Code.INVALID_ARGUMENT,
                f"Bundle size {bundle_size_mb:.1f}MB exceeds maximum {max_size_mb:.0f}MB",
            )
        normalized = controller_pb2.Controller.LaunchJobRequest()
        normalized.CopyFrom(request)
        normalized.ClearField("bundle_blob")
        normalized.bundle_id = dependencies.bundles.write(request.bundle_blob)
        request = normalized

    large_files = {
        name: data
        for name, data in request.entrypoint.workdir_files.items()
        if len(data) > WORKDIR_FILE_OFFLOAD_THRESHOLD
    }
    if not large_files:
        return request
    normalized = controller_pb2.Controller.LaunchJobRequest()
    normalized.CopyFrom(request)
    for name, data in large_files.items():
        blob_id = dependencies.bundles.write(data)
        del normalized.entrypoint.workdir_files[name]
        normalized.entrypoint.workdir_file_refs[name] = blob_id
        logger.info("Externalized workdir file %s (%d bytes) as blob %s", name, len(data), blob_id[:12])
    return normalized


def _plan_launch(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.LaunchJobRequest,
    launch: LaunchIdentity,
) -> SubmitPlan:
    """Validate placement before replacing an existing job or storing payloads."""
    constraints = [Constraint.from_proto(constraint) for constraint in request.constraints]
    tpu_error = validate_tpu_request(request.resources, constraints)
    if tpu_error:
        raise ConnectError(Code.INVALID_ARGUMENT, tpu_error)

    cluster_pin = cluster_directive(constraints)
    if cluster_pin is not None and not dependencies.runtime.federation.has_peer(cluster_pin):
        raise ConnectError(
            Code.INVALID_ARGUMENT,
            f"Job {launch.job_id} pins cluster {cluster_pin!r}, which is not a configured federation peer.",
        )
    error = dependencies.runtime.backend.job_feasibility(
        JobFeasibilityRequest(
            constraints=constraints,
            replicas=request.replicas if request.HasField("coscheduling") else None,
            resources=request.resources,
        )
    )
    if launch.received_handoff:
        plan = SubmitPlan(SubmitDisposition.LOCAL)
    else:
        plan = dependencies.runtime.federation.classify_submit(
            RoutingRequest(
                constraints=constraints,
                local_feasible=error is None,
                cluster_pin=cluster_pin or "",
            )
        )

    if plan.disposition == SubmitDisposition.QUEUE:
        if not launch.job_id.is_root:
            raise ConnectError(
                Code.INVALID_ARGUMENT,
                _child_federation_refusal(launch.job_id, plan.pinned_peer_id),
            )
        if dependencies.auth.provider and launch.submitting_user == LOCAL_ADMIN_SUBMITTER:
            raise ConnectError(Code.PERMISSION_DENIED, _LOCAL_ADMIN_FEDERATION_DENIED)
    if plan.disposition == SubmitDisposition.REJECT:
        reason = error or "no local backend or peer can host it"
        raise ConnectError(
            Code.FAILED_PRECONDITION,
            f"Job {launch.job_id} is unschedulable: {reason} (constraints: {constraints})",
        )
    return plan


def _insert_local_job(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.LaunchJobRequest,
    launch: LaunchIdentity,
    priority_band: int,
) -> controller_pb2.Controller.LaunchJobResponse:
    """Insert the admitted local job, fencing a concurrent submission."""
    with dependencies.db.transaction() as cur:
        if reads.get_job_state(cur, launch.job_id) is not None:
            if launch.received_handoff:
                replay = _admit_federated_resubmit(cur, launch.job_id, request)
                if replay is not None:
                    return replay
                raise ConnectError(
                    Code.ALREADY_EXISTS,
                    f"Job {launch.job_id} already exists (concurrent submission)",
                )
            if request.existing_job_policy == job_pb2.EXISTING_JOB_POLICY_KEEP:
                return controller_pb2.Controller.LaunchJobResponse(job_id=launch.job_id.to_wire())
            raise ConnectError(
                Code.ALREADY_EXISTS,
                f"Job {launch.job_id} already exists (concurrent submission)",
            )
        ops.job.submit(
            cur,
            job_id=launch.job_id,
            request=request,
            ts=Timestamp.now(),
            priority_band=priority_band,
            submitting_user=launch.submitting_user,
        )
    dependencies.runtime.wake()

    with dependencies.db.read_snapshot() as snapshot:
        num_tasks = snapshot.execute(select(func.count()).where(tasks_table.c.job_id == launch.job_id)).scalar() or 0
    logger.info("Job %s submitted with %d task(s)", launch.job_id, num_tasks)
    return controller_pb2.Controller.LaunchJobResponse(job_id=launch.job_id.to_wire())


def _provision_storage_credentials(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.LaunchJobRequest,
    launch: LaunchIdentity,
) -> controller_pb2.Controller.LaunchJobRequest:
    """Strip user-supplied static CoreWeave keys and auto-mint short-lived WIF keys.

    Static ``CW_KEY_ID`` / ``CW_KEY_SECRET`` values submitted by callers are
    always stripped when the storage credential broker is configured; non-sandbox
    jobs receive freshly minted temporary CoreWeave S3 credentials for the
    submitting user via OpenBao OIDC -> CoreWeave WIF.
    """
    if not broker_configured(dependencies.storage_creds):
        return request
    assert dependencies.storage_creds is not None

    updated = controller_pb2.Controller.LaunchJobRequest()
    updated.CopyFrom(request)
    for name in COREWEAVE_SECRET_NAMES:
        updated.environment.secrets.pop(name, None)
        updated.environment.env_vars.pop(name, None)

    if updated.container_profile == job_pb2.CONTAINER_PROFILE_SANDBOX:
        return updated

    creds = mint_storage_credentials_for_user(
        dependencies.storage_creds,
        user_id=launch.submitting_user,
    )
    key_id_name, key_secret_name = COREWEAVE_SECRET_NAMES
    updated.environment.secrets[key_id_name] = creds.access_key_id
    updated.environment.secrets[key_secret_name] = creds.secret_access_key
    return updated


def launch_job(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.LaunchJobRequest,
    ctx: RequestContext | None,
) -> controller_pb2.Controller.LaunchJobResponse:
    """Submit a new job to the controller.

    The job is expanded into tasks based on the replicas field
    (defaulting to 1). Each task has ID "/job/.../index".
    """
    requested_job_id = _validate_launch_request(request)
    launch = _launch_identity(dependencies, request, ctx, requested_job_id)
    _resolve_launch_secret_refs(dependencies, request, launch)
    band = _resolve_launch_priority(dependencies, request, launch)
    _validate_launch_profile(dependencies, request, launch)
    _validate_launch_capacity(dependencies, request, launch)

    request = _inject_resource_constraints(request)
    request = _provision_storage_credentials(dependencies, request, launch)
    plan = _plan_launch(dependencies, request, launch)
    if plan.disposition == SubmitDisposition.LOCAL:
        _resolve_egress(dependencies, request, launch)
        if request.coscheduling.group_sizes and dependencies.runtime.backend.descriptor.kind != BackendKind.KUBERNETES:
            raise ConnectError(Code.INVALID_ARGUMENT, "coscheduling group_sizes requires the Kubernetes backend")
        error = dependencies.runtime.backend.validate_job(request)
        if error:
            raise ConnectError(Code.INVALID_ARGUMENT, error)
    if request.environment.secret_refs:
        if not task_isolation(request.container_profile, request.egress_policy).supports_openbao_secrets:
            raise ConnectError(
                Code.INVALID_ARGUMENT,
                "OpenBao secret_refs require a non-SANDBOX profile with CLUSTER or ALLOWLIST egress "
                "(set SecretBehavior.ISOLATE to drop inherited secrets)",
            )
        if plan.disposition == SubmitDisposition.LOCAL:
            if dependencies.runtime.backend.descriptor.kind != BackendKind.KUBERNETES:
                raise ConnectError(Code.INVALID_ARGUMENT, "OpenBao secret_refs require the Kubernetes backend")
            if not dependencies.auth.openbao_api_addr or not dependencies.auth.cluster_name:
                raise ConnectError(
                    Code.INVALID_ARGUMENT,
                    "OpenBao task secrets are not configured on this cluster "
                    "(auth.openbao_api_addr or cluster name is unset)",
                )

    existing = _prepare_job_slot(dependencies, request, launch)
    if existing is not None:
        return existing

    try:
        request = _store_launch_payload(dependencies, request)
    except BundleUploadError as exc:
        raise ConnectError(Code.UNAVAILABLE, f"Job {launch.job_id} creation failed: {exc}") from exc
    if plan.disposition == SubmitDisposition.QUEUE:
        return _queue_federated_job(
            dependencies,
            launch.job_id,
            request,
            plan.pinned_peer_id,
            launch.submitting_user,
        )
    return _insert_local_job(dependencies, request, launch, band)


def mint_openbao_token(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.MintOpenBaoTokenRequest,
    ctx: RequestContext | None,
) -> controller_pb2.Controller.MintOpenBaoTokenResponse:
    """Mint a fresh 5-minute OpenBao workload-identity JWT for the calling task's job."""
    del request, ctx
    identity = require_identity()
    job_id = require_active_task_attempt(dependencies.db, identity)
    if (
        dependencies.auth.jwt_manager is None
        or not dependencies.auth.openbao_api_addr
        or not dependencies.auth.cluster_name
    ):
        raise ConnectError(
            Code.FAILED_PRECONDITION,
            "OpenBao task secrets are not configured on this controller",
        )

    with dependencies.db.read_snapshot() as snapshot:
        job = reads.get_job_detail(snapshot, job_id)
    if job is None:
        raise ConnectError(Code.NOT_FOUND, f"Job {job_id} not found")
    if job.state in TERMINAL_JOB_STATES:
        raise ConnectError(
            Code.FAILED_PRECONDITION,
            f"Cannot mint OpenBao token for terminal job {job_id} (state={job_pb2.JobState.Name(job.state)})",
        )
    env = (
        proto_from_json(job.environment_json, job_pb2.EnvironmentConfig)
        if job.environment_json
        else job_pb2.EnvironmentConfig()
    )
    secret_refs = list(env.secret_refs)
    if not secret_refs:
        raise ConnectError(Code.FAILED_PRECONDITION, f"Job {job_id} has no OpenBao secret_refs")
    if not task_isolation(job.container_profile, job.egress_policy).supports_openbao_secrets:
        raise ConnectError(
            Code.FAILED_PRECONDITION,
            f"Job {job_id} isolation policy does not permit OpenBao secret fetching",
        )

    submitting_user = str(job.submitting_user or "")
    groups = _validate_secret_ref_access(dependencies, secret_refs, submitting_user)
    openbao_jwt = dependencies.auth.jwt_manager.create_openbao_task_token(
        submitting_user,
        job_id,
        secret_groups=groups,
    )
    return controller_pb2.Controller.MintOpenBaoTokenResponse(
        openbao_jwt=openbao_jwt,
        openbao_addr=dependencies.auth.openbao_api_addr,
        auth_path=iris_jwt_auth_path(dependencies.auth.cluster_name),
        secret_refs=secret_refs,
    )


def get_job_status(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.GetJobStatusRequest,
    ctx: RequestContext,
) -> controller_pb2.Controller.GetJobStatusResponse:
    """Return job status and aggregate task counts."""
    del ctx
    with dependencies.db.read_snapshot() as q:
        job = reads.get_job_detail(q, JobName.from_wire(request.job_id))
        if not job:
            raise ConnectError(Code.NOT_FOUND, f"Job {request.job_id} not found")
        # Aggregate task counts via a single GROUP BY query; failure/preemption
        # totals come from the attempt-derived cache.
        summaries = reads.task_summaries_for_jobs(
            q, {job.job_id}, attempt_counts=q.caches[AttemptCountsProjection].get_jobs(q, [job.job_id])
        )
        has_children = bool(reads.parent_ids_with_children(q, [job.job_id]))
        # A federated job's subtree lives on the peer; load the handle to surface
        # its handoff posture in the pending reason.
        handle = reads.federated_handle(q, job.job_id) if is_federated(job.cluster) else None
    summary = summaries.get(job.job_id)
    handoff_state = handle.handoff_state if handle else None
    proto_job_status = _job_to_proto(
        dependencies,
        job,
        summary,
        _get_autoscaler_pending_hints(dependencies) if _job_awaits_placement(job, summary) else {},
        has_children=has_children,
        parent_job_id=job.parent_job_id.to_wire() if job.parent_job_id else "",
        resources=resource_spec_from_job_row(job),
        handoff_state=handoff_state,
    )

    # Status describes the job's shape; the workdir file bytes are payload no
    # client of this RPC reads, so they stay out of the response.
    reconstructed_request = reconstruct_launch_job_request(job, workdir_files={})
    return controller_pb2.Controller.GetJobStatusResponse(
        job=proto_job_status,
        request=redact_request_env_vars(reconstructed_request),
    )


def get_job_state(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.GetJobStateRequest,
    ctx: RequestContext,
) -> controller_pb2.Controller.GetJobStateResponse:
    """Lightweight batch job state query.

    Returns only the state enum for each requested job, avoiding the cost
    of loading tasks, attempts, and worker addresses.
    """
    del ctx
    wire_ids = list(request.job_ids)
    if not wire_ids:
        return controller_pb2.Controller.GetJobStateResponse()

    with dependencies.db.read_snapshot() as tx:
        rows = tx.execute(
            select(jobs_table.c.job_id, jobs_table.c.state).where(
                jobs_table.c.job_id.in_(bindparam("job_ids", expanding=True))
            ),
            {"job_ids": wire_ids},
        ).all()

    states = {row.job_id.to_wire(): int(row.state) for row in rows}
    return controller_pb2.Controller.GetJobStateResponse(states=states)


def terminate_job(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.TerminateJobRequest,
    ctx: RequestContext,
) -> job_pb2.Empty:
    """Cancel a job tree or route cancellation to its execution peer."""
    del ctx
    job_id = JobName.from_wire(request.job_id)
    with dependencies.db.read_snapshot() as snapshot:
        state = reads.get_job_state(snapshot, job_id)
    if state is None:
        raise ConnectError(Code.NOT_FOUND, f"Job {request.job_id} not found")

    # Owner, admin, or the peer that federated this job here (a routed cancel).
    _authorize_job_actor(dependencies, job_id)

    # A federated handle owns no local tasks — its subtree lives on the peer.
    # Route a versioned, idempotent cancel there; the next sync mirrors the
    # peer's terminal state (and eventually its tombstone) back.
    with dependencies.db.read_snapshot() as snap:
        has_federated_handle = reads.federated_handle(snap, job_id) is not None
    if has_federated_handle:
        dependencies.runtime.federation.cancel_federated(job_id)
        return job_pb2.Empty()

    with dependencies.db.transaction() as cur:
        ops.job.cancel(
            cur,
            job_id=job_id,
            reason="Terminated by user",
        )
        # Re-report the job's state to its requester (a no-op unless this
        # root was received via handoff). A routed cancel of an already-
        # terminal job changes nothing, and this re-report is what converges
        # the parent's stale mirror and stops its cancel re-drive.
        writes.record_federation_change(cur, job_id)
    # The next polling tick reconciles each affected worker; the
    # cancellation appears in the desired-set diff so the worker stops
    # the attempt within one tick rather than waiting on the next backoff.
    dependencies.runtime.wake()
    return job_pb2.Empty()


def complete_job(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.CompleteJobRequest,
    _ctx: RequestContext | None,
) -> job_pb2.Empty:
    """Complete a running job successfully and stop its unfinished tasks."""
    job_id = JobName.from_wire(request.job_id)
    with dependencies.db.read_snapshot() as snapshot:
        state = reads.get_job_state(snapshot, job_id)
    if state is None:
        raise ConnectError(Code.NOT_FOUND, f"Job {request.job_id} not found")

    _authorize_job_actor(dependencies, job_id)

    with dependencies.db.read_snapshot() as snap:
        if reads.federated_handle(snap, job_id) is not None:
            raise ConnectError(
                Code.FAILED_PRECONDITION,
                "A federated job must be completed on the cluster running its tasks",
            )

    with dependencies.db.transaction() as cur:
        ops.job.complete(cur, job_id=job_id)
    dependencies.runtime.wake()
    return job_pb2.Empty()


def _job_awaits_placement(job: JobStatusRow, summary: TaskJobSummary | None) -> bool:
    return job.state == job_pb2.JOB_STATE_PENDING or (
        job.state == job_pb2.JOB_STATE_RUNNING
        and summary is not None
        and summary.task_state_counts.get(job_pb2.TASK_STATE_PENDING, 0) > 0
    )


def _job_to_proto(
    dependencies: JobDependencies,
    job: JobStatusRow,
    task_summary: TaskJobSummary | None,
    autoscaler_pending_hints: dict[str, PendingHint],
    *,
    has_children: bool = False,
    handoff_state: int | None = None,
    parent_job_id: str = "",
    resources: job_pb2.ResourceSpecProto | None = None,
) -> job_pb2.JobStatus:
    """Convert a job row and its task summary into a JobStatus proto."""
    current_peer_status = peer_status(job.cluster, handoff_state, task_summary is not None)
    pending_reason = job.error or ""
    if job.state == job_pb2.JOB_STATE_PENDING and is_federated(job.cluster):
        pending_reason = _federated_pending_reason(
            job.cluster, handoff_state, current_peer_status, dependencies.runtime.federation.peer_reachable(job.cluster)
        )
    elif _job_awaits_placement(job, task_summary):
        sched_reason = dependencies.runtime.get_job_scheduling_diagnostics(job.job_id.to_wire())
        pending_reason = sched_reason or ("Pending scheduler feedback" if job.state == job_pb2.JOB_STATE_PENDING else "")
        hint = autoscaler_pending_hints.get(job.job_id.to_wire())
        if hint is not None:
            scaling_prefix = "(scaling up) " if hint.is_scaling_up else ""
            autoscaler_reason = f"Autoscaler: {scaling_prefix}{hint.message}"
            if pending_reason:
                pending_reason = f"Scheduler: {pending_reason}\n\n{autoscaler_reason}"
            else:
                pending_reason = autoscaler_reason

    proto_job = job_pb2.JobStatus(
        job_id=job.job_id.to_wire(),
        state=job.state,
        error=job.error or "",
        exit_code=job.exit_code or 0,
        name=job.name,
        pending_reason=pending_reason,
        has_children=has_children,
        parent_job_id=parent_job_id,
        backend_id=job.backend_id or "",
        cluster=job.cluster,
        peer_status=current_peer_status,
    )
    if resources is not None:
        proto_job.resources.CopyFrom(resources)
    apply_job_status_counts(
        proto_job,
        task_summary,
        job.job_id,
        pre_sync_task_count=job.num_tasks if is_federated(job.cluster) else 0,
    )
    if job.started_at_ms:
        proto_job.started_at.CopyFrom(timestamp_to_proto(job.started_at_ms))
    if job.finished_at_ms:
        proto_job.finished_at.CopyFrom(timestamp_to_proto(job.finished_at_ms))
    if job.submitted_at_ms:
        proto_job.submitted_at.CopyFrom(timestamp_to_proto(job.submitted_at_ms))
    return proto_job


def _jobs_to_protos(
    dependencies: JobDependencies,
    jobs: Sequence[JobStatusRow],
    task_summaries: dict[JobName, TaskJobSummary],
    autoscaler_pending_hints: dict[str, PendingHint],
    has_children: set[JobName] | None = None,
    handoff_states: dict[JobName, int] | None = None,
) -> list[job_pb2.JobStatus]:
    child_parent_ids = has_children or set()
    handoffs = handoff_states or {}
    return [
        _job_to_proto(
            dependencies,
            j,
            task_summaries.get(j.job_id),
            autoscaler_pending_hints,
            has_children=j.job_id in child_parent_ids,
            handoff_state=handoffs.get(j.job_id),
        )
        for j in jobs
    ]


def list_jobs(
    dependencies: JobDependencies,
    request: controller_pb2.Controller.ListJobsRequest,
    ctx: RequestContext,
) -> controller_pb2.Controller.ListJobsResponse:
    """Return jobs matching the requested scope, filters, and page."""
    del ctx
    query = _query_from_list_jobs_request(request)

    state_ids = _resolve_state_filter(query.state_filter)
    if state_ids is None:
        return controller_pb2.Controller.ListJobsResponse(jobs=[], total_count=0, has_more=False)

    with dependencies.db.read_snapshot() as q:
        page, total_count = _query_jobs(q, query, state_ids)
        page_ids = [j.job_id for j in page]
        summaries = (
            reads.task_summaries_for_jobs(
                q, set(page_ids), attempt_counts=q.caches[AttemptCountsProjection].get_jobs(q, page_ids)
            )
            if page_ids
            else {}
        )
        children = reads.parent_ids_with_children(q, page_ids) if page_ids else set()
        # Batch-load the SENT handoff state for the federated jobs on this page
        # so each JobStatus carries its handoff posture without a per-job read.
        federated_ids = [j.job_id for j in page if is_federated(j.cluster)]
        handoffs = reads.handoff_states(q, federated_ids)

    has_pending = any(_job_awaits_placement(j, summaries.get(j.job_id)) for j in page)
    autoscaler_pending_hints = _get_autoscaler_pending_hints(dependencies) if has_pending else {}
    all_jobs = _jobs_to_protos(
        dependencies, page, summaries, autoscaler_pending_hints, has_children=children, handoff_states=handoffs
    )
    limit = query.limit
    offset = query.offset
    has_more = limit > 0 and offset + limit < total_count
    return controller_pb2.Controller.ListJobsResponse(
        jobs=all_jobs,
        total_count=total_count,
        has_more=has_more,
    )
