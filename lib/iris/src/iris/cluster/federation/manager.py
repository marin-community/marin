# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The federation manager: peer registry, handoff, delta-sync, and cancel.

The controller composes one manager. It owns the peer registry, the submit-time
:class:`~iris.cluster.federation.router.PeerRouter`, and one capability-heartbeat
and sync loop per peer. Each sync pass delivers pending handoffs and cancels,
then mirrors the peer's jobs into the local projection. Handoffs to one peer run
with bounded concurrency. A slow peer delays only that peer's loops.
Every durable mutation goes through an injected
:class:`~iris.cluster.federation.store.FederationStore`, so the manager stays a
self-contained module.

With no peers configured it is inert: no loops start and every view is
empty, so a single-cluster deployment is unchanged. A ``store`` is required only
to hand a job off or run the sync loop; the observability slice (heartbeat,
``ListPeers``) works without one.
"""

import logging
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum
from typing import TypeVar

from connectrpc.code import Code
from connectrpc.errors import ConnectError
from rigging import telemetry
from rigging.timing import Duration, Timestamp

from iris.cluster.bundle import BundleStore
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY
from iris.cluster.federation.availability import (
    AVAILABILITY_METRIC_VERSION,
    BackendAvailability,
    PeerAvailability,
    Promotion,
    QueuedCandidate,
    ReservationLedger,
    assign_queued,
)
from iris.cluster.federation.peer import FederationPeer
from iris.cluster.federation.router import PeerRouter, RoutingRequest, SubmitPlan
from iris.cluster.federation.store import (
    BudgetExchange,
    CancelTarget,
    FederationStore,
    HandoffSpec,
    StorageCredentialsExchange,
)
from iris.cluster.types import JobName
from iris.managed_thread import ManagedThread, ThreadContainer
from iris.rpc import controller_pb2
from iris.rpc.proto_display import PRIORITY_BAND_VALUES

logger = logging.getLogger(__name__)

# Return type of a proxied on-demand RPC (a unary controller response).
_T = TypeVar("_T")

DEFAULT_HEARTBEAT_INTERVAL = Duration.from_seconds(30)
DEFAULT_SYNC_INTERVAL = Duration.from_seconds(3)
# Safety cap on federation queue promotions per peer per control tick, on top of
# the reservation ledger. Consume up to a peer's advertised free capacity per
# heartbeat, but never promote more than this many jobs to one peer in a single
# tick, so a burst can't over-commit a peer against one stale observation.
DEFAULT_MAX_HANDOFFS_PER_CYCLE = 8
_JOIN_TIMEOUT = Duration.from_seconds(5.0)

_PEER_RPC_ERRORS = (ConnectError, ConnectionError, OSError)

# A peer's verdict on the handoff itself, which it will repeat on every retry: the job
# id already exists there (ALREADY_EXISTS), its allowlist refuses the submitter
# (PERMISSION_DENIED), or the request is malformed (INVALID_ARGUMENT). Transport and
# auth failures are excluded — a federation bearer is minted per request, so
# UNAUTHENTICATED is a key/clock/rollout transient that a later attempt can clear.
_TERMINAL_HANDOFF_CODES = frozenset({Code.ALREADY_EXISTS, Code.PERMISSION_DENIED, Code.INVALID_ARGUMENT})


class _Delivery(StrEnum):
    """What a sync pass delivers to a peer; the value tags its failure metric."""

    HANDOFF = "handoff"
    CANCEL = "cancel"


class _PeerLoop(StrEnum):
    """The per-peer background loops; the value tags their failure metric."""

    HEARTBEAT = "heartbeat"
    SYNC = "sync"


# Failures the background loops log and retry rather than raise. A rising count for one
# peer means its handoffs or sync are failing on every pass.
_LOOP_STEP_FAILURES = telemetry.counter("iris_federation_loop_step_failures", unit="{failure}")
_DELIVERY_FAILURES = telemetry.counter("iris_federation_delivery_failures", unit="{failure}")


def _backend_availability(peer_id: str, backend: controller_pb2.Controller.BackendSummary) -> BackendAvailability:
    """Project one heartbeat backend into the assignment pass's view of it.

    A backend supplies a usable capacity metric only when it set the availability
    wrapper at a version this parent knows how to read; anything newer is dropped to
    shape-only matching rather than acted on with the wrong semantics. Capacity held
    at a band this parent does not know, such as a band added in a newer peer, is
    dropped too: the parent cannot rank that band, so it does not count that
    capacity as reclaimable.
    """
    understood = backend.HasField("availability") and backend.availability.version <= AVAILABILITY_METRIC_VERSION
    if backend.HasField("availability") and not understood:
        logger.warning(
            "Peer %s backend %s reports availability metric v%d, newer than v%d: matching it on shape alone",
            peer_id,
            backend.backend_id,
            backend.availability.version,
            AVAILABILITY_METRIC_VERSION,
        )
    unknown_bands = sorted(
        {held.band for held in backend.availability.held_by_band if held.band and held.band not in PRIORITY_BAND_VALUES}
    )
    if understood and unknown_bands:
        logger.warning(
            "Peer %s backend %s reports capacity held at unknown priority bands %s: not counting it as reclaimable",
            peer_id,
            backend.backend_id,
            unknown_bands,
        )
    return BackendAvailability(
        backend_id=backend.backend_id,
        supplies_metric=understood,
        generation=backend.availability.observation_epoch_ms if understood else 0,
        amounts=dict(backend.availability.amounts) if understood else {},
        held_by_band=(
            {
                held.band: dict(held.amounts)
                for held in backend.availability.held_by_band
                if held.band in PRIORITY_BAND_VALUES
            }
            if understood
            else {}
        ),
        advertised_shape={key: list(values.values) for key, values in backend.advertised_attributes.items()},
    )


class FederationManager:
    """Owns the federation peer registry, handoff, delta-sync, and cancel."""

    def __init__(
        self,
        peers: Sequence[FederationPeer],
        *,
        threads: ThreadContainer,
        store: FederationStore | None = None,
        bundles: BundleStore | None = None,
        cluster_id: str = "",
        budgets: BudgetExchange | None = None,
        storage_creds: StorageCredentialsExchange | None = None,
        heartbeat_interval: Duration = DEFAULT_HEARTBEAT_INTERVAL,
        sync_interval: Duration = DEFAULT_SYNC_INTERVAL,
        max_handoffs_per_cycle: int = DEFAULT_MAX_HANDOFFS_PER_CYCLE,
    ):
        self._peers = {peer.peer_id: peer for peer in peers}
        self._threads = threads
        self._store = store
        self._bundles = bundles
        self._cluster_id = cluster_id
        self._budgets = budgets
        self._storage_creds = storage_creds
        self._heartbeat_interval = heartbeat_interval
        self._sync_interval = sync_interval
        self._max_handoffs_per_cycle = max_handoffs_per_cycle
        self._router = PeerRouter(peers)
        # In-memory reservation ledger for the control-tick federation pass: capacity
        # already promoted against each peer backend since its last heartbeat, so
        # successive ticks between heartbeats do not each re-spend the same number.
        self._ledger = ReservationLedger()
        self._heartbeat_threads: dict[str, ManagedThread] = {}
        self._sync_threads: dict[str, ManagedThread] = {}
        # Retryable delivery failures per pending handoff. Each pass tries the least-failed
        # handoffs first, so handoffs that fail every time cannot hold the per-pass slots.
        self._handoff_failures: dict[str, dict[JobName, int]] = {peer_id: {} for peer_id in self._peers}
        self._handoff_failures_lock = threading.Lock()

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        """Start one heartbeat and, when a store is wired, one sync loop per peer.

        A no-op when no peers are configured, so a single-cluster deployment is
        unchanged.
        """
        if not self._peers:
            return
        for peer_id, peer in self._peers.items():
            self._heartbeat_threads[peer_id] = self._threads.spawn(
                self._run_peer_heartbeat_loop,
                name=f"federation-heartbeat-{peer_id}",
                args=(peer,),
            )
        if self._store is not None:
            for peer_id, peer in self._peers.items():
                self._sync_threads[peer_id] = self._threads.spawn(
                    self._run_peer_sync_loop,
                    name=f"federation-sync-{peer_id}",
                    args=(peer,),
                )

    def stop(self) -> None:
        """Stop all loops and release peer connections. Idempotent."""
        threads = [*self._heartbeat_threads.values(), *self._sync_threads.values()]
        for thread in threads:
            thread.stop()
        for thread in threads:
            thread.join(timeout=_JOIN_TIMEOUT)
        self._heartbeat_threads.clear()
        self._sync_threads.clear()
        for peer in self._peers.values():
            peer.close()

    # -- routing / views -----------------------------------------------------

    def classify_submit(self, request: RoutingRequest) -> SubmitPlan:
        """Classify a submission as local, federation-queued, or unschedulable.

        Submit never selects a peer — that is a control-tick decision. See
        :class:`~iris.cluster.federation.router.PeerRouter`.
        """
        return self._router.classify(request)

    def has_peer(self, peer_id: str) -> bool:
        """Whether ``peer_id`` names a configured federation peer."""
        return peer_id in self._peers

    def peer_reachable(self, peer_id: str) -> bool:
        """Whether a configured peer passed its latest heartbeat."""
        peer = self._peers.get(peer_id)
        return peer is not None and peer.heartbeat().reachable

    def peer_controller_address(self, peer_id: str) -> str | None:
        """The configured controller base URL of ``peer_id``, or None when it is not a peer."""
        peer = self._peers.get(peer_id)
        return peer.controller_address if peer is not None else None

    def peer_summaries(self) -> list[controller_pb2.Controller.PeerSummary]:
        """A ``PeerSummary`` for every configured peer, ordered by peer id."""
        return [self._build_summary(peer) for _, peer in sorted(self._peers.items())]

    # -- queue admission (parent side) ---------------------------------------

    def queue_federated(
        self,
        *,
        local_job_id: JobName,
        request: controller_pb2.Controller.LaunchJobRequest,
        pinned_peer_id: str,
        owner_principal: str,
        submitting_user: str,
    ) -> None:
        """Admit a job to the federation queue (``QUEUED_HANDOFF``), choosing no peer.

        In one local transaction the store persists the ``jobs``/``job_config``/
        ``federated_jobs`` handle (no task rows, no cluster) queued on the parent. The
        control tick's federation pass later picks a peer that has room and promotes
        the handle to ``PENDING_HANDOFF``, and the sync loop delivers it. ``pinned_peer_id``
        is "" for an unpinned candidate, or the peer a ``cluster=<peer>`` pin named (the
        tick then only ever assigns it there). An idempotent resubmit is a no-op.

        A peer's own rejection (e.g. its allowlist) is not visible at admission: it
        arrives later as a failed job once the tick promotes the handle and delivery is
        attempted.
        """
        if self._store is None:
            raise RuntimeError("federation queueing requires a store")
        if pinned_peer_id:
            self._require_peer(pinned_peer_id)
        self._store.admit_and_persist_queued(
            HandoffSpec(
                local_job_id=local_job_id,
                peer_id=pinned_peer_id,
                owner_principal=owner_principal,
                submitting_user=submitting_user,
                request=request,
            )
        )

    # -- control-tick federation pass (peer selection) -----------------------

    def peer_availability(self) -> list[PeerAvailability]:
        """Each configured peer's reachability + per-backend advertised availability.

        Read off the latest capability heartbeat. A backend supplies a free-capacity
        metric (``supplies_metric``) when it set the availability wrapper at a version
        this parent understands; a legacy backend that set none, and a backend
        reporting a newer metric version whose meaning is unknown here, are both
        matched on shape alone. ``held_by_band`` is what admitted work holds there, per
        priority band, which the assignment pass reads as capacity a higher-priority
        candidate could reclaim; a band of UNSPECIFIED carries no preemption order and
        is dropped.
        """
        result: list[PeerAvailability] = []
        for peer_id, peer in sorted(self._peers.items()):
            heartbeat = peer.heartbeat()
            backends = [_backend_availability(peer_id, backend) for backend in heartbeat.backends]
            result.append(PeerAvailability(peer_id=peer_id, reachable=heartbeat.reachable, backends=backends))
        return result

    def plan_federation(self, candidates: list[QueuedCandidate]) -> list[Promotion]:
        """Decide which queued candidates to promote to which peer this tick (pure).

        Snapshots peer availability, runs the availability-gated assignment against the
        reservation ledger, and returns the promotions. Does not mutate the ledger — the
        controller applies each promotion as a conditional CAS and calls
        :meth:`confirm_promotions` for the ones that actually committed.
        """
        if not self._peers or not candidates:
            return []
        self._ledger.drop_peers(set(self._peers))
        return assign_queued(
            candidates,
            self.peer_availability(),
            self._ledger,
            max_per_peer_per_cycle=self._max_handoffs_per_cycle,
        )

    def confirm_promotions(self, promotions: list[Promotion]) -> None:
        """Charge the reservation ledger for promotions whose CAS committed this tick."""
        for promotion in promotions:
            self._ledger.commit(promotion)

    # -- cancel (parent side) ------------------------------------------------

    def cancel_federated(self, local_job_id: JobName) -> None:
        """Route a versioned cancel for a federated job to its peer.

        Bumps ``cancel_intent_version`` (so a cancelled pending handoff is never
        delivered and a retried cancel is a no-op) and routes the idempotent
        ``TerminateJob(local_job_id)`` (the peer runs the same id). A transient
        failure is not fatal — the sync loop re-drives the cancel until the peer acks
        or observes the job terminal/pruned.
        """
        if self._store is None:
            raise RuntimeError("federation cancel requires a store")
        target = self._store.bump_cancel_intent(local_job_id)
        if target is not None:
            self._deliver_cancel(target)

    def _deliver_cancel(self, target: CancelTarget) -> None:
        """Route one ``TerminateJob`` to the peer.

        A peer ``NOT_FOUND`` means the job is already gone (terminal-and-pruned),
        which satisfies the cancel — terminalize the local mirror so the re-drive
        stops. Any other RPC error is left for the next sync pass to retry.
        """
        assert self._store is not None
        peer = self._peers.get(target.peer_id)
        if peer is None:
            logger.warning(
                "Cannot cancel federated job %s: peer %s is not configured", target.local_job_id, target.peer_id
            )
            return
        try:
            peer.terminate_job(target.local_job_id)
        except ConnectError as exc:
            if exc.code == Code.NOT_FOUND:
                self._store.mark_cancel_satisfied(target.local_job_id, now_ms=Timestamp.now().epoch_ms())
                return
            logger.warning(
                "Routed cancel of %s to peer %s failed (will retry): %s",
                target.local_job_id,
                target.peer_id,
                exc,
            )
        except Exception as exc:
            # Like a handoff: keep it pending and let the rest of the pass, including the
            # peer's status sync, run.
            logger.warning(
                "Routed cancel of %s to peer %s failed (will retry): %r",
                target.local_job_id,
                target.peer_id,
                exc,
            )
            _DELIVERY_FAILURES.add(
                attributes={"delivery": _Delivery.CANCEL, "peer": target.peer_id, "error_type": type(exc).__name__}
            )

    # -- on-demand proxy (parent side) ---------------------------------------

    def proxy_to_peer(self, peer_id: str, call: Callable[[FederationPeer], _T]) -> _T:
        """Forward an on-demand RPC for a federated task to its owning peer controller.

        Job ids are cluster-invariant, so a task's request names the same task on the
        peer; ``call`` invokes the matching typed method on the peer connection (e.g.
        ``lambda peer: peer.profile_task(request)``). The peer is authoritative — its
        answer, including a ``NOT_FOUND`` for a task it has since moved or finished,
        propagates back verbatim.
        """
        return call(self._require_peer(peer_id))

    # -- background loops ----------------------------------------------------

    def _require_peer(self, peer_id: str) -> FederationPeer:
        """The configured peer named ``peer_id``, or raise if it is unknown."""
        peer = self._peers.get(peer_id)
        if peer is None:
            raise ValueError(f"unknown federation peer {peer_id!r}")
        return peer

    def _run_loop(
        self, stop_event: threading.Event, step: Callable[[], None], interval: float, *, loop: _PeerLoop, peer_id: str
    ) -> None:
        """Run ``step`` every ``interval`` seconds until ``stop_event`` is set."""
        while not stop_event.is_set():
            try:
                step()
            except Exception as exc:
                # A loop that exits is never restarted: its peer's handoffs or heartbeats
                # would silently stop for the life of the process. Log and retry instead.
                logger.exception("Federation %s loop for peer %s failed; retrying in %.0fs", loop, peer_id, interval)
                _LOOP_STEP_FAILURES.add(attributes={"loop": loop, "peer": peer_id, "error_type": type(exc).__name__})
            stop_event.wait(timeout=interval)

    def _run_peer_heartbeat_loop(self, stop_event: threading.Event, peer: FederationPeer) -> None:
        self._run_loop(
            stop_event, peer.probe, self._heartbeat_interval.to_seconds(), loop=_PeerLoop.HEARTBEAT, peer_id=peer.peer_id
        )

    def _run_peer_sync_loop(self, stop_event: threading.Event, peer: FederationPeer) -> None:
        self._run_loop(
            stop_event,
            lambda: self._sync_peer_once(peer),
            self._sync_interval.to_seconds(),
            loop=_PeerLoop.SYNC,
            peer_id=peer.peer_id,
        )

    def sync_once(self) -> None:
        """Deliver pending work and mirror one status batch from each peer."""
        if self._store is None or not self._peers:
            return
        with ThreadPoolExecutor(max_workers=len(self._peers), thread_name_prefix="federation-once") as executor:
            futures = [executor.submit(self._sync_peer_once, peer) for peer in self._peers.values()]
            for future in futures:
                future.result()

    def _sync_peer_once(self, peer: FederationPeer) -> None:
        assert self._store is not None
        pending = [spec for spec in self._store.pending_handoffs() if spec.peer_id == peer.peer_id]
        with self._handoff_failures_lock:
            pending_ids = {spec.local_job_id for spec in pending}
            failures = {job_id: n for job_id, n in self._handoff_failures[peer.peer_id].items() if job_id in pending_ids}
            self._handoff_failures[peer.peer_id] = failures
        # sorted is stable: equal failure counts keep the store's order.
        pending.sort(key=lambda spec: failures.get(spec.local_job_id, 0))
        handoffs = pending[: self._max_handoffs_per_cycle]
        if handoffs:
            with ThreadPoolExecutor(
                max_workers=len(handoffs),
                thread_name_prefix=f"federation-handoff-{peer.peer_id}",
            ) as executor:
                futures = [executor.submit(self._deliver_handoff, spec) for spec in handoffs]
                for future in futures:
                    future.result()
        for target in self._store.pending_cancels():
            if target.peer_id == peer.peer_id:
                self._deliver_cancel(target)
        self._sync_peer(peer)

    def _redrive_pending_handoffs(self) -> None:
        """Re-deliver every handle still awaiting its peer (boot recovery + retry)."""
        assert self._store is not None
        for spec in self._store.pending_handoffs():
            self._deliver_handoff(spec)

    def _deliver_handoff(self, spec: HandoffSpec) -> None:
        """Deliver one handle to its peer, terminalizing a rejection the peer will repeat.

        A rejection marks the handle ``HANDOFF_REJECTED`` so the re-drive stops; the
        user learns the peer's verdict from the failed job. Retryable RPC failures
        leave the handle pending for the next sync pass.
        """
        assert self._store is not None
        peer = self._peers.get(spec.peer_id)
        if peer is None:
            logger.warning("Cannot hand off %s: peer %s is not configured", spec.local_job_id, spec.peer_id)
            return
        try:
            handoff = self._build_handoff_request(spec)
            peer.launch_job(handoff)
        except ConnectError as exc:
            # The peer answers a rejected handoff the same way every time — a name
            # collision there, a submitter its allowlist refuses, a malformed request.
            # Terminalize the handle so the re-drive stops rather than re-delivering
            # forever. Everything else (unreachable, unauthenticated, timed out) can
            # succeed on a later attempt and stays pending.
            if exc.code not in _TERMINAL_HANDOFF_CODES:
                self._record_handoff_failure(spec, exc)
                return
            self._store.mark_handoff_rejected(
                spec.local_job_id,
                reason=f"Peer {spec.peer_id} rejected the handoff: {exc.message}",
            )
            return
        except Exception as exc:
            # Anything else, e.g. a blob this cluster's bundle store could not read back,
            # may succeed on a later attempt. Keep it pending and deliver the rest of the
            # batch rather than failing the whole sync pass.
            self._record_handoff_failure(spec, exc)
            return
        self._store.mark_handed_off(spec.local_job_id)

    def _record_handoff_failure(self, spec: HandoffSpec, exc: Exception) -> None:
        """Log, count, and deprioritize one retryable handoff failure."""
        logger.warning("Handoff of %s to peer %s failed (will retry): %r", spec.local_job_id, spec.peer_id, exc)
        _DELIVERY_FAILURES.add(
            attributes={"delivery": _Delivery.HANDOFF, "peer": spec.peer_id, "error_type": type(exc).__name__}
        )
        with self._handoff_failures_lock:
            failures = self._handoff_failures[spec.peer_id]
            failures[spec.local_job_id] = failures.get(spec.local_job_id, 0) + 1

    def _sync_peer(self, peer: FederationPeer) -> None:
        assert self._store is not None
        cursor = self._store.read_cursor(peer.peer_id)
        request = controller_pb2.Controller.FederationSyncRequest(requester_id=self._cluster_id, cursor=cursor)
        if self._budgets is not None:
            policy = self._budgets.budget_policy(peer.peer_id)
            if policy is not None:
                request.budget_policy.CopyFrom(policy)
        if self._storage_creds is not None:
            active_jobs = self._store.active_storage_credential_jobs(peer.peer_id)
            creds_bundle = self._storage_creds.federation_bundle_for_jobs(active_jobs)
            if creds_bundle is not None:
                request.storage_credentials.CopyFrom(creds_bundle)
        try:
            response = peer.federation_sync(request)
        except _PEER_RPC_ERRORS as exc:
            logger.warning("Federation sync with peer %s failed: %s", peer.peer_id, exc)
            return
        if self._budgets is not None and response.HasField("budget_usage"):
            self._budgets.record_usage(peer.peer_id, response.budget_usage)
        self._store.apply_sync_batch(
            peer.peer_id,
            list(response.deltas),
            next_cursor=response.next_cursor,
            cursor_stale=response.cursor_stale,
            endpoints=list(response.endpoints),
        )
        peer.record_sync()

    # -- helpers -------------------------------------------------------------

    def _build_handoff_request(self, spec: HandoffSpec) -> controller_pb2.Controller.LaunchJobRequest:
        """The request delivered to the peer: the same cluster-invariant job name,
        federation attribution, and the cluster directive stripped."""
        handoff = controller_pb2.Controller.LaunchJobRequest()
        handoff.CopyFrom(spec.request)
        handoff.name = spec.local_job_id.to_wire()
        kept = [c for c in spec.request.constraints if c.key != CLUSTER_CONSTRAINT_KEY]
        del handoff.constraints[:]
        handoff.constraints.extend(kept)
        handoff.federation.CopyFrom(
            controller_pb2.Controller.FederationHandoff(
                requester_id=self._cluster_id,
                owner_principal=spec.owner_principal,
                submitting_user=spec.submitting_user,
                handoff_nonce=spec.handoff_nonce,
            )
        )
        self._inline_blobs(handoff)
        if self._storage_creds is not None:
            self._storage_creds.prepare_handoff_request(
                handoff,
                root_job_id=spec.local_job_id.root_job.to_wire(),
                user_id=spec.submitting_user or spec.owner_principal,
            )
        return handoff

    def _inline_blobs(self, handoff: controller_pb2.Controller.LaunchJobRequest) -> None:
        """Carry the bytes behind every content id, which only this cluster can resolve.

        ``launch_job`` replaces the submitted workspace bundle and any large workdir
        file with a content id in this cluster's bundle store, and a task fetches its
        bundle from the controller that runs it. A peer reads its own store, so the
        handoff carries the bytes; the peer re-externalizes them under the same
        content ids on the way in.
        """
        refs = dict(handoff.entrypoint.workdir_file_refs)
        if not handoff.bundle_id and not refs:
            return
        assert self._bundles is not None, "federating a job that references blobs needs a bundle store"
        if handoff.bundle_id:
            handoff.bundle_blob = self._bundles.get(handoff.bundle_id)
            handoff.ClearField("bundle_id")
        for name, blob_id in refs.items():
            handoff.entrypoint.workdir_files[name] = self._bundles.get(blob_id)
        handoff.entrypoint.ClearField("workdir_file_refs")

    def _build_summary(self, peer: FederationPeer) -> controller_pb2.Controller.PeerSummary:
        heartbeat = peer.heartbeat()
        active = self._store.active_federated_job_count(peer.peer_id) if self._store is not None else 0
        backends: Sequence[controller_pb2.Controller.BackendSummary] = heartbeat.backends
        if not heartbeat.reachable:
            # Preserve last-known shapes without publishing stale free capacity.
            stale_backends = []
            for backend in heartbeat.backends:
                stale_backend = controller_pb2.Controller.BackendSummary()
                stale_backend.CopyFrom(backend)
                stale_backend.ClearField("availability")
                stale_backends.append(stale_backend)
            backends = stale_backends
        return controller_pb2.Controller.PeerSummary(
            peer_id=peer.peer_id,
            controller_address=peer.controller_address,
            reachable=heartbeat.reachable,
            last_contact_ms=heartbeat.last_contact_ms,
            last_sync_ms=peer.last_sync_ms(),
            active_federated_jobs=active,
            backends=backends,
        )
