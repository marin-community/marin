# Reconcile RPC: worker control plane

The Reconcile RPC is the sole controller-to-worker channel for task lifecycle.
One unary call per worker per tick carries the controller's **complete desired
attempt set** for that worker; the response carries the **complete observed
set** plus a `WorkerHealth` block. There is no separate start/stop/poll wire
and no worker-initiated push channel for state changes: reconcile is the only
path.

## Wire

Proto: [`lib/iris/src/iris/rpc/worker.proto`](../src/iris/rpc/worker.proto)
defines `ReconcileRequest` (`worker_id`, repeated `DesiredAttempt`) and
`ReconcileResponse` (`worker_id`, repeated `AttemptObservation`,
`WorkerHealth`). The service method is `WorkerService.Reconcile`.

`DesiredAttempt.intent` is a `oneof { AttemptSpec run; StopReason stop }`
keyed by a 16-hex-char `attempt_uid`. `AttemptSpec.request` is populated only
on the dispatch tick for an `ASSIGNED` attempt; subsequent ticks omit it and
the worker pulls from its local cache (see
[`reconcile/worker.py`](../src/iris/cluster/controller/reconcile/worker.py),
`build_reconcile_plans`). `AttemptObservation` echoes the same `attempt_uid`, so
routing is purely UID-based — there is no (task_id, attempt_id) fallback.

## Control flow

```mermaid
sequenceDiagram
    participant Loop as Controller loop
    participant DB as Controller DB
    participant Pure as reconcile/worker.py<br/>build_reconcile_plans()
    participant Prov as RpcTaskBackend<br/>reconcile()
    participant W as Worker
    participant Apply as Controller reconcile operation
    participant State as ReconcileState

    Loop->>DB: read workers + desired attempts + templates
    Loop->>Pure: ReconcileInputs (rows + job_specs)
    Pure-->>Loop: list[WorkerReconcilePlan]
    Loop->>Prov: WorkerFleetReconcileRequest<br/>(plan + address targets)
    Prov->>W: Reconcile(ReconcileRequest)
    W-->>Prov: ReconcileResponse(observed, health)
    Prov-->>Loop: ReconcileObservation<br/>(exact task updates + health events)
    Loop->>Apply: apply_observation()
    Apply->>DB: fresh transition snapshot
    Apply->>State: exact task updates
    State-->>Apply: transition effects
    opt Non-empty effects
        Apply->>DB: write transaction
        opt Sequence advanced
            Apply->>DB: reload state inside the write transaction
            Apply->>State: project observations again
        end
        Apply->>DB: commit reconcile effects
    end
    Apply->>Apply: fold transport + build health events
    Loop->>Prov: remove_capacity(reaped workers)
```

## Pure compute vs. transport

The controller loads worker rows and run templates, then `plans_from_snapshot`
([`backend.py`](../src/iris/cluster/controller/backend.py)) calls
`build_reconcile_plans(inputs)`
([`reconcile/worker.py`](../src/iris/cluster/controller/reconcile/worker.py))
to produce one `WorkerReconcilePlan` per worker (the
`ReconcileRequest` proto is built once inside the plan). The controller pairs
each plan with its worker address and passes the complete target list through
`RpcTaskBackend.reconcile`
([`backends/rpc/backend.py`](../src/iris/cluster/backends/rpc/backend.py))
which fans them out concurrently, capped by `self.parallelism`. The backend
translates worker-protocol responses into the same `TaskUpdate` records returned
by a direct provider and returns `ReconcileObservation`. The controller [applies task and health observations](../src/iris/cluster/controller/ops/reconcile.py)
against a snapshot taken after that I/O, so steady ticks take no write lock. If
effects are non-empty and another commit advanced the database sequence before
the write transaction starts, it repeats the projection inside the write
transaction. It then folds transport health events and accepted build failures
through one `WorkerHealthTracker.apply` call.

## Worker side

`WorkerLifecycle.handle_reconcile`
([`worker.py`](../src/iris/cluster/worker/worker.py)) processes each
`DesiredAttempt` (run or stop intent), kills any local attempt not in the
desired set ("zombie"), synthesizes `TASK_STATE_MISSING` observations for run
intents that resolved to nothing locally, and attaches a fresh `WorkerHealth`.
The RPC entry point is `WorkerService.reconcile`
([`service.py`](../src/iris/cluster/worker/service.py)).

The observation set is bounded: the worker emits an `AttemptObservation` only
for attempts the controller asked about (`DesiredAttempt` resolves to a local
attempt) or for zombies it is killing this tick (so the controller can confirm
the implicit kill). Terminal local history outside the desired set is
suppressed — otherwise a worker could emit hundreds of stale terminal
observations per tick, each driving a DB write. The controller mirrors this
in `filter_observations_to_plan`
([`reconcile/worker.py`](../src/iris/cluster/controller/reconcile/worker.py)):
observations whose attempt is not in the per-worker `WorkerReconcilePlan` are
dropped (DEBUG-logged) before any work is done.
