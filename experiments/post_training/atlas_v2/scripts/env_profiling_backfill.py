# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""In-region sizing audit and environment-profiling backfill for Atlas sources.

``audit`` reads a bounded sample of each source's committed task rows and reports which
sources are sandbox-backed but not fully sized. ``profile`` runs the Stage 3 profiling
substage over such a source's own control submissions and reports the sizes it selects,
pacing sandbox concurrency by the Daytona account's measured headroom.

Both modes run inside an in-region Iris job: they read the task artifacts from object
storage and never write a stage receipt, so an Available source keeps the tasks and
receipts it already serves.
"""

import argparse
import asyncio
import hashlib
import json
import os
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import get_secret
from shellbox.machine import NetworkPolicy
from taskcompendium.models import grades_with_judge

from experiments.post_training.atlas_v2.models import TaskSpec, slug
from experiments.post_training.atlas_v2.stages.env_profiling import (
    DEFAULT_PROFILE_SAMPLE_SIZE,
    ControlsSandboxProbe,
    ProbeOutcome,
    ProbeRequest,
    SandboxRole,
    embedded_taskcompendium_spec,
    profile_source_environments,
    sandbox_environment,
    sandbox_snapshot_names,
    sizing_gaps,
    stamp_sandbox_sizing,
)

MANIFEST_ENV = "ATLAS_SIZING_MANIFEST_JSON"
"""Lane plumbing: the source manifest as one JSON payload, for a job with no artifact to read."""
AUDIT_ROWS = 16
"""Rows read per source for the audit: enough to see a sandbox role without reading a whole artifact."""
PROFILE_SCAN_ROWS = 200
"""Rows read per source for the profile sample; warm-up rows bias no control trial."""
MAX_SAMPLED_COLUMN_BYTES = 2 * 1024 * 1024 * 1024
"""Refuse a row group whose sampled columns are larger than this: reading it would exhaust the worker."""
DAYTONA_ACCOUNT = "data"
"""The Daytona account Atlas ingests against."""
PER_SANDBOX = (4, 8, 10)
"""One sandbox's declared vCPU, GiB memory and GiB disk, for the headroom estimate."""
JUDGE_BASE_URL = os.environ.get("ATLAS_JUDGE_BASE_URL", "https://api.together.xyz/v1")
"""The pinned judge relay for judge-graded controls; the model is the campaign's pinned judge."""
JUDGE_MODEL = os.environ.get("ATLAS_JUDGE_MODEL", "zai-org/GLM-5.3-Flash")

SNAPSHOT_QUOTA_GATE = 85
"""Stop creating snapshots at this account total, counting every provider state, not just active ones."""
LANE_SNAPSHOT_CAP = 8
"""The most account snapshots one non-feeder lane may create in a wave, per the DATA account policy."""
PROFILE_BACKENDS = ("local", "daytona")
"""`local` runs the sandboxes on the worker host, so a bulk wave creates no Daytona snapshots at all."""
LOCAL_BACKEND = "local"
QUOTA_READ_ATTEMPTS = 3
QUOTA_RETRY_SECONDS = 20.0


def _manifest(path: str | None) -> list[dict[str, Any]]:
    if path is not None:
        with StoragePath(path).open("rb") as stream:
            return json.loads(stream.read().decode("utf-8"))
    raw = os.environ.get(MANIFEST_ENV)
    if not raw:
        raise SystemExit(f"Pass --manifest-uri or set {MANIFEST_ENV}")
    payload = json.loads(raw)
    return payload["rows"] if isinstance(payload, dict) else payload


class OversizedRowGroupError(Exception):
    """The sampled columns of a row group are too large to read inside one worker."""


def _task_rows(uri: str, *, rows: int, columns: Sequence[str]) -> list[dict[str, Any]]:
    """Read the first ``rows`` task rows of one source's committed artifact."""
    with StoragePath(uri).open("rb") as stream:
        parquet = pq.ParquetFile(stream)
        present = [name for name in columns if name in parquet.schema_arrow.names]
        if parquet.metadata.num_row_groups == 0 or parquet.metadata.num_rows == 0:
            return []
        sampled = set(present)
        row_group = parquet.metadata.row_group(0)
        sampled_bytes = sum(
            row_group.column(index).total_uncompressed_size
            for index in range(row_group.num_columns)
            if row_group.column(index).path_in_schema in sampled
        )
        if sampled_bytes > MAX_SAMPLED_COLUMN_BYTES:
            raise OversizedRowGroupError(f"row group 0 sampled columns are {sampled_bytes} bytes")
        batch = next(parquet.iter_batches(batch_size=rows, columns=present))
        return batch.to_pylist()


def _tasks(uri: str, *, rows: int) -> list[TaskSpec]:
    columns = (
        "task_id",
        "prompt",
        "grader_type",
        "task_json",
        "grader_config_json",
        "reference_solution",
        "dockerfile",
        "declared_startup_timeout",
        "declared_turn_timeout",
        "intended_use",
        "metadata_json",
        "has_golden_control",
    )
    return [TaskSpec.from_row(row) for row in _task_rows(uri, rows=rows, columns=columns)]


def audit_source(item: dict[str, Any]) -> dict[str, Any]:
    """Report one source's machine roles and every size they still lack."""
    source_id = str(item["source_id"])
    try:
        tasks = _tasks(str(item["final_tasks_uri"]), rows=AUDIT_ROWS)
    except OversizedRowGroupError as error:
        return {"source_id": source_id, "status": "oversized_row_group", "error": str(error)}
    except (OSError, ValueError, pa.ArrowInvalid) as error:
        return {"source_id": source_id, "status": "unreadable", "error": f"{type(error).__name__}: {error}"[:300]}

    roles: set[str] = set()
    gaps: dict[str, set[str]] = {}
    for task in tasks:
        for gap in sizing_gaps(task):
            key = gap.role.value if gap.role is not None else "task"
            gaps.setdefault(key, set()).update(gap.missing)
        spec = embedded_taskcompendium_spec(task)
        if spec is not None:
            roles.update(role.value for role in SandboxRole if sandbox_environment(spec, role) is not None)

    if not roles:
        return {"source_id": source_id, "status": "no_sandbox", "rows_sampled": len(tasks)}
    missing_resources = any(fields for role, fields in gaps.items() if role != "task")
    missing_timeouts = bool(gaps.get("task"))
    status = (
        "unsized_both"
        if missing_resources and missing_timeouts
        else "unsized_resources" if missing_resources else "unsized_timeouts" if missing_timeouts else "sized"
    )
    return {
        "source_id": source_id,
        "status": status,
        "rows_sampled": len(tasks),
        "roles": sorted(roles),
        "gaps": {role: sorted(fields) for role, fields in sorted(gaps.items())},
        "final_tasks_uri": item["final_tasks_uri"],
    }


async def _daytona_limits() -> tuple[int, dict[str, Any]]:
    """The account's additional sandbox capacity in region, below its quota reserve."""
    from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection  # noqa: PLC0415
    from shellbox.backends.daytona.usage import SandboxProfile, account_usage, usage_report  # noqa: PLC0415
    from shellbox.backends.daytona.usage_cli import ACCOUNT_LIMITS  # noqa: PLC0415

    account = Account(DAYTONA_ACCOUNT)
    key = get_secret(ACCOUNT_KEY_ENVS[account])
    if not key:
        raise SystemExit(f"Missing {ACCOUNT_KEY_ENVS[account]}; pass the Daytona secret ref")
    connection = DaytonaConnection(api_key=key)
    # The inventory paginates over a live account that other lanes churn, so a repeated sandbox
    # in one reading is a transient race, not a quota verdict.
    for attempt in range(QUOTA_READ_ATTEMPTS):
        try:
            usage = await account_usage(connection, ACCOUNT_LIMITS[account])
        except ValueError as error:
            if attempt == QUOTA_READ_ATTEMPTS - 1:
                return -1, {"error": f"quota read failed: {error}"}
            await asyncio.sleep(QUOTA_RETRY_SECONDS)
            continue
        report = usage_report(usage, SandboxProfile(*PER_SANDBOX))
        region = next(iter(report["regions"].values()))
        return int(region["max_concurrency"]["limit"]), report
    return -1, {"error": "quota read failed"}


def _machines(backend: str = LOCAL_BACKEND) -> Any:
    """A Shellbox context for the requested backend.

    ``local`` boots the sandboxes on the worker host (nested bubblewrap under the userns pod profile),
    so bulk profiling consumes no Daytona snapshot quota at all. ``daytona`` reaches the data account
    and is reserved for images that only Daytona can run.
    """
    from shellbox.backends.local.machine import LocalMachineFactory  # noqa: PLC0415
    from shellbox.backends.shellsim.machine import ShellSimMachineFactory  # noqa: PLC0415
    from shellbox.context import ShellboxContext  # noqa: PLC0415

    if backend == LOCAL_BACKEND:
        return ShellboxContext((ShellSimMachineFactory(), LocalMachineFactory()))
    from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection  # noqa: PLC0415
    from shellbox.backends.daytona.machine import DaytonaMachineFactory  # noqa: PLC0415

    account = Account(DAYTONA_ACCOUNT)
    key = get_secret(ACCOUNT_KEY_ENVS[account])
    if not key:
        raise SystemExit(f"Missing {ACCOUNT_KEY_ENVS[account]}; pass the Daytona secret ref")
    factory = DaytonaMachineFactory(client_factory=DaytonaConnection(api_key=key).client_factory())
    return ShellboxContext((ShellSimMachineFactory(), factory, LocalMachineFactory()))


def _positive_controls(source_id: str, tasks: Sequence[TaskSpec]) -> tuple[Any, str]:
    """The controls a probe runs, and where its positive submission comes from.

    A recipe's own golden control wins; otherwise a task's reference solution answers the same
    way, which is the dataset's own positive. A source with neither is sized negative-only.
    """
    from taskcompendium.pipeline.controls import answer_reply  # noqa: PLC0415
    from taskcompendium.pipeline.models import Controls  # noqa: PLC0415

    controls = _controls(source_id)
    if controls is not None and controls.golden is not None:
        return controls, "recipe_control"
    answers: dict[str, str] = {}
    for task in tasks:
        spec = embedded_taskcompendium_spec(task)
        if spec is None or not task.reference_solution:
            continue
        answers[spec.id] = task.reference_solution

    if not answers:
        return _with_wrong_negative(controls, tasks), "negative_only"

    def golden(task: Any) -> Any:
        answer = answers.get(task.id)
        return None if answer is None else answer_reply(task, answer)

    with_negative = _with_wrong_negative(controls, tasks)
    if with_negative is None:
        return Controls(golden=golden), "reference_solution"
    return replace_controls(with_negative, golden=golden), "reference_solution"


WRONG_REPLY = "This submission is deliberately incorrect and does not answer the task."
"""A non-empty wrong submission, so a judge-graded negative reaches the model instead of a local gate."""


def _with_wrong_negative(controls: Any, tasks: Sequence[TaskSpec]) -> Any:
    """Give a judge-graded source a non-empty wrong negative control.

    A judge-graded grader rejects an empty submission in a local gate, and a control decided
    without a remote verdict is not evidence, so the negative has to carry text the model grades.
    """
    from taskcompendium.pipeline.models import Controls, Reply  # noqa: PLC0415
    from taskcompendium.pipeline.verification import answer_event  # noqa: PLC0415

    judge_graded = any(
        (spec := embedded_taskcompendium_spec(task)) is not None and grades_with_judge(spec.grader) for task in tasks
    )
    if not judge_graded or (controls is not None and controls.negative is not None):
        return controls

    def negative(task: Any) -> Any:
        return Reply(answer_event(task, WRONG_REPLY))

    if controls is None:
        return Controls(negative=negative)
    return Controls(
        golden=controls.golden,
        negative=negative,
        memory_mb=controls.memory_mb,
        negative_reward=controls.negative_reward,
        storage_mb=controls.storage_mb,
    )


def replace_controls(controls: Any, *, golden: Any) -> Any:
    """The source's controls with a supplied positive submission."""
    from taskcompendium.pipeline.models import Controls  # noqa: PLC0415

    return Controls(
        golden=golden,
        negative=controls.negative,
        memory_mb=controls.memory_mb,
        negative_reward=controls.negative_reward,
        storage_mb=controls.storage_mb,
    )


def _judge_connection() -> Any:
    """The pinned judge relay a judge-graded source needs, or None when this run has no credentials."""
    from verifyit.modes.grade_judge import JudgeConnection  # noqa: PLC0415

    key = get_secret("TOGETHER_API_KEY")
    if not key or not JUDGE_BASE_URL:
        return None
    return JudgeConnection(JUDGE_BASE_URL, key, default_model=JUDGE_MODEL)


def _materialize_package_locks(source_id: str) -> str | None:
    """Rebuild a recipe grader's uv lock when the worker-local copy a source references is absent."""
    from experiments.post_training.atlas_v2.adapters.main_converter import _ensure_lock_materialized  # noqa: PLC0415
    from experiments.post_training.task_curation.pipeline import (  # noqa: PLC0415
        CurationRecipe,
        Placement,
        placement,
        planned_lock_url,
    )
    from experiments.post_training.task_curation.sources import all_sources  # noqa: PLC0415

    raw = all_sources().get(source_id)
    if raw is None or not isinstance(raw.config, CurationRecipe):
        return None
    grader = raw.config.grader
    if grader is None or grader.image is not None or placement(grader) == Placement.BUILT_IMAGE:
        return None
    lock_url = planned_lock_url(grader)
    try:
        _ensure_lock_materialized(grader, lock_url)
    except (OSError, RuntimeError, ValueError) as error:
        return f"{type(error).__name__}: {error}"[:300]
    return None


def _controls(source_id: str) -> Any:
    """The source's own golden and negative control submissions, or None when it declares none."""
    from experiments.post_training.task_curation.pipeline import CurationRecipe  # noqa: PLC0415
    from experiments.post_training.task_curation.sources import all_sources  # noqa: PLC0415

    raw = all_sources().get(source_id)
    if raw is None or not isinstance(raw.config, CurationRecipe) or raw.config.controls is None:
        return None
    return raw.config.controls


class SnapshotRecordingProbe:
    """Record the Daytona snapshots each probe boots, so a wave can delete exactly those."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.names: set[str] = set()

    def probe(self, request: ProbeRequest) -> ProbeOutcome:
        self.names.update(sandbox_snapshot_names(request))
        return self._inner.probe(request)


def _snapshot_inventory() -> tuple[set[str] | None, str | None]:
    """Every account snapshot name and the ones a live sandbox references, or an error message.

    Snapshot bookkeeping never aborts a sizing wave: an unavailable inventory disables cleanup
    for the wave, because deleting without pre-existing evidence is the unrecoverable mistake.
    """
    from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection  # noqa: PLC0415
    from shellbox.backends.daytona.snapshot import list_snapshots, referenced_snapshots  # noqa: PLC0415

    key = get_secret(ACCOUNT_KEY_ENVS[Account(DAYTONA_ACCOUNT)])
    if not key:
        return None, "missing Daytona credential"

    async def observe() -> tuple[set[str], set[str]]:
        client = DaytonaConnection(api_key=key).client_factory()()
        async with client:
            return (
                {snapshot.name for snapshot in await list_snapshots(client)},
                await referenced_snapshots(client),
            )

    try:
        names, referenced = asyncio.run(observe())
    except (RuntimeError, OSError, ValueError) as error:
        return None, f"{type(error).__name__}: {error}"[:300]
    return names - referenced, None


ERROR_SNAPSHOT_STATE = "error"
"""The provider state of a snapshot whose build failed; it stays unusable but counts against quota."""


def _snapshot_state(snapshot: Any) -> str:
    state = getattr(snapshot, "state", None)
    return getattr(state, "value", str(state))


def _snapshot_total() -> tuple[int | None, str | None]:
    """Every account snapshot's count across all provider states, or an error message."""
    from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection  # noqa: PLC0415
    from shellbox.backends.daytona.snapshot import list_snapshots  # noqa: PLC0415

    key = get_secret(ACCOUNT_KEY_ENVS[Account(DAYTONA_ACCOUNT)])
    if not key:
        return None, "missing Daytona credential"

    async def observe() -> int:
        client = DaytonaConnection(api_key=key).client_factory()()
        async with client:
            return len(await list_snapshots(client))

    try:
        return asyncio.run(observe()), None
    except (RuntimeError, OSError, ValueError) as error:
        return None, f"{type(error).__name__}: {error}"[:300]


def _snapshots_used_since(names: set[str], *, since: Any) -> set[str]:
    """The named snapshots whose provider last-use is at or after ``since`` (all of them without one)."""
    if not names or since is None:
        return set(names)
    from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection  # noqa: PLC0415
    from shellbox.backends.daytona.snapshot import list_snapshots, snapshot_last_used  # noqa: PLC0415

    key = get_secret(ACCOUNT_KEY_ENVS[Account(DAYTONA_ACCOUNT)])
    if not key:
        raise SystemExit(f"Missing {ACCOUNT_KEY_ENVS[Account(DAYTONA_ACCOUNT)]}; pass the Daytona secret ref")

    async def observe() -> set[str]:
        client = DaytonaConnection(api_key=key).client_factory()()
        async with client:
            touched: set[str] = set()
            for snapshot in await list_snapshots(client):
                if snapshot.name not in names:
                    continue
                used = snapshot_last_used(snapshot)
                if used is not None and used >= since:
                    touched.add(snapshot.name)
            return touched

    return asyncio.run(observe())


def _delete_snapshots(names: set[str], *, keep: set[str]) -> list[str]:
    """Delete the named snapshots this wave created, and any failed build among them.

    A name the wave booted is removed unless a pre-existing snapshot or a live sandbox protects
    it. A failed build is removed even when it predates the wave: an ERROR snapshot is an
    unusable build artifact that still counts against the account quota.
    """
    if not names:
        return []
    from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection  # noqa: PLC0415
    from shellbox.backends.daytona.snapshot import list_snapshots, referenced_snapshots  # noqa: PLC0415

    key = get_secret(ACCOUNT_KEY_ENVS[Account(DAYTONA_ACCOUNT)])
    if not key:
        raise SystemExit(f"Missing {ACCOUNT_KEY_ENVS[Account(DAYTONA_ACCOUNT)]}; pass the Daytona secret ref")

    async def purge() -> list[str]:
        client = DaytonaConnection(api_key=key).client_factory()()
        async with client:
            referenced = await referenced_snapshots(client)
            deleted: list[str] = []
            for snapshot in await list_snapshots(client):
                if snapshot.name not in names or snapshot.name in referenced:
                    continue
                failed_build = _snapshot_state(snapshot) == ERROR_SNAPSHOT_STATE
                if not failed_build and snapshot.name in keep:
                    continue
                await client.snapshot.delete(snapshot)
                deleted.append(snapshot.name)
            return deleted

    return asyncio.run(purge())


def profile_source(
    item: dict[str, Any],
    *,
    sample_size: int,
    concurrency: int,
    backend: str = LOCAL_BACKEND,
    preexisting_snapshots: set[str] | None = None,
) -> dict[str, Any]:
    """Profile one source's sandbox roles through its own controls or, failing that, its negatives."""
    from experiments.post_training.atlas_v2.adapters.main_converter import TaskCompendiumControlExecutor  # noqa: PLC0415

    source_id = str(item["source_id"])
    try:
        tasks = _tasks(str(item["final_tasks_uri"]), rows=PROFILE_SCAN_ROWS)
    except OversizedRowGroupError as error:
        return {"source_id": source_id, "status": "oversized_row_group", "error": str(error)}
    except (OSError, ValueError, pa.ArrowInvalid) as error:
        return {"source_id": source_id, "status": "unreadable", "error": f"{type(error).__name__}: {error}"[:300]}
    _materialize_package_locks(source_id)
    controls, controls_source = _positive_controls(source_id, tasks)
    positive = controls_source != "negative_only"
    executor = TaskCompendiumControlExecutor(
        controls_by_source={source_id: controls} if controls is not None else None,
        open_machines=lambda: _machines(backend),
        judge_connection=_judge_connection(),
    )
    probe = SnapshotRecordingProbe(
        ControlsSandboxProbe(executor.run_controls, backend="daytona", max_concurrency=concurrency)
    )
    try:
        selection = profile_source_environments(
            source_id=source_id,
            tasks=tasks,
            probe=probe,
            positive_controls=positive,
            sample_size=sample_size,
        )
    except Exception as error:
        return {"source_id": source_id, "status": "failed", "error": f"{type(error).__name__}: {error}"[:500]}
    deleted: list[str] = []
    cleanup_error: str | None = None
    if backend != LOCAL_BACKEND and preexisting_snapshots is not None:
        try:
            deleted = _delete_snapshots(probe.names, keep=preexisting_snapshots)
        except (RuntimeError, OSError, ValueError) as error:
            cleanup_error = f"{type(error).__name__}: {error}"[:300]
    profile = selection.profile
    if profile is None:
        return {
            "source_id": source_id,
            "status": "already_sized",
            "rows_sampled": len(tasks),
            "snapshots_booted": sorted(probe.names),
            "snapshots_deleted": deleted,
            **({"snapshot_cleanup_error": cleanup_error} if cleanup_error else {}),
        }
    return {
        "source_id": source_id,
        "status": "profiled",
        "rows_sampled": len(tasks),
        "sample_size": profile.sample_size,
        "positive_controls": controls_source,
        "controls_missing": not positive,
        "selected": {
            role.role.value: asdict(role.selected) if role.selected is not None else None for role in profile.roles
        },
        "roles": {role.role.value: role.to_dict() for role in profile.roles},
        "snapshots_booted": sorted(probe.names),
        "snapshots_deleted": deleted,
        **({"snapshot_cleanup_error": cleanup_error} if cleanup_error else {}),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """The one place this tool's flags are declared, so a caller and a test see the same set."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("audit", "profile", "purge", "summarize"), required=True)
    parser.add_argument("--manifest-uri", default=None, help="Object-storage JSON of the source manifest.")
    parser.add_argument("--report-uri", required=True, help="Where to write this run's JSON report.")
    parser.add_argument("--sources", default=None, help="Comma-separated source ids to restrict the run to.")
    parser.add_argument("--max-sources", type=int, default=None)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_PROFILE_SAMPLE_SIZE)
    parser.add_argument("--max-concurrent", type=int, default=8, help="Sandboxes one probe may open at once.")
    parser.add_argument(
        "--since",
        default=None,
        help="Purge mode: only delete evidence snapshots last used at or after this ISO timestamp.",
    )
    parser.add_argument(
        "--profile-prefix",
        default=None,
        help="Write each source's verdict here as its own immutable JSON, and resume past the ones already written.",
    )
    parser.add_argument(
        "--backend",
        choices=PROFILE_BACKENDS,
        default=LOCAL_BACKEND,
        help="Where probes boot: local (worker host, no Daytona snapshots) or daytona.",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = _parse_args()

    manifest = _manifest(args.manifest_uri)
    if args.sources:
        wanted = {source.strip() for source in args.sources.split(",") if source.strip()}
        manifest = [item for item in manifest if item["source_id"] in wanted]
    report: dict[str, Any] = {"mode": args.mode, "sources_in_manifest": len(manifest)}
    results: list[dict[str, Any]] = []
    if args.mode == "summarize":
        report["population"] = _summarize_population(manifest, profile_prefix=args.profile_prefix)
    elif args.mode == "purge":
        names = _evidence_snapshot_names(manifest, profile_prefix=args.profile_prefix)
        since = datetime.fromisoformat(args.since).astimezone(UTC) if args.since else None
        touched = _snapshots_used_since(names, since=since)
        deleted = _delete_snapshots(touched, keep=set())
        report["evidence_snapshot_names"] = len(names)
        report["touched_since"] = len(touched)
        report["deleted"] = sorted(deleted)
    elif args.mode == "audit":
        audited = manifest[: args.max_sources] if args.max_sources is not None else manifest
        results = [_logged(audit_source, item) for item in audited]
    else:
        if args.backend == LOCAL_BACKEND:
            # A local wave touches no Daytona account, so it needs neither quota nor credentials.
            concurrency = max(1, args.max_concurrent)
        else:
            limit, usage = asyncio.run(_daytona_limits())
            # A failed quota read leaves the concurrency at the caller's cap rather than stopping it.
            concurrency = max(1, min(args.max_concurrent, limit)) if limit > 0 else max(1, args.max_concurrent)
            report["daytona_usage"] = usage
        report["sandbox_concurrency"] = concurrency
        unsized = [item for item in manifest if audit_source(item).get("status", "").startswith("unsized")]
        report["unsized_sources"] = len(unsized)
        if args.max_sources is not None:
            unsized = unsized[: args.max_sources]
        report["sources_profiled_target"] = len(unsized)
        report["backend"] = args.backend
        preexisting: set[str] | None = None
        if args.backend != LOCAL_BACKEND:
            preexisting, inventory_error = _snapshot_inventory()
            if inventory_error is not None:
                report["snapshot_inventory_error"] = inventory_error
            report["snapshots_preexisting"] = len(preexisting) if preexisting is not None else None
        results = []
        paused_reason: str | None = None
        for item in unsized:
            # A local wave creates no Daytona snapshot, so only a Daytona wave is paced.
            if args.backend != LOCAL_BACKEND:
                paused_reason = _snapshot_gate(preexisting) or _lane_cap_reason(results, preexisting)
            if paused_reason is not None:
                report["paused"] = paused_reason
                break
            results.append(
                _profile_and_record(
                    item,
                    sample_size=args.sample_size,
                    concurrency=concurrency,
                    profile_prefix=args.profile_prefix,
                    backend=args.backend,
                    preexisting_snapshots=preexisting,
                )
            )
        report["paused"] = paused_reason
        report["resumed"] = sum(1 for result in results if result.get("resumed"))
        report["snapshots_deleted"] = sorted(
            {name for result in results for name in result.get("snapshots_deleted", ())}
        )
        report["snapshots_booted"] = sorted({name for result in results for name in result.get("snapshots_booted", ())})

    if results:
        report["results"] = results
        report["status_counts"] = dict(sorted(_count_statuses(results).items()))
        report["unsized_ids"] = sorted(
            str(result["source_id"]) for result in results if str(result["status"]).startswith("unsized")
        )
        report["audit_summary"] = _audit_summary(results)
    uri, sha256 = _write_report(args.report_uri, report)
    print("ATLAS_ENV_PROFILING_REPORT " + json.dumps({"report_uri": uri, "sha256": sha256, **_summary(report)}))
    if "audit_summary" in report:
        print("ATLAS_ENV_PROFILING_AUDIT " + json.dumps(report["audit_summary"]))


def _audit_summary(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Count which sandbox roles and which fields the unsized sources are missing."""
    roles: dict[str, int] = {}
    missing: dict[str, int] = {}
    for result in results:
        for role in result.get("roles") or ():
            roles[role] = roles.get(role, 0) + 1
        for role, fields in (result.get("gaps") or {}).items():
            for field in fields:
                key = f"{role}:{field}"
                missing[key] = missing.get(key, 0) + 1
    return {
        "sources_by_role": dict(sorted(roles.items())),
        "sources_missing_field": dict(sorted(missing.items())),
    }


def _profile_and_record(
    item: dict[str, Any],
    *,
    sample_size: int,
    concurrency: int,
    profile_prefix: str | None,
    backend: str = LOCAL_BACKEND,
    preexisting_snapshots: set[str] | None = None,
) -> dict[str, Any]:
    """Profile one source and keep its verdict, skipping a source a previous wave already finished.

    A final verdict is resumed from the source's own record. A failure is retried and its retried
    verdict lands under ``retry/``, so an infrastructure failure can be measured again without
    overwriting a record.
    """
    # Reading and resuming span every prefix a population was written under; new verdicts land
    # under the first, so a run never writes a path assembled from several prefixes.
    prefixes = [candidate.strip().rstrip("/") for candidate in (profile_prefix or "").split(",") if candidate.strip()]
    prefix = prefixes[0] if prefixes else None
    name = f"{slug(str(item['source_id']))}.json"
    per_source_uri = f"{prefix}/{name}" if prefix else None
    retry_uri = f"{prefix}/retry/{name}" if prefix else None
    for read_prefix in prefixes:
        for candidate in (f"{read_prefix}/retry/{name}", f"{read_prefix}/{name}"):
            if not StoragePath(candidate).exists():
                continue
            stored = json.loads(StoragePath(candidate).read_bytes().decode("utf-8"))
            # Only a final verdict resumes: a stored failure — canonical or a previous retry — is
            # re-measured, which is the whole point of the retry record.
            if not final_verdict(stored):
                continue
            print(
                f"ATLAS_ENV_PROFILING_SOURCE {json.dumps({'source_id': stored['source_id'], 'status': 'resumed'})}",
                flush=True,
            )
            return {**stored, "resumed": True}
    result = _logged(
        lambda source: profile_source(
            source,
            sample_size=sample_size,
            concurrency=concurrency,
            backend=backend,
            preexisting_snapshots=preexisting_snapshots,
        ),
        item,
    )
    if prefix is not None and per_source_uri is not None and retry_uri is not None:
        _write_immutable_json(_free_record_uri(prefix, name, result), result)
    return result


def _source_verdict(manifest_item: dict[str, Any], *, prefix: str) -> dict[str, Any] | None:
    """One source's best recorded verdict under one prefix."""
    name = f"{slug(str(manifest_item['source_id']))}.json"
    canonical = _read_record(f"{prefix}/{name}")
    if canonical is not None and final_verdict(canonical):
        return canonical
    retries = [record for record in (_read_record(f"{prefix}/retry/{name}"),) if record is not None]
    for index in range(2, 10):
        record = _read_record(f"{prefix}/retry/{name.removesuffix('.json')}-{index}.json")
        if record is not None:
            retries.append(record)
    for record in retries:
        if final_verdict(record):
            return record
    return retries[-1] if retries else canonical


def _best_verdict(candidates: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """The one verdict that describes a source: a measured one beats an older skip, a skip beats a failure."""
    if not candidates:
        return None
    rank = {"profiled": 0, "already_sized": 1, "skipped_no_controls": 3, "unreadable": 4}
    return min(
        candidates,
        key=lambda verdict: rank.get(str(verdict["status"]), 5),
    )


def _read_record(uri: str) -> dict[str, Any] | None:
    path = StoragePath(uri)
    if not path.exists():
        return None
    return json.loads(path.read_bytes().decode("utf-8"))


def _summarize_population(manifest: Sequence[dict[str, Any]], *, profile_prefix: str | None) -> dict[str, Any]:
    """The final breakdown of a population from its recorded verdicts."""
    if profile_prefix is None:
        raise SystemExit("--mode summarize requires --profile-prefix")
    prefixes = [candidate.strip().rstrip("/") for candidate in profile_prefix.split(",") if candidate.strip()]
    statuses: Counter[str] = Counter()
    native: Counter[str] = Counter()
    bases: Counter[str] = Counter()
    failures: dict[str, str] = {}
    measured = 0
    for item in manifest:
        candidates = [
            verdict for prefix in prefixes for verdict in (_source_verdict(item, prefix=prefix),) if verdict is not None
        ]
        verdict = _best_verdict(candidates)
        if verdict is None:
            statuses["unmeasured"] += 1
            continue
        status = str(verdict["status"])
        statuses[status] += 1
        native[str(verdict.get("positive_controls") or "unrecorded")] += 1
        for role, role_evidence in (verdict.get("roles") or {}).items():
            bases[f"{role}:{role_evidence.get('sizing_basis', 'unrecorded')}"] += 1
        if status == "profiled":
            measured += 1
        elif status == "failed":
            failures[str(verdict["source_id"])] = str(verdict.get("error", ""))[:200]
    return {
        "sources": len(manifest),
        "status_counts": dict(sorted(statuses.items())),
        "positive_controls": dict(sorted(native.items())),
        "sizing_basis": dict(sorted(bases.items())),
        "profiled_sources": measured,
        "failures": dict(sorted(failures.items())),
    }


def _lane_cap_reason(results: Sequence[dict[str, Any]], preexisting: set[str] | None) -> str | None:
    """Stop a Daytona wave once it has created the per-lane snapshot allowance."""
    booted = {name for result in results for name in result.get("snapshots_booted", ())}
    deleted = {name for result in results for name in result.get("snapshots_deleted", ())}
    # The allowance bounds what this lane holds live, so a source whose snapshots it already
    # deleted gives its slot back instead of ending the wave after eight images.
    live = {name for name in booted - deleted if preexisting is None or name not in preexisting}
    if len(live) < LANE_SNAPSHOT_CAP:
        return None
    return f"this lane holds {len(live)} live snapshots, at its {LANE_SNAPSHOT_CAP}-snapshot allowance"


def _snapshot_gate(preexisting: set[str] | None) -> str | None:
    """Stop creating snapshots once the account holds too many, counting every state.

    Failed builds are swept first because an ERROR snapshot is unusable yet counts against the
    quota; if the account is still at the gate the wave pauses rather than risk the account.
    """
    total, _ = _snapshot_total()
    if total is None or total < SNAPSHOT_QUOTA_GATE:
        return None
    if preexisting is not None:
        # keep=preexisting protects every healthy snapshot; only failed builds are swept.
        _delete_snapshots(set(preexisting), keep=preexisting)
        total, _ = _snapshot_total()
        if total is not None and total < SNAPSHOT_QUOTA_GATE:
            return None
    return f"account holds {total} snapshots at or above the {SNAPSHOT_QUOTA_GATE} gate"


def _free_record_uri(prefix: str, name: str, result: dict[str, Any]) -> str:
    """The first record key this verdict may occupy: a final verdict owns the source's own key."""
    canonical = f"{prefix}/{name}"
    if final_verdict(result) and not StoragePath(canonical).exists():
        return canonical
    stem = name.removesuffix(".json")
    candidates = [f"{prefix}/retry/{name}"] + [f"{prefix}/retry/{stem}-{index}.json" for index in range(2, 10)]
    for candidate in candidates:
        if not StoragePath(candidate).exists():
            return candidate
    raise FileExistsError(f"No free record key left for {name} under {prefix}/retry")


FINAL_VERDICTS = frozenset({"profiled", "already_sized", "oversized_row_group", "unreadable"})
"""Verdicts a later wave does not repeat; every other verdict is retried under ``retry/``."""


def final_verdict(result: dict[str, Any]) -> bool:
    return str(result["status"]) in FINAL_VERDICTS


def _evidence_snapshot_names(manifest: Sequence[dict[str, Any]], *, profile_prefix: str | None) -> set[str]:
    """Snapshot names recomputable from a wave's own per-source evidence, and nothing else.

    Each recorded attempt carries the sizing it probed, so re-stamping the source's task rows at
    that sizing reproduces exactly the (image, cpus, memory, disk) pairs the wave booted.
    """
    if profile_prefix is None:
        return set()
    prefixes = [candidate.strip().rstrip("/") for candidate in profile_prefix.split(",") if candidate.strip()]
    names: set[str] = set()
    for item in manifest:
        source_id = str(item["source_id"])
        name = f"{slug(source_id)}.json"
        for prefix in prefixes:
            for candidate in (f"{prefix}/retry/{name}", f"{prefix}/{name}"):
                path = StoragePath(candidate)
                if not path.exists():
                    continue
                stored = json.loads(path.read_bytes().decode("utf-8"))
                names.update(_snapshot_names_from_record(stored, str(item["final_tasks_uri"])))
    return names


def _snapshot_names_from_record(stored: dict[str, Any], tasks_uri: str) -> set[str]:
    """The snapshots one recorded source verdict booted, recomputed from its attempts."""
    attempts = [
        (role, attempt) for role, role_attempts in (stored.get("attempts") or {}).items() for attempt in role_attempts
    ]
    if not attempts:
        return set()
    try:
        tasks = _tasks(tasks_uri, rows=PROFILE_SCAN_ROWS)
    except (OversizedRowGroupError, OSError, ValueError, pa.ArrowInvalid):
        return set()
    names: set[str] = set()
    for role, attempt in attempts:
        sizing = _sizing_from_dict(attempt["sizing"])
        sandbox_role = SandboxRole(role)
        stamped = tuple(stamp_sandbox_sizing(task, {sandbox_role: sizing}) for task in tasks)
        names.update(sandbox_snapshot_names(ProbeRequest(role=sandbox_role, tasks=stamped, sizing=sizing)))
    return names


def _sizing_from_dict(payload: dict[str, Any]) -> Any:
    from experiments.post_training.atlas_v2.stages.env_profiling import (  # noqa: PLC0415
        ResourcePoint,
        SandboxSizing,
    )

    return SandboxSizing(
        resources=ResourcePoint(
            cpus=int(payload["cpus"]),
            memory_mb=int(payload["memory_mb"]),
            storage_mb=payload.get("storage_mb"),
        ),
        network=NetworkPolicy(payload["network"]),
        offline_after_setup=bool(payload["offline_after_setup"]),
        startup_timeout=float(payload["startup_timeout"]),
        turn_timeout=float(payload["turn_timeout"]),
    )


def _write_immutable_json(uri: str, payload: Any) -> str:
    """Write one JSON document and refuse to overwrite an existing object."""
    target = StoragePath(uri)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    target.write_bytes(json.dumps(payload, indent=2, sort_keys=True).encode("utf-8"))
    return str(target)


def _logged(inspect: Any, item: dict[str, Any]) -> dict[str, Any]:
    """Report one source's verdict as it lands, so a long wave is observable while it runs."""
    result = inspect(item)
    fields = ("source_id", "status", "selected", "error")
    print(
        f"ATLAS_ENV_PROFILING_SOURCE {json.dumps({key: result[key] for key in fields if key in result})}",
        flush=True,
    )
    return result


def _count_statuses(results: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in results:
        counts[str(result["status"])] = counts.get(str(result["status"]), 0) + 1
    return counts


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "mode": report["mode"],
        "sources": report["sources_in_manifest"],
        "status_counts": report.get("status_counts", {}),
        **({"deleted_snapshots": len(report["deleted"])} if "deleted" in report else {}),
        **({"evidence_names": report["evidence_snapshot_names"]} if "evidence_snapshot_names" in report else {}),
        **({"touched_since": report["touched_since"]} if "touched_since" in report else {}),
        **({"population": report["population"]} if "population" in report else {}),
        **({"paused": report["paused"]} if report.get("paused") else {}),
        **({"sandbox_concurrency": report["sandbox_concurrency"]} if "sandbox_concurrency" in report else {}),
    }


def _write_report(uri: str, report: dict[str, Any]) -> tuple[str, str]:
    payload = json.dumps(report, indent=2, sort_keys=True).encode("utf-8")
    target = StoragePath(uri)
    with target.open("wb") as stream:
        stream.write(payload)
    return str(target), hashlib.sha256(payload).hexdigest()


if __name__ == "__main__":
    main()
