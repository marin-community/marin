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
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import get_secret
from taskcompendium.models import grades_with_judge

from experiments.post_training.atlas_v2.models import TaskSpec, slug
from experiments.post_training.atlas_v2.stages.env_profiling import (
    DEFAULT_PROFILE_SAMPLE_SIZE,
    ControlsSandboxProbe,
    SandboxRole,
    embedded_taskcompendium_spec,
    profile_source_environments,
    sandbox_environment,
    sizing_gaps,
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


def _machines() -> Any:
    """A Shellbox context over the Daytona data account, the only backend that boots these images."""
    from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection  # noqa: PLC0415
    from shellbox.backends.daytona.machine import DaytonaMachineFactory  # noqa: PLC0415
    from shellbox.backends.local.machine import LocalMachineFactory  # noqa: PLC0415
    from shellbox.backends.shellsim.machine import ShellSimMachineFactory  # noqa: PLC0415
    from shellbox.context import ShellboxContext  # noqa: PLC0415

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
    from taskcompendium.pipeline.models import Controls, Reply  # noqa: PLC0415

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
        return controls, "negative_only"

    def golden(task: Any) -> Any:
        answer = answers.get(task.id)
        return None if answer is None else Reply(answer_reply(task, answer))

    if controls is None:
        return Controls(golden=golden), "reference_solution"
    return replace_controls(controls, golden=golden), "reference_solution"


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


def _controls(source_id: str) -> Any:
    """The source's own golden and negative control submissions, or None when it declares none."""
    from experiments.post_training.task_curation.pipeline import CurationRecipe  # noqa: PLC0415
    from experiments.post_training.task_curation.sources import all_sources  # noqa: PLC0415

    raw = all_sources().get(source_id)
    if raw is None or not isinstance(raw.config, CurationRecipe) or raw.config.controls is None:
        return None
    return raw.config.controls


def _judge_graded(tasks: Sequence[TaskSpec]) -> bool:
    for task in tasks:
        spec = embedded_taskcompendium_spec(task)
        if spec is not None and grades_with_judge(spec.grader):
            return True
    return False


def profile_source(item: dict[str, Any], *, sample_size: int, concurrency: int) -> dict[str, Any]:
    """Profile one source's sandbox roles through its own controls or, failing that, its negatives."""
    from experiments.post_training.atlas_v2.adapters.main_converter import TaskCompendiumControlExecutor  # noqa: PLC0415

    source_id = str(item["source_id"])
    try:
        tasks = _tasks(str(item["final_tasks_uri"]), rows=PROFILE_SCAN_ROWS)
    except OversizedRowGroupError as error:
        return {"source_id": source_id, "status": "oversized_row_group", "error": str(error)}
    except (OSError, ValueError, pa.ArrowInvalid) as error:
        return {"source_id": source_id, "status": "unreadable", "error": f"{type(error).__name__}: {error}"[:300]}
    if _judge_graded(tasks):
        return {"source_id": source_id, "status": "skipped_judge"}

    controls, controls_source = _positive_controls(source_id, tasks)
    positive = controls_source != "negative_only"
    executor = TaskCompendiumControlExecutor(
        controls_by_source={source_id: controls} if controls is not None else None,
        open_machines=_machines,
    )
    probe = ControlsSandboxProbe(executor.run_controls, backend="daytona", max_concurrency=concurrency)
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
    profile = selection.profile
    if profile is None:
        return {"source_id": source_id, "status": "already_sized", "rows_sampled": len(tasks)}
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("audit", "profile"), required=True)
    parser.add_argument("--manifest-uri", default=None, help="Object-storage JSON of the source manifest.")
    parser.add_argument("--report-uri", required=True, help="Where to write this run's JSON report.")
    parser.add_argument("--sources", default=None, help="Comma-separated source ids to restrict the run to.")
    parser.add_argument("--max-sources", type=int, default=None)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_PROFILE_SAMPLE_SIZE)
    parser.add_argument("--max-concurrent", type=int, default=8, help="Sandboxes one probe may open at once.")
    parser.add_argument(
        "--profile-prefix",
        default=None,
        help="Write each source's verdict here as its own immutable JSON, and resume past the ones already written.",
    )
    args = parser.parse_args()

    manifest = _manifest(args.manifest_uri)
    if args.sources:
        wanted = {source.strip() for source in args.sources.split(",") if source.strip()}
        manifest = [item for item in manifest if item["source_id"] in wanted]
    report: dict[str, Any] = {"mode": args.mode, "sources_in_manifest": len(manifest)}
    if args.mode == "audit":
        audited = manifest[: args.max_sources] if args.max_sources is not None else manifest
        results = [_logged(audit_source, item) for item in audited]
    else:
        limit, usage = asyncio.run(_daytona_limits())
        # A failed quota read leaves the concurrency at the caller's cap rather than stopping the wave.
        concurrency = max(1, min(args.max_concurrent, limit)) if limit > 0 else max(1, args.max_concurrent)
        report["daytona_usage"] = usage
        report["sandbox_concurrency"] = concurrency
        unsized = [item for item in manifest if audit_source(item).get("status", "").startswith("unsized")]
        report["unsized_sources"] = len(unsized)
        if args.max_sources is not None:
            unsized = unsized[: args.max_sources]
        report["sources_profiled_target"] = len(unsized)
        results = [
            _profile_and_record(
                item,
                sample_size=args.sample_size,
                concurrency=concurrency,
                profile_prefix=args.profile_prefix,
            )
            for item in unsized
        ]
        report["resumed"] = sum(1 for result in results if result.get("resumed"))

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
    item: dict[str, Any], *, sample_size: int, concurrency: int, profile_prefix: str | None
) -> dict[str, Any]:
    """Profile one source and keep its verdict, skipping a source a previous wave already profiled."""
    per_source_uri = f"{profile_prefix.rstrip('/')}/{slug(str(item['source_id']))}.json" if profile_prefix else None
    if per_source_uri is not None and StoragePath(per_source_uri).exists():
        stored = json.loads(StoragePath(per_source_uri).read_bytes().decode("utf-8"))
        print(
            f"ATLAS_ENV_PROFILING_SOURCE {json.dumps({'source_id': stored['source_id'], 'status': 'resumed'})}",
            flush=True,
        )
        return {**stored, "resumed": True}
    result = _logged(lambda source: profile_source(source, sample_size=sample_size, concurrency=concurrency), item)
    if per_source_uri is not None:
        _write_immutable_json(per_source_uri, result)
    return result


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
        "status_counts": report["status_counts"],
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
