# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Administrative sweeps over the eval archive fleet.

``upgrade-format`` moves sealed FineStore v1 archives onto transactional manifests;
``backfill-samples`` brings archives up to the current contract from each run's kept
``samples_*.jsonl``; ``rebuild-samples`` re-derives them from the sources preserved inside the
archive, for a run whose results tree is gone; ``name-pass-at-k`` rewrites run descriptors that stored
a pass@k metric under its earlier ``any_trial_of`` field. These are operator tools, not part of
launching an evaluation.
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from enum import StrEnum
from functools import partial

import click
from evalrecords.lm_eval_samples import (
    export_lm_eval_samples,
    preserved_sample_sources,
    rebuild_lm_eval_samples,
)
from evalrecords.records import (
    CW_RECORDS_PREFIX,
    DEFAULT_SCAN_PREFIXES,
    LEGACY_CW_RECORDS_PREFIX,
    EvalRunRecord,
    EvalTaskRef,
    list_records,
)
from evalrecords.rollout_attempts import RUN_OBJECT
from finestore.eval import ARCHIVE_SAMPLES_TABLE, SCHEMA_VERSION
from finestore.migrations import migrate
from finestore.reader import ReadView
from finestore.store import DataStore
from rigging.filesystem.s3_compat import configure_coreweave_s3
from taskcompendium.evaluation.spec import TrialAggregation

from experiments.evaluation.migrations.format_smoke import (
    FleetSelection,
    SmokeUpgradeResult,
    fleet_destination,
    select_v1_archive,
    select_v1_fleet,
    smoke_destination,
    smoke_upgrade,
    smoke_upgrade_fleet,
)

logger = logging.getLogger(__name__)


@click.group()
def cli() -> None:
    """Fleet-wide maintenance of eval sample archives."""


# One worker holds a run's whole sample file in memory while normalizing it, and the largest are a
# few hundred megabytes, so this trades throughput against a bounded footprint on a CPU node.
_DEFAULT_SWEEP_WORKERS = 8
_DEFAULT_SMOKE_MAX_BYTES = 256 * 1024 * 1024
_DEFAULT_FLEET_SMOKE_WORKERS = 4
_CW_RECORDS_PREFIXES = (CW_RECORDS_PREFIX, LEGACY_CW_RECORDS_PREFIX)


class FleetSmokeMode(StrEnum):
    """Write behavior for a fleet migration rehearsal."""

    INVENTORY = "inventory"
    KEEP_TEMP = "keep-temp"
    CLEANUP = "cleanup"


@dataclass(frozen=True)
class SweepOutcome:
    """What a sweep did to one archive: ``category`` for the tally, ``detail`` for the reported line."""

    category: str
    detail: str


@dataclass(frozen=True)
class ArchiveSweep:
    """Records and display labels for one archive visited by a sweep."""

    records: tuple[EvalRunRecord, ...] = ()
    run_ids: tuple[str, ...] = ()


@cli.command("upgrade-format")
@click.argument("results_paths", nargs=-1)
@click.option(
    "--prefix",
    "prefixes",
    multiple=True,
    help=f"Object-store prefix(es) to scan for records; repeatable. Defaults to {DEFAULT_SCAN_PREFIXES}.",
)
@click.option(
    "--workers",
    default=_DEFAULT_SWEEP_WORKERS,
    show_default=True,
    help="Sealed archives to migrate concurrently.",
)
def upgrade_format(results_paths: tuple[str, ...], prefixes: tuple[str, ...], workers: int) -> None:
    """Upgrade named RESULTS_PATHS, or every recorded run, from FineStore v1 to v2."""
    configure_coreweave_s3()
    resolved_prefixes = _resolve_prefixes(prefixes, results_paths)
    if results_paths:
        targets = selected_archives(resolved_prefixes, results_paths)
    else:
        selection = select_v1_fleet(resolved_prefixes)
        click.echo(
            json.dumps(
                {
                    "status": "upgrade_selection",
                    "records": selection.records,
                    "unique_results": selection.unique_results,
                    "sealed_v1": len(selection.sources) - len(selection.unsealed_v1),
                    "unsealed_v1": selection.unsealed_v1,
                    "already_current": selection.already_current,
                    "missing_archive": selection.missing_archive,
                    "foreign_results": selection.foreign_results,
                    "record_failures": selection.record_failures,
                    "unsupported": selection.unsupported,
                },
                sort_keys=True,
            )
        )
        _raise_for_selection_blockers(selection)
        unsealed = set(selection.unsealed_v1)
        targets = {source: ArchiveSweep() for source in selection.sources if source not in unsealed}
    _sweep_archives(targets, workers, _upgrade_one)


def _upgrade_one(results_path: str, _records: list[EvalRunRecord]) -> SweepOutcome:
    result = migrate(results_path)
    if not result.applied:
        return SweepOutcome("already_current", "current")
    token = result.token
    assert token is not None
    return SweepOutcome("upgraded", f"commit {token.sequence}:{token.commit_id}")


def _raise_for_selection_blockers(selection: FleetSelection) -> None:
    blockers = selection.record_failures + selection.unsupported
    if blockers:
        raise click.ClickException(f"fleet selection has {len(blockers)} blocking record or archive issue(s)")


@cli.command("smoke-upgrade")
@click.argument("results_path", required=False)
@click.option("--records-prefix", help="Choose one sealed v1 archive recorded under this prefix.")
@click.option("--destination", help="Temporary destination. Defaults to a same-region one-day prefix.")
@click.option(
    "--max-bytes",
    default=_DEFAULT_SMOKE_MAX_BYTES,
    show_default=True,
    type=click.IntRange(min=1),
    help="Maximum FineStore-owned bytes when selecting from --records-prefix.",
)
@click.option("--ttl-days", default=1, show_default=True, type=click.IntRange(min=1))
def smoke_upgrade_command(
    results_path: str | None,
    records_prefix: str | None,
    destination: str | None,
    max_bytes: int,
    ttl_days: int,
) -> None:
    """Clone one v1 archive to temporary storage, migrate it, and validate exact contents."""
    if (results_path is None) == (records_prefix is None):
        raise click.UsageError("pass exactly one RESULTS_PATH or --records-prefix")
    if any(path and path.startswith("s3://") for path in (results_path, records_prefix, destination)):
        configure_coreweave_s3()
    if results_path is not None:
        source = results_path
    else:
        assert records_prefix is not None
        source = select_v1_archive(records_prefix, max_bytes=max_bytes)
    resolved_destination = destination or smoke_destination(source, ttl_days=ttl_days)
    click.echo(json.dumps({"status": "copying", "source": source, "destination": resolved_destination}, sort_keys=True))
    result = smoke_upgrade(source, resolved_destination)
    click.echo(json.dumps({"status": "validated", **asdict(result)}, sort_keys=True))


@cli.command("smoke-upgrade-fleet")
@click.option(
    "--records-prefix",
    "records_prefixes",
    multiple=True,
    help=f"Record roots to scan; repeatable. Defaults to the CoreWeave roots {_CW_RECORDS_PREFIXES}.",
)
@click.option("--destination-root", help="Generated fleet root. Defaults to same-region one-day storage.")
@click.option(
    "--workers",
    default=_DEFAULT_FLEET_SMOKE_WORKERS,
    show_default=True,
    type=click.IntRange(min=1),
    help="Archives to clone and validate concurrently.",
)
@click.option("--ttl-days", default=1, show_default=True, type=click.IntRange(min=1))
@click.option(
    "--mode",
    type=click.Choice(tuple(mode.value for mode in FleetSmokeMode)),
    default=FleetSmokeMode.KEEP_TEMP.value,
    show_default=True,
    help="Inventory only, retain the validated temporary fleet, or delete it after complete success.",
)
def smoke_upgrade_fleet_command(
    records_prefixes: tuple[str, ...],
    destination_root: str | None,
    workers: int,
    ttl_days: int,
    mode: str,
) -> None:
    """Clone and validate every v1 archive selected from the record roots."""
    resolved_prefixes = records_prefixes or _CW_RECORDS_PREFIXES
    if any(path.startswith("s3://") for path in (*resolved_prefixes, destination_root or "")):
        configure_coreweave_s3()
    selection = select_v1_fleet(resolved_prefixes)
    click.echo(
        json.dumps(
            {
                "status": "selected_summary",
                "records": selection.records,
                "unique_results": selection.unique_results,
                "v1_archives": len(selection.sources),
                "unsealed_v1": len(selection.unsealed_v1),
                "already_current": selection.already_current,
                "missing_archive": selection.missing_archive,
                "foreign_results": selection.foreign_results,
                "record_failures": len(selection.record_failures),
                "unsupported": len(selection.unsupported),
            },
            sort_keys=True,
        )
    )
    click.echo(json.dumps({"status": "selected", **asdict(selection)}, sort_keys=True))
    _raise_for_selection_blockers(selection)
    fleet_mode = FleetSmokeMode(mode)
    if fleet_mode is FleetSmokeMode.INVENTORY:
        return

    root = destination_root or fleet_destination(resolved_prefixes[0], ttl_days=ttl_days)
    completed = 0

    def report(result: SmokeUpgradeResult) -> None:
        nonlocal completed
        completed += 1
        click.echo(
            json.dumps(
                {
                    "status": "validated_archive",
                    "completed": completed,
                    "total": len(selection.sources),
                    **asdict(result),
                },
                sort_keys=True,
            )
        )

    click.echo(json.dumps({"status": "starting", "destination_root": root}, sort_keys=True))
    result = smoke_upgrade_fleet(
        selection.sources,
        root,
        workers=workers,
        cleanup=fleet_mode is FleetSmokeMode.CLEANUP,
        on_result=report,
    )
    click.echo(
        json.dumps(
            {
                "status": "validated_fleet",
                "destination_root": result.destination_root,
                "archives": len(result.results),
                "source_objects": result.source_objects,
                "source_bytes": result.source_bytes,
                "rows": result.rows,
                "cleaned_up": result.cleaned_up,
            },
            sort_keys=True,
        )
    )


@cli.command("backfill-samples")
@click.argument("results_paths", nargs=-1)
@click.option(
    "--prefix",
    "prefixes",
    multiple=True,
    help=f"Object-store prefix(es) to scan for records; repeatable. Defaults to {DEFAULT_SCAN_PREFIXES}.",
)
@click.option(
    "--workers",
    default=_DEFAULT_SWEEP_WORKERS,
    show_default=True,
    help="Archives to export concurrently. Each holds one run's sample file in memory.",
)
def backfill_samples(results_paths: tuple[str, ...], prefixes: tuple[str, ...], workers: int) -> None:
    """Bring the named RESULTS_PATHS, or every recorded run, up to the current contract.

    Reads each run's kept ``samples_*.jsonl`` and rewrites its ``samples`` table. An archive a
    completed export already brought to the current version is skipped, so an interrupted sweep
    resumes where it stopped; use ``rebuild-samples`` to force one that is already current.
    """
    configure_coreweave_s3()
    _sweep_archives(selected_archives(_resolve_prefixes(prefixes, results_paths), results_paths), workers, _backfill_one)


def _resolve_prefixes(prefixes: tuple[str, ...], _results_paths: tuple[str, ...]) -> tuple[str, ...]:
    """Use the default record fleet when the caller did not name record prefixes."""
    if prefixes:
        return prefixes
    return tuple(DEFAULT_SCAN_PREFIXES)


def _backfill_one(results_path: str, records: list[EvalRunRecord]) -> SweepOutcome:
    """Export one archive unless a completed export already brought it to the current contract."""
    reader = ReadView(results_path)
    # The version alone is stamped as soon as the new table is created, so an export that died
    # partway would read as current and never be retried. The seal is what says it finished.
    if reader.schema_version(ARCHIVE_SAMPLES_TABLE) == SCHEMA_VERSION and reader.is_sealed():
        return SweepOutcome("already_current", "current")
    tasks, max_eval_instances = _archive_eval_config(records)
    written = export_lm_eval_samples(results_path, tasks=tasks, max_eval_instances=max_eval_instances).samples
    return SweepOutcome("exported", f"{written} sample(s)")


def selected_archives(prefixes: tuple[str, ...], results_paths: tuple[str, ...]) -> dict[str, ArchiveSweep]:
    """Group records by archive path, over explicit paths and every record under each prefix.

    Grouping is what keeps a sweep correct: several runs can be recorded against one results tree,
    and letting two workers write the same archive concurrently makes one of them compact shards the
    other is still reading.
    """
    selected_paths = {path.rstrip("/") for path in results_paths}
    records_by_path: dict[str, list[EvalRunRecord]] = defaultdict(list)
    for path in selected_paths:
        records_by_path[path] = []
    for prefix in prefixes:
        for record in list_records(prefix):
            results_path = record.results_path.rstrip("/")
            if selected_paths and results_path not in selected_paths:
                continue
            records_by_path[results_path].append(record)
    return {
        path: ArchiveSweep(records=tuple(records), run_ids=tuple(record.run_id for record in records))
        for path, records in records_by_path.items()
    }


def _sweep_archives(
    runs_by_path: Mapping[str, ArchiveSweep],
    workers: int,
    work: Callable[[str, list[EvalRunRecord]], SweepOutcome],
    /,
) -> None:
    """Apply ``work`` once per archive, reporting each outcome and a final tally."""
    tally: Counter[str] = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(work, path, list(sweep.records)): path for path, sweep in runs_by_path.items()}
        for future in as_completed(futures):
            path = futures[future]
            # A path named directly has no record to take a run id from; the tree names it well enough.
            runs = " ".join(sorted(runs_by_path[path].run_ids)) or path.rstrip("/").rsplit("/", 2)[-2]
            try:
                outcome = future.result()
            except Exception as exc:
                tally["failed"] += 1
                # One unreadable archive must not abandon the rest of a fleet-wide sweep; the tally
                # and the non-zero exit below are what surface it.
                logger.exception("sweep failed for %s", path)
                click.echo(f"{runs}  FAILED {type(exc).__name__}: {exc}  {path}")
                continue
            tally[outcome.category] += 1
            click.echo(f"{runs}  {outcome.detail}  {path}")
    click.echo(json.dumps(tally, sort_keys=True))
    if tally["failed"]:
        raise SystemExit(1)


@cli.command("rebuild-samples")
@click.argument("results_paths", nargs=-1)
@click.option(
    "--prefix",
    "prefixes",
    multiple=True,
    help=f"Object-store prefix(es) to scan for records; repeatable. Defaults to {DEFAULT_SCAN_PREFIXES}.",
)
@click.option(
    "--workers",
    default=_DEFAULT_SWEEP_WORKERS,
    show_default=True,
    help="Archives to rebuild concurrently. Each holds one run's sample file in memory.",
)
def rebuild_samples(results_paths: tuple[str, ...], prefixes: tuple[str, ...], workers: int) -> None:
    """Rebuild sample archives from the sources preserved inside them, ignoring the results tree.

    Use this after a contract change when a run's evaluator-native
    files are no longer beside it, or to force a re-export of an archive ``backfill-samples`` would
    consider current. Runs whose archive predates source preservation are reported and skipped.
    """
    configure_coreweave_s3()
    _sweep_archives(selected_archives(_resolve_prefixes(prefixes, results_paths), results_paths), workers, _rebuild_one)


def _archive_eval_config(records: list[EvalRunRecord]) -> tuple[tuple[EvalTaskRef, ...], int | None]:
    """Task declarations and cap from the newest Evalchemy record for an archive."""
    evalchemy_records = [record for record in records if record.evaluation.evalchemy is not None]
    if not evalchemy_records:
        return (), None
    record = max(evalchemy_records, key=lambda candidate: candidate.created_at or "")
    evalchemy = record.evaluation.evalchemy
    if evalchemy is None:
        raise ValueError(f"record {record.run_id} has no Evalchemy configuration")
    return record.evaluation.tasks, evalchemy.max_eval_instances


def _rebuild_one(results_path: str, records: list[EvalRunRecord]) -> SweepOutcome:
    """Rebuild one archive from its preserved sources, or report that it has none."""
    if not preserved_sample_sources(results_path):
        return SweepOutcome("no_sources", "no preserved sources")
    tasks, _max_eval_instances = _archive_eval_config(records)
    written = rebuild_lm_eval_samples(results_path, tasks=tasks)
    return SweepOutcome("rebuilt", f"{written} sample(s)")


@cli.command("name-pass-at-k")
@click.argument("results_paths", nargs=-1)
@click.option(
    "--prefix",
    "prefixes",
    multiple=True,
    help=f"Object-store prefix(es) to scan for records; repeatable. Defaults to {DEFAULT_SCAN_PREFIXES}.",
)
@click.option("--workers", default=_DEFAULT_SWEEP_WORKERS, show_default=True, help="Archives to visit concurrently.")
@click.option("--dry-run", is_flag=True, help="Report the archives that would change without writing them.")
def name_pass_at_k(results_paths: tuple[str, ...], prefixes: tuple[str, ...], workers: int, dry_run: bool) -> None:
    """Rewrite each stored ``any_trial_of`` metric as a ``pass_at_k`` trial aggregation.

    Runs of the ``marin-2026-11-30`` eval policy stored ARC-AGI-2's ``pass_at_2`` that way. The rewritten
    protocol validates, so the run's scores are recomputed from its stored attempts on the next read. Rewrite
    only finished runs: a resumed run must match its stored descriptor.
    """
    configure_coreweave_s3()
    targets = selected_archives(_resolve_prefixes(prefixes, results_paths), results_paths)
    _sweep_archives(targets, workers, partial(_name_pass_at_k_one, dry_run=dry_run))


def _pass_at_k_named(run: dict) -> dict | None:
    """Return a run descriptor with its ``any_trial_of`` metrics written as pass@k, or None if it has none."""
    datasets = [
        {
            **entry,
            "protocol": {
                **entry["protocol"],
                "metrics": [_named(metric, entry["protocol"]) for metric in entry["protocol"]["metrics"]],
            },
        }
        for entry in run["datasets"]
    ]
    return {**run, "datasets": datasets} if datasets != run["datasets"] else None


def _named(metric: dict, protocol: dict) -> dict:
    if "any_trial_of" not in metric:
        return metric
    named = {key: value for key, value in metric.items() if key != "any_trial_of"}
    return {
        **named,
        "trial_aggregation": TrialAggregation.PASS_AT_K.value,
        "of": metric["any_trial_of"],
        "k": protocol["trials"]["count"],
    }


def _name_pass_at_k_one(results_path: str, _records: list[EvalRunRecord], *, dry_run: bool) -> SweepOutcome:
    stored = ReadView(results_path).read_blob(RUN_OBJECT)
    if stored is None:
        return SweepOutcome("no_run_descriptor", "no run descriptor")
    run = _pass_at_k_named(json.loads(stored))
    if run is None:
        return SweepOutcome("already_current", "current")
    if dry_run:
        return SweepOutcome("would_rewrite", "would rewrite")
    with DataStore.open(results_path) as store, store.transaction(message="Name pass@k metrics") as transaction:
        transaction.write_object(RUN_OBJECT, json.dumps(run, allow_nan=False).encode())
    return SweepOutcome("rewritten", "rewritten")


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
