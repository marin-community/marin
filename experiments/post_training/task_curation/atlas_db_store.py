# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Atlas lifecycle store. Import legacy metadata only into an explicitly chosen database."""

import argparse
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from finestore.rl.lifecycle import LifecycleRow
from marina.db import DatabaseSpec, UrlDatabase, database_from_env, engine_for
from sqlalchemy import JSON, Boolean, Column, Connection, DateTime, MetaData, Table, Text, or_, select, text
from sqlalchemy.dialects.postgresql import JSONB, insert
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.atlas_db_models import SourceRegistryRow, StageReceiptRow
from experiments.post_training.task_curation.atlas_legacy_import import legacy_inventory

DATASETS_ROOT = Path(__file__).with_name("datasets")
LEGACY_BASELINE_PIN = canonical_sha256({"legacy-baseline": "v1"})

SCHEMA = MetaData()
JSON_TYPE = JSON().with_variant(JSONB(), "postgresql")
SOURCE_REGISTRY = Table(
    "atlas_source_registry",
    SCHEMA,
    Column("source_id", Text, primary_key=True),
    Column("display_name", Text, nullable=False),
    *(Column(name, Text) for name in ("upstream_repo", "upstream_revision", "converter_module", "intended_use")),
    Column("status", Text, nullable=False),
    Column("stage", Text),
    Column("owner", Text),
    Column("data_restriction", Text, nullable=False),
    Column("content_withheld", Boolean, nullable=False),
    *(
        Column(name, JSON_TYPE, nullable=False)
        for name in ("method_tags", "exclusion_claims", "pending_claims", "consumer_findings")
    ),
    Column("replacement_source_id", Text),
    Column("notes", Text, nullable=False),
    Column("metadata", JSON_TYPE, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)
STAGE_RECEIPTS = Table(
    "atlas_stage_receipts",
    SCHEMA,
    *(Column(name, Text, primary_key=True) for name in ("source_id", "pin_sha256", "stage", "impl_version")),
    Column("receipt_sha256", Text, nullable=False),
    Column("receipt_uri", Text, nullable=False),
    Column("passed", Boolean, nullable=False),
    Column("payload", JSON_TYPE, nullable=False),
    Column("recorded_at", DateTime(timezone=True), nullable=False),
)


def _without_timestamp(row: dict, column: str) -> dict:
    return {key: value for key, value in row.items() if key != column}


class AtlasDbStore:
    """Use a caller-owned connection so lifecycle changes and receipts commit together."""

    def __init__(self, connection: Connection):
        self.connection = connection

    def upsert_source(self, source: SourceRegistryRow) -> None:
        if source.status not in ("Available", "Pending", "Excluded", "Deprecated"):
            raise ValueError(f"Invalid lifecycle status for {source.source_id}: {source.status}")
        values = {**asdict(source), "updated_at": datetime.now(UTC)}
        statement = insert(SOURCE_REGISTRY).values(**values)
        self.connection.execute(
            statement.on_conflict_do_update(
                index_elements=["source_id"],
                set_={key: statement.excluded[key] for key in values if key != "source_id"},
                where=or_(
                    *(
                        SOURCE_REGISTRY.c[key].is_distinct_from(statement.excluded[key])
                        for key in values
                        if key not in ("source_id", "updated_at")
                    )
                ),
            )
        )

    def source(self, source_id: str, *, lock: bool = False) -> SourceRegistryRow | None:
        query = select(SOURCE_REGISTRY).where(SOURCE_REGISTRY.c.source_id == source_id)
        if lock:
            acquired = self.connection.execute(
                text("SELECT pg_try_advisory_xact_lock(hashtextextended(:source_id, 0))"), {"source_id": source_id}
            ).scalar_one()
            if not acquired:
                raise ValueError(f"Concurrent Atlas lifecycle update: {source_id}")
            query = query.with_for_update(nowait=True)
        row = self.connection.execute(query).mappings().one_or_none()
        return SourceRegistryRow(**_without_timestamp(dict(row), "updated_at")) if row else None

    def sources(self) -> list[SourceRegistryRow]:
        return [
            SourceRegistryRow(**_without_timestamp(dict(row), "updated_at"))
            for row in self.connection.execute(select(SOURCE_REGISTRY).order_by(SOURCE_REGISTRY.c.source_id)).mappings()
        ]

    def declarations(self) -> dict[str, dict]:
        return {row.source_id: row.declaration() for row in self.sources()}

    def record_receipt(self, receipt: StageReceiptRow) -> None:
        """Retry identical writes; refuse replacement of evidence under the same key."""
        statement = insert(STAGE_RECEIPTS).values(**asdict(receipt), recorded_at=datetime.now(UTC))
        self.connection.execute(statement.on_conflict_do_nothing())
        stored = self.receipt(receipt.source_id, receipt.pin_sha256, receipt.stage, receipt.impl_version)
        if stored != receipt:
            raise ValueError(f"Conflicting receipt for {receipt.source_id}/{receipt.stage}/{receipt.impl_version}")

    def upsert_receipt(self, receipt: StageReceiptRow) -> None:
        """Replace a stage's current measurement when its input identity changes."""
        previous = self.receipt(receipt.source_id, receipt.pin_sha256, receipt.stage, receipt.impl_version)
        if previous == receipt:
            return
        if previous is not None and previous.payload.get("receipt", {}).get("inputs") is not None:
            if previous.payload["receipt"]["inputs"] == receipt.payload.get("receipt", {}).get("inputs"):
                self.record_receipt(receipt)
                return
        statement = insert(STAGE_RECEIPTS).values(**asdict(receipt), recorded_at=datetime.now(UTC))
        self.connection.execute(
            statement.on_conflict_do_update(
                index_elements=["source_id", "pin_sha256", "stage", "impl_version"],
                set_={
                    column.name: statement.excluded[column.name]
                    for column in STAGE_RECEIPTS.columns
                    if not column.primary_key
                },
            )
        )

    def receipt(self, source_id: str, pin_sha256: str, stage: str, impl_version: str) -> StageReceiptRow | None:
        query = select(STAGE_RECEIPTS).where(
            STAGE_RECEIPTS.c.source_id == source_id,
            STAGE_RECEIPTS.c.pin_sha256 == pin_sha256,
            STAGE_RECEIPTS.c.stage == stage,
            STAGE_RECEIPTS.c.impl_version == impl_version,
        )
        row = self.connection.execute(query).mappings().one_or_none()
        return StageReceiptRow(**_without_timestamp(dict(row), "recorded_at")) if row else None

    def receipts(self) -> list[StageReceiptRow]:
        return [
            StageReceiptRow(**_without_timestamp(dict(row), "recorded_at"))
            for row in self.connection.execute(select(STAGE_RECEIPTS)).mappings()
        ]


@contextmanager
def atlas_store(database: DatabaseSpec, schema: str) -> Iterator[AtlasDbStore]:
    """Open the Atlas Marina schema without running migrations or selecting a release."""
    engine = engine_for(database, schema)
    try:
        with engine.begin() as connection:
            yield AtlasDbStore(connection)
    finally:
        engine.dispose()


@contextmanager
def configured_atlas_store() -> Iterator[AtlasDbStore]:
    """Require an explicitly configured Marina database; never select production by default."""
    database = database_from_env(os.environ)
    if database is None:
        raise ValueError("Atlas ingest requires MARINA_DATABASE_URL or explicit Cloud SQL configuration")
    schema = os.environ["ATLAS_DATABASE_SCHEMA"]
    with atlas_store(database, schema) as store:
        yield store


def cut_release_load(store: AtlasDbStore, load_id: str, snapshot_id: str) -> None:
    """Cut an unselected load atomically, preserving registry rows and passing evidence.

    One statement takes one MVCC snapshot across both mutable input tables. Existing
    load IDs refuse, including sealed publications; selection remains a separate operation.
    """
    statement = """
    WITH sources AS MATERIALIZED (SELECT * FROM atlas_source_registry),
    receipts AS MATERIALIZED (
        SELECT DISTINCT ON (r.source_id, r.pin_sha256, r.stage) r.* FROM atlas_stage_receipts r
        JOIN sources s USING (source_id)
        WHERE r.passed AND (r.pin_sha256=s.metadata->>'receipt_pin_sha256' OR
            r.payload->'population_pin'=jsonb_build_object(
                'dataset_id',s.upstream_repo,'dataset_revision',s.upstream_revision))
        ORDER BY r.source_id, r.pin_sha256, r.stage, r.recorded_at DESC, r.impl_version DESC
    ), load AS (
        INSERT INTO atlas_loads (load_id, catalog_root, snapshot_id, created_at,
            source_registry_snapshot, stage_receipts_snapshot)
        VALUES (:load_id, 'atlas-db://source-registry', :snapshot_id, now(),
            COALESCE((SELECT jsonb_agg(to_jsonb(s) ORDER BY s.source_id) FROM sources s),'[]'::jsonb),
            COALESCE((SELECT jsonb_agg(to_jsonb(r) ORDER BY r.source_id,r.pin_sha256,r.stage)
                FROM receipts r),'[]'::jsonb)) RETURNING load_id
    )
    INSERT INTO atlas_source_lifecycle (load_id, id, status, stage, record)
    SELECT load.load_id, s.source_id, s.status, CASE WHEN s.status='Pending' THEN s.stage END,
        jsonb_build_object('display_name',s.display_name,'owner',s.owner,
            'exclusion_claims',s.exclusion_claims,'pending_claims',s.pending_claims,
            'consumer_findings',s.consumer_findings,'intended_use',s.intended_use,
            'data_restriction',s.data_restriction,'content_withheld',s.content_withheld,
            'method_tags',s.method_tags,'replacement_source_id',s.replacement_source_id,'notes',s.notes)
    FROM sources s CROSS JOIN load
    RETURNING id,status,stage,record
    """
    with store.connection.begin_nested():
        rows = store.connection.execute(text(statement), {"load_id": load_id, "snapshot_id": snapshot_id}).mappings()
        for row in rows:
            LifecycleRow.model_validate(
                {**row["record"], "id": row["id"], "status": row["status"], "stage": row["stage"]}
            )


def import_legacy_truth_stores(
    store: AtlasDbStore, datasets_root: Path, *, lifecycle_snapshot: dict | None = None
) -> dict[str, int]:
    """Import verified legacy metadata in one savepoint, with no object-store payload reads."""
    baseline = store.receipt("legacy:lifecycle-baseline", LEGACY_BASELINE_PIN, "legacy-baseline", "v1")
    if lifecycle_snapshot is None:
        if baseline is None:
            raise ValueError("First import requires an explicit lifecycle_snapshot with sources and provenance")
        lifecycle_snapshot = baseline.payload
    if not lifecycle_snapshot.get("provenance") or not lifecycle_snapshot.get("sources"):
        raise ValueError("Lifecycle snapshot must contain nonempty sources and provenance")
    inventory = legacy_inventory(datasets_root, lifecycle_snapshot["sources"])
    with store.connection.begin_nested():
        store.record_receipt(
            StageReceiptRow(
                source_id="legacy:lifecycle-baseline",
                pin_sha256=LEGACY_BASELINE_PIN,
                stage="legacy-baseline",
                impl_version="v1",
                receipt_sha256=canonical_sha256(lifecycle_snapshot),
                receipt_uri="atlas-db://legacy-baseline",
                passed=False,
                payload=lifecycle_snapshot,
            )
        )
        for source in inventory.sources:
            existing = store.source(source.source_id, lock=True)
            if existing is not None and existing != source:
                raise ValueError(f"Import would overwrite changed DB lifecycle: {source.source_id}")
            store.upsert_source(source)
        for receipt in inventory.receipts:
            store.record_receipt(receipt)
    return inventory.counts()


def verify_parity(store: AtlasDbStore, datasets_root: Path) -> dict[str, int]:
    """Compare every source field, resolved legacy row, exact document bytes and digest."""
    baseline = store.receipt("legacy:lifecycle-baseline", LEGACY_BASELINE_PIN, "legacy-baseline", "v1")
    if baseline is None:
        raise ValueError("No imported lifecycle baseline to verify")
    inventory = legacy_inventory(datasets_root, baseline.payload["sources"])
    expected_sources = {row.source_id: row for row in inventory.sources}
    actual_sources = {row.source_id: row for row in store.sources()}
    expected_receipts = {(row.source_id, row.pin_sha256, row.stage, row.impl_version): row for row in inventory.receipts}
    actual_receipts = {
        (row.source_id, row.pin_sha256, row.stage, row.impl_version): row
        for row in store.receipts()
        if row.stage != "legacy-baseline"
    }
    if actual_sources != expected_sources or actual_receipts != expected_receipts:
        raise ValueError("Legacy parity failed: source fields, receipt payloads, digests or row counts differ")
    return inventory.counts()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("import", "verify-parity"))
    parser.add_argument("--database-url", required=True, help="Explicit local/test or reviewed cutover Postgres URL")
    parser.add_argument("--database-schema", required=True, help="Explicit Atlas schema, e.g. a local test schema")
    parser.add_argument("--lifecycle-snapshot", type=Path, help="Required on first import: sources map and provenance")
    parser.add_argument("--datasets-root", type=Path, default=DATASETS_ROOT)
    args = parser.parse_args()
    with atlas_store(UrlDatabase(args.database_url), args.database_schema) as store:
        if args.command == "import":
            snapshot = json.loads(args.lifecycle_snapshot.read_text()) if args.lifecycle_snapshot else None
            result = import_legacy_truth_stores(store, args.datasets_root, lifecycle_snapshot=snapshot)
        else:
            result = verify_parity(store, args.datasets_root)
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
