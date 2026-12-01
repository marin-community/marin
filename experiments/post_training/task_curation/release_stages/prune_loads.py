# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Plan Atlas load retention or prune explicitly named loads backed up to S3."""

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from marina.applets import applet_schema
from rigging.filesystem.transfer import copy

from experiments.post_training.task_curation.release_stages.archive_snapshot import AtlasSnapshot, dump_table_rows
from infra.marina.apps.rl_data_catalog.migrations.m0004_load_retention import CATALOG_PAYLOAD, CURRICULUM_PAYLOAD


@dataclass(frozen=True)
class Load:
    kind: str
    load_id: str


def _verify_archive(snapshot: AtlasSnapshot, loads: list[Load], work_dir: Path) -> None:
    if not snapshot.archive.uri.startswith("s3://"):
        raise ValueError("Atlas retention requires an S3 archive")
    schema = applet_schema(snapshot.applet_id)
    with TemporaryDirectory(prefix="atlas-retention-", dir=work_dir) as temporary:
        dump = Path(temporary) / "atlas.dump"
        copy(snapshot.archive.uri, str(dump))
        with dump.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != snapshot.archive.sha256:
                raise ValueError("Atlas archive bytes differ from the reference")
        _require_archived_payloads(dump, schema, loads)


def _require_archived_payloads(dump: Path, schema: str, loads: list[Load]) -> None:
    entries = subprocess.run(
        ["pg_restore", "--list", str(dump)], check=True, capture_output=True, text=True
    ).stdout.splitlines()
    prefix = f" TABLE DATA {schema} "
    tables = {line.split(prefix, 1)[1].split()[0] for line in entries if prefix in line}
    payload = {"catalog": CATALOG_PAYLOAD, "curriculum": CURRICULUM_PAYLOAD}
    required = {table for load in loads for table in payload[load.kind]}
    if missing_tables := required - tables:
        raise ValueError(f"Atlas archive omits payload tables: {', '.join(sorted(missing_tables))}")
    rows = dump_table_rows(dump, schema, ("atlas_load_seals",))
    archived = {
        Load(row["kind"], row["load_id"])
        for row in rows.get("atlas_load_seals", [])
        if row["sealed"] == "t" and row.get("pruned") == "f"
    }
    if missing := set(loads) - archived:
        names = ", ".join(sorted(f"{load.kind} {load.load_id}" for load in missing))
        raise ValueError(f"Atlas archive does not contain sealed online payloads for {names}")


def _retention_query(applet_id: UUID, loads: list[Load], before: date | None, archive: AtlasSnapshot | None) -> str:
    # psql quotes values and the schema identifier on interpolation. libpq supplies the connection.
    action = "atlas_retention_status(kind, load_id)"
    if archive is not None:
        action = "atlas_prune_load(kind, load_id, :'archive'::jsonb)"
    script = f"""
    BEGIN;
    SET LOCAL lock_timeout = '5s';
    SET LOCAL search_path TO :"schema";
    WITH targets AS (
        SELECT * FROM jsonb_to_recordset(:'loads'::jsonb) AS load(kind TEXT, load_id TEXT)
        UNION
        SELECT 'catalog', load_id FROM atlas_loads WHERE loaded_at < NULLIF(:'before', '')::date
        UNION
        SELECT 'curriculum', load_id FROM curriculum_loads WHERE loaded_at < NULLIF(:'before', '')::date
    )
    SELECT COALESCE(json_agg(result ORDER BY kind, load_id), '[]')
    FROM (SELECT kind, load_id, {action} AS status FROM targets) result;
    COMMIT;
    """
    return subprocess.run(
        [
            "psql",
            "--no-psqlrc",
            "--quiet",
            "--tuples-only",
            "--no-align",
            "--set=ON_ERROR_STOP=1",
            f"--set=schema={applet_schema(applet_id)}",
            f"--set=loads={json.dumps([asdict(load) for load in loads])}",
            f"--set=before={before or ''}",
            f"--set=archive={archive.model_dump_json() if archive else '{}'}",
        ],
        input=script,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    ).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-id", type=UUID, required=True)
    parser.add_argument("--catalog-load-id", action="append", default=[])
    parser.add_argument("--curriculum-load-id", action="append", default=[])
    parser.add_argument("--before", type=date.fromisoformat, help="List loads imported before this date")
    parser.add_argument("--archive-ref", type=Path, help="The JSON emitted by archive_snapshot")
    parser.add_argument("--work-dir", type=Path, help="Existing directory with room for the downloaded archive")
    parser.add_argument("--apply", action="store_true", help="Delete payloads for the explicitly named loads")
    args = parser.parse_args()
    loads = [Load("catalog", load) for load in args.catalog_load_id] + [
        Load("curriculum", load) for load in args.curriculum_load_id
    ]
    if not loads and args.before is None:
        parser.error("name loads or use --before to plan retention")
    archive = None
    if args.apply:
        if args.before is not None or args.archive_ref is None or args.work_dir is None:
            parser.error("--apply requires explicit load IDs, --archive-ref and --work-dir")
        archive = AtlasSnapshot.model_validate_json(args.archive_ref.read_bytes())
        if archive.applet_id != args.app_id:
            parser.error("the archive belongs to a different app")
        _verify_archive(archive, loads, args.work_dir)
    print(_retention_query(args.app_id, loads, args.before, archive))


if __name__ == "__main__":
    main()
