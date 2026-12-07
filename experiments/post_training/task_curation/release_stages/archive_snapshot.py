# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Upload a complete Atlas release snapshot to a content-addressed S3 key."""

import argparse
import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from marina.applets import applet_schema
from pydantic import BaseModel, ConfigDict
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.filesystem.transfer import copy

from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef


class AtlasSnapshot(BaseModel):
    """Reference to the exact archived app schema and its selected load pair."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    applet_id: UUID
    catalog_load_id: str
    curriculum_load_id: str
    archive: ArtifactRef


def dump_table_rows(archive: Path, schema: str, tables: tuple[str, ...]) -> dict[str, list[dict[str, str]]]:
    """Return metadata rows keyed by table, with values in PostgreSQL COPY text format.

    Values retain COPY escapes, including the `\\N` marker for SQL NULL.
    """
    command = ["pg_restore", "--data-only", "--file=-", f"--schema={schema}"]
    rows = subprocess.run(
        [*command, *(f"--table={table}" for table in tables), str(archive)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    output = {}
    for index, line in enumerate(rows):
        if line.startswith(f"COPY {schema}."):
            table, _, header = line.removeprefix(f"COPY {schema}.").partition(" (")
            columns = header.removesuffix(") FROM stdin;").split(", ")
            records = rows[index + 1 : rows.index(r"\.", index + 1)]
            output[table] = [dict(zip(columns, row.split("\t"), strict=True)) for row in records]
    return output


def _verify_selection(archive: Path, schema: str, catalog_load_id: str, curriculum_load_id: str) -> None:
    selectors = {"atlas_current": catalog_load_id, "curriculum_current": curriculum_load_id}
    rows = dump_table_rows(archive, schema, tuple(selectors))
    selected = {
        table: next((row["load_id"] for row in records if row["name"] == "latest"), None)
        for table, records in rows.items()
    }
    if selected != selectors:
        raise ValueError(f"Atlas snapshot selected {selected}, expected {selectors}")


def archive_snapshot(
    applet_id: UUID, catalog_load_id: str, curriculum_load_id: str, root: str, work_dir: Path
) -> AtlasSnapshot:
    """Archive one consistent PostgreSQL view using the caller's libpq connection."""
    if not root.startswith("s3://"):
        raise ValueError("Atlas release snapshots must be uploaded to S3")
    schema = applet_schema(applet_id)
    with TemporaryDirectory(prefix="atlas-snapshot-", dir=work_dir) as temporary:
        path = Path(temporary) / "atlas.dump"
        subprocess.run(
            ["pg_dump", "--format=custom", "--no-owner", "--no-acl", f"--schema={schema}", f"--file={path}"],
            check=True,
        )
        _verify_selection(path, schema, catalog_load_id, curriculum_load_id)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        uri = prefix_join(root, f"{digest}.dump")
        copy(str(path), uri, no_clobber=True)
        with StoragePath(uri).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Atlas snapshot upload does not match its object name: {uri}")
    return AtlasSnapshot(
        applet_id=applet_id,
        catalog_load_id=catalog_load_id,
        curriculum_load_id=curriculum_load_id,
        archive=ArtifactRef(uri=uri, sha256=digest),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-id", type=UUID, required=True)
    parser.add_argument("--catalog-load-id", required=True)
    parser.add_argument("--curriculum-load-id", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--work-dir", type=Path, required=True, help="Existing local directory for the transient dump")
    args = parser.parse_args()
    ref = archive_snapshot(args.app_id, args.catalog_load_id, args.curriculum_load_id, args.output_root, args.work_dir)
    print(ref.model_dump_json())


if __name__ == "__main__":
    main()
