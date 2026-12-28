# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Census a source's frozen tasks into an Atlas language-facet receipt.

The census reads the curation export's normalized shards — ``task_id``,
``task_json``, ``raw_json``, ``tags``, ``labels`` and ``admission`` — and derives
each admitted task's target language from the evidence the task itself carries.
Run it in the source's storage region next to the export it measures, and write
the receipt under the catalog root so publication publishes the facets.
"""

import hashlib
import json
from collections.abc import Iterable, Iterator
from typing import Any

import click
import pyarrow.compute as pc
import pyarrow.parquet as pq
from finestore.rl.curation import LanguageFacetReceipt, LanguageRole
from finestore.rl.language_facets import UpstreamLanguageIndex, build_language_receipt
from rigging.filesystem.storage_path import StoragePath

CENSUS_COLUMNS = ("task_id", "task_json", "raw_json", "tags", "labels", "admission")
ADMITTED = "admitted"
RECEIPTS = "language_receipts"
"""The catalog-root prefix publication reads receipts from."""


def parquet_shards(root: str) -> list[str]:
    """The parquet shards under a published export root, or the single file given."""
    if root.endswith(".parquet"):
        return [root]
    return sorted(str(shard) for shard in (StoragePath(root) / "*.parquet").glob())


def admitted_rows(paths: Iterable[str]) -> Iterator[dict[str, Any]]:
    """Stream the export rows a source retained, with the columns the census reads."""
    for path in paths:
        with StoragePath(path).open("rb") as handle:
            parquet = pq.ParquetFile(handle)
            columns = [name for name in CENSUS_COLUMNS if name in parquet.schema_arrow.names]
            table = parquet.read(columns=columns)
        if "admission" in table.column_names:
            table = table.filter(pc.equal(table["admission"], ADMITTED))
        yield from table.to_pylist()


def census(
    paths: Iterable[str],
    roles: Iterable[LanguageRole],
    *,
    source_id: str,
    upstream: UpstreamLanguageIndex | None = None,
    task_digest: str | None = None,
) -> LanguageFacetReceipt:
    """Census a published export into one receipt covering each requested role.

    Without a caller-supplied digest the receipt records the digest of the rows
    it measured: the census measures only admitted rows, so the same export
    always produces the same digest and a shard rewritten in place does not.
    """
    requested = list(roles)
    shards = list(paths)
    measured = [(role, row) for row in admitted_rows(shards) for role in requested]
    return build_language_receipt(
        measured,
        source_id=source_id,
        upstream=upstream,
        task_digest=task_digest or export_digest(measured),
    )


def export_digest(rows: Iterable[tuple[LanguageRole, dict[str, Any]]]) -> str:
    """The digest of the rows a receipt measured, each under the role it was measured in.

    The digest names the measured population rather than the paths it was read
    from, so replacing a shard in place with the same path and a different row
    set changes it.
    """
    digest = hashlib.sha256()
    for role, row in rows:
        digest.update(role.value.encode("utf-8"))
        digest.update(b"\0")
        digest.update(json.dumps(row, sort_keys=True, default=str).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def upstream_index(paths: Iterable[str]) -> UpstreamLanguageIndex:
    """Index another release's tasks by stable identity, for repacks that retain no patch."""
    return UpstreamLanguageIndex.from_rows(admitted_rows(paths))


def receipt_path(root: str, source_id: str) -> str:
    """The catalog-root path publication reads a source's receipt from."""
    return str(StoragePath(root) / RECEIPTS / (source_id.replace("/", "_") + ".json"))


def write_language_receipt(receipt: LanguageFacetReceipt, root: str) -> str:
    """Publish a receipt under a catalog root, where the release build picks it up."""
    path = receipt_path(root, receipt.source_id)
    StoragePath(path).write_bytes((receipt.model_dump_json(indent=2) + "\n").encode())
    return path


def published_language_receipts(root: str) -> dict[str, LanguageFacetReceipt]:
    """Read every receipt under a catalog root, keyed by the source each measures."""
    receipts: dict[str, LanguageFacetReceipt] = {}
    for path in sorted(str(item) for item in (StoragePath(root) / RECEIPTS / "*.json").glob()):
        receipt = LanguageFacetReceipt.model_validate_json(StoragePath(path).read_text())
        receipts[receipt.source_id] = receipt
    return receipts


@click.command(help=__doc__)
@click.option("--normalized", "normalized", multiple=True, required=True, help="Frozen export root or shard.")
@click.option("--source-id", "source_id", required=True, help="The catalog source this census measures.")
@click.option("--role", "role", multiple=True, required=True, type=click.Choice([role.value for role in LanguageRole]))
@click.option(
    "--upstream-normalized",
    "upstream_normalized",
    multiple=True,
    help="Pinned upstream export whose census resolves a repack's language.",
)
@click.option("--task-digest", "task_digest", default=None, help="Digest of the export the census measured.")
@click.option(
    "--catalog-root",
    "catalog_root",
    default=None,
    help="Publish the receipt under this catalog root; otherwise print it.",
)
def main(
    normalized: tuple[str, ...],
    source_id: str,
    role: tuple[str, ...],
    upstream_normalized: tuple[str, ...],
    task_digest: str | None,
    catalog_root: str | None,
) -> None:
    receipt = census(
        (shard for root in normalized for shard in parquet_shards(root)),
        [LanguageRole(value) for value in role],
        source_id=source_id,
        upstream=upstream_index(shard for root in upstream_normalized for shard in parquet_shards(root)) or None,
        task_digest=task_digest,
    )
    if catalog_root is None:
        click.echo(json.dumps(receipt.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        click.echo(write_language_receipt(receipt, catalog_root))


if __name__ == "__main__":
    main()
