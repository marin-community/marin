# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Census a source's frozen tasks into an Atlas language-facet receipt.

The census reads the curation export's normalized shards — ``task_id``,
``task_json``, ``raw_json``, ``tags``, ``labels`` and ``admission`` — and derives
each admitted task's target language from the evidence the task itself carries.
Run it in the source's storage region next to the export it measures.
"""

import json
from collections.abc import Iterable, Iterator
from typing import Any

import click
import pyarrow.compute as pc
import pyarrow.parquet as pq
from finestore.rl.curation import LanguageFacetReceipt, LanguageRole, SourceDeclaration
from finestore.rl.language_facets import UpstreamLanguageIndex, build_language_receipt
from rigging.filesystem.storage_path import StoragePath

CENSUS_COLUMNS = ("task_id", "task_json", "raw_json", "tags", "labels", "admission")
ADMITTED = "admitted"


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
    role: LanguageRole,
    *,
    upstream: UpstreamLanguageIndex | None = None,
    task_digest: str | None = None,
) -> LanguageFacetReceipt:
    """Census a published export into one receipt for the given role."""
    return build_language_receipt(
        [(role, row) for row in admitted_rows(paths)], upstream=upstream, task_digest=task_digest
    )


def upstream_index(paths: Iterable[str], *, role: LanguageRole = LanguageRole.TRAIN) -> UpstreamLanguageIndex:
    """Index another release's tasks by stable identity, for repacks that retain no patch."""
    return UpstreamLanguageIndex.from_rows(admitted_rows(paths))


def census_repack(
    normalized: Iterable[str], upstream_normalized: Iterable[str], role: LanguageRole
) -> LanguageFacetReceipt:
    """Census a repack, resolving the rows that retain no patch through the upstream release."""
    return census(normalized, role, upstream=upstream_index(upstream_normalized))


def attach_language_facets(declaration: SourceDeclaration, receipt: LanguageFacetReceipt) -> SourceDeclaration:
    """Publish a source's census on its declaration; the API projects the facets."""
    return declaration.model_copy(update={"language_facets": receipt})


@click.command(help=__doc__)
@click.option("--normalized", "normalized", multiple=True, required=True, help="Frozen export root or shard.")
@click.option("--role", "role", type=click.Choice([role.value for role in LanguageRole]), required=True)
@click.option(
    "--upstream-normalized",
    "upstream_normalized",
    multiple=True,
    help="Pinned upstream export whose census resolves a repack's language.",
)
@click.option("--task-digest", "task_digest", default=None, help="Digest of the export the census measured.")
@click.option("--output", "output", default=None, help="Write the receipt JSON here instead of stdout.")
def main(
    normalized: tuple[str, ...],
    role: str,
    upstream_normalized: tuple[str, ...],
    task_digest: str | None,
    output: str | None,
) -> None:
    receipt = census(
        (shard for root in normalized for shard in parquet_shards(root)),
        LanguageRole(role),
        upstream=upstream_index(shard for root in upstream_normalized for shard in parquet_shards(root)) or None,
        task_digest=task_digest,
    )
    payload = json.dumps(receipt.model_dump(mode="json"), indent=2, sort_keys=True)
    if output is None:
        click.echo(payload)
    else:
        StoragePath(output).write_bytes((payload + "\n").encode())


if __name__ == "__main__":
    main()
