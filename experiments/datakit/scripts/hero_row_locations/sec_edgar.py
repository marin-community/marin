# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project SEC EDGAR coordinates in verified original Parquet row order."""

from collections.abc import Callable, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa

from experiments.datakit.scripts.hero_row_locations import original_rows
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import download, require
from experiments.datakit.scripts.metadata_cluster_reconstruction import _recipe
from experiments.datakit.store.provider_reconstruction import provider_normalizer

ROWS_PER_BATCH = 8


def parquet_coordinates(
    path: Path, index: int, replay: Callable[[list[dict]], Iterator[dict]], *, id_field: str, text_field: str
) -> tuple[pa.Table, int]:
    """Use the historical DuckDB reader and preserve offsets for filtered rows."""
    import duckdb  # noqa: PLC0415  # optional datakit dependency for the SEC reader

    require((id_field, text_field) == ("id", "content"), "SEC EDGAR's historical normalization has changed")
    coordinates = []
    raw_rows = 0
    with duckdb.connect(config={"threads": 1, "preserve_insertion_order": True}) as connection:
        source = connection.read_parquet(str(path))
        columns = [name for name in (id_field, text_field) if name in source.columns]
        require(text_field in columns, "Original SEC EDGAR file has no filing content column")
        with source.project(", ".join(columns)).to_arrow_reader(ROWS_PER_BATCH) as reader:
            for batch in reader:
                for offset, row in enumerate(batch.to_pylist(), start=raw_rows):
                    documents = list(replay([row]))
                    require(len(documents) <= 1, "SEC EDGAR replay emitted multiple documents for one row")
                    if documents:
                        coordinates.append((bytes.fromhex(documents[0]["id"]), index, offset))
                raw_rows += batch.num_rows
    table = (
        pa.Table.from_arrays(list(zip(*coordinates, strict=True)), schema=original_rows.PROVIDER_SCHEMA)
        if coordinates
        else pa.Table.from_batches([], schema=original_rows.PROVIDER_SCHEMA)
    )
    return table, raw_rows


def project_original(plan: dict, file: dict) -> tuple[pa.Table, int, int]:
    """Check the immutable original SHA-256 before reading any physical coordinates."""
    recipe = _recipe(plan["recipe"])
    size = file["original_pin"]["size"]
    with TemporaryDirectory(prefix="hero-sec-edgar-") as work:
        path = Path(work) / "original.parquet"
        download(file["uri"], path, size, file["original_pin"]["sha256"], file["max_bytes"])
        projected, rows = parquet_coordinates(
            path, file["index"], provider_normalizer(recipe), id_field=recipe.id_field, text_field=recipe.text_field
        )
    return projected, size, rows
