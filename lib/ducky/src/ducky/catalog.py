# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pre-baked catalog: named DuckDB views over common Marin data sources, plus
click-to-fill example queries for the dashboard.

The views cover the datakit normalized parquet datasets, rooted at a configurable
object-store prefix (``DuckyConfig.datakit_root``) and laid out as
``<root>/<name>_<hash8>/outputs/main/*.parquet`` where ``<hash8>`` is an unguessable
recipe hash, so each view globs ``<name>_*``. Only a curated, high-value subset is
pre-baked as views; the rest are reachable via the browse example query.

Views are created eagerly (DuckDB binds a view's schema at ``CREATE`` time), so a
view over an absent or unreachable dataset fails to create — the runner treats that
as best-effort and skips it. The example queries are plain text that reads the root
directly; they are offered whenever at least one view materialized.
"""

from __future__ import annotations

import dataclasses

from ducky.config import DuckyConfig

DATAKIT_SCHEMA = "datakit"

# Curated datakit normalized datasets (view name, step-name path segment, description).
# The step-name path segment is everything between the root and the `_<hash8>` suffix; it
# may contain a slash (a nested family/subset). Chosen for size / general usefulness — the
# full set (~100+) lives in lib/marin/src/marin/datakit/sources.py; browse it via the
# example query rather than baking every one as an eagerly-bound view. Which of these are
# present depends on what's replicated to `datakit_root`; the nemotron_cc_math_v1 subsets are
# in us-east5 today, the rest are canonical in eu-west4. Absent ones are skipped at startup.
_DATAKIT_SOURCES: tuple[tuple[str, str, str], ...] = (
    ("nemotron_cc_math_v1_4plus_mind", "nemotron_cc_math_v1/4plus_mind", "Nemotron-CC math, 4+ MIND high-quality."),
    ("nemotron_cc_math_v1_4plus", "nemotron_cc_math_v1/4plus", "Nemotron-CC math, quality 4+ subset."),
    ("finetranslations", "finetranslations", "Normalized translation corpus (~3.0T tokens)."),
    ("nemotron_cc_v2_high_quality", "nemotron_cc_v2/high_quality", "Nemotron-CC v2 high-quality subset."),
    ("finepdfs", "finepdfs", "FinePDFs normalized text (all languages)."),
    ("institutional_books", "institutional_books", "Institutional Books normalized text."),
    ("cp_peS2o", "cp/peS2o", "Common Pile peS2o (academic papers)."),
)


@dataclasses.dataclass(frozen=True)
class View:
    """A pre-baked DuckDB view over an object-store parquet dataset."""

    schema: str
    name: str
    description: str
    definition_sql: str
    """The ``read_parquet(...)`` relation the view selects from."""

    @property
    def qualified_name(self) -> str:
        """Fully-qualified, safely-quoted identifier, e.g. ``datakit."finepdfs"``."""
        return f"{self.schema}.{_quote_ident(self.name)}"


@dataclasses.dataclass(frozen=True)
class ExampleQuery:
    """A ready-to-run SQL snippet the dashboard offers as a click-to-fill starter."""

    title: str
    description: str
    sql: str


@dataclasses.dataclass(frozen=True)
class Catalog:
    views: tuple[View, ...]
    examples: tuple[ExampleQuery, ...]


def _quote_ident(name: str) -> str:
    """Quote a SQL identifier, escaping embedded double quotes."""
    escaped = name.replace('"', '""')
    return f'"{escaped}"'


def _datakit_views(root: str) -> list[View]:
    root = root.rstrip("/")
    return [
        View(
            schema=DATAKIT_SCHEMA,
            name=name,
            description=f"{description} (normalized/{path})",
            definition_sql=f"SELECT * FROM read_parquet('{root}/{path}_*/outputs/main/*.parquet')",
        )
        for name, path, description in _DATAKIT_SOURCES
    ]


def _datakit_examples(root: str) -> list[ExampleQuery]:
    root = root.rstrip("/")
    # A read_parquet template rather than a fixed view: which normalized datasets are present
    # varies by region/replication, so the sample/count examples take an editable <dataset>
    # placeholder the user fills from the browse query. Cheap by construction (glob metadata,
    # footer-only count, LIMIT + truncated text).
    dataset_glob = f"{root}/<dataset>_*/outputs/main/*.parquet"
    return [
        ExampleQuery(
            "Browse normalized datasets",
            "List every normalized dataset directory. Uses glob() (object listing only) over the "
            "first shard of each dataset, so it reads no parquet data.",
            "SELECT DISTINCT regexp_extract(file, 'normalized/(.+)_[0-9a-f]{8}/outputs', 1) AS dataset\n"
            f"FROM glob('{root}/**/outputs/main/part-00000-*.parquet')\n"
            "ORDER BY dataset",
        ),
        ExampleQuery(
            "Count rows in a dataset",
            "Total rows for one normalized dataset. count(*) is answered from parquet footers, so "
            "it doesn't read the id/text data. Replace <dataset> with a name from the browse query.",
            f"SELECT count(*) AS rows\nFROM read_parquet('{dataset_glob}')",
        ),
        ExampleQuery(
            "Sample normalized rows",
            "Peek at id/text from one normalized dataset. LIMIT reads only the first shard's first "
            "row group, and left() truncates the text. Replace <dataset> with a browsed name.",
            f"SELECT id, length(text) AS chars, left(text, 500) AS preview\n"
            f"FROM read_parquet('{dataset_glob}')\nLIMIT 20",
        ),
    ]


def build_catalog(config: DuckyConfig, available: set[str] | None = None) -> Catalog:
    """Assemble the pre-baked catalog from the configured source roots.

    A source with no configured root contributes nothing. When ``available`` is given (the set
    of view identifiers the runner actually created), each source contributes only its
    available views, and only if it has at least one — so the dashboard never advertises a view
    that was skipped (absent dataset, or a root outside the bucket allowlist). ``available=None``
    returns the full potential catalog (what the runner iterates over to decide what to create).
    """
    views: list[View] = []
    examples: list[ExampleQuery] = []

    if config.datakit_root:
        datakit_views = _datakit_views(config.datakit_root)
        present = [v for v in datakit_views if available is None or v.qualified_name in available]
        if present:
            views.extend(present)
            examples.extend(_datakit_examples(config.datakit_root))

    return Catalog(views=tuple(views), examples=tuple(examples))
