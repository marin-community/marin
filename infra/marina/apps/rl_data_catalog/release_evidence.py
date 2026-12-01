# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Atlas release evidence, selection seals, and task-population accounting."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from taskcompendium.source_fingerprints import DuplicateReview

from .release_receipts import CatalogLoadSelection, CatalogSelections, CurriculumLoadSelection, IdentityLoadSelection
from .server.derived_contract import contract_projection
from .server.duplicate_folding import (
    SourceStanding,
    canonical_duplicate_group,
    canonical_duplicate_review,
    fold_groups,
    partial_overlap_notes,
)
from .server.filtration import filtration
from .server.identity_measurements import IDENTITY_REVIEWS_SQL
from .server.licensing import license_projection
from .server.load_seals import SELECTED_LOAD_NAME
from .server.source_counts import SourceCounts
from .server.source_identity import canonical_source_id

SqlQuery = Callable[[str, dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class TaskTotals:
    population: int = 0
    admitted: int = 0
    train: int = 0
    evaluation: int = 0
    pending: int = 0
    excluded: int = 0
    unmeasured: int = 0


def task_totals(rows: list[dict[str, Any]]) -> TaskTotals:
    """Require a conserved task partition, including the admitted Use split."""
    values = asdict(TaskTotals())
    for row in rows:
        counts = row["filtration"]
        population = counts["population_count"]
        admitted, excluded = counts["admitted_count"], counts["excluded_count"]
        if not isinstance(population, int) or population < 0:
            raise ValueError(f"{row['id']}: missing or invalid task population")
        values["population"] += population
        if admitted is not None:
            if admitted < 0 or excluded is None or excluded < 0 or admitted + excluded != population:
                raise ValueError(f"{row['id']}: admission and exclusions do not partition the population")
            use = {"train": "train", "eval": "evaluation"}.get(row["intended_use"])
            if use is None:
                raise ValueError(f"{row['id']}: admitted tasks have no TRAIN/EVAL Use")
            values["admitted"] += admitted
            values[use] += admitted
            values["excluded"] += excluded
        else:
            values["pending" if counts["state"] == "pending_oracle" else "unmeasured"] += population
    return TaskTotals(**values)


def admission_text(totals: TaskTotals) -> str:
    """Format the numeric header contract from independently checked populations."""
    text = (
        f"{totals.admitted:,} tasks admitted (TRAIN {totals.train:,} · EVAL {totals.evaluation:,})"
        f" · {totals.pending:,} tasks pending oracle filtration · {totals.excluded:,} tasks excluded"
    )
    if totals.unmeasured:
        text += f" · {totals.unmeasured:,} tasks with admission unmeasured"
    return text


def selected_license_receipts(query: SqlQuery, load_id: str) -> dict[str, Any]:
    """Read canonical license inputs from one selected load, without public redaction."""
    rows = query(
        "SELECT id,declaration->'license_receipt' AS receipt FROM atlas_sources WHERE load_id=:load_id",
        {"load_id": load_id},
    )["rows"]
    receipts = {canonical_source_id(row["id"]): row["receipt"] for row in rows}
    if len(receipts) != len(rows):
        raise ValueError("Selected license inputs repeat a canonical source ID")
    return receipts


def projected_sources(
    data: dict[str, Any], counts: SourceCounts, *, license_receipts: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Bind count expectations to catalog inputs, never to a previous release's totals."""
    observations = {row.source_id: row for row in counts.sources}
    if license_receipts is not None and set(license_receipts) != {row["id"] for row in data["sources"]}:
        raise ValueError("Canonical license inputs differ from the served source inventory")
    rows = []
    for row in data["sources"]:
        canonical = dict(row)
        if license_receipts is not None:
            canonical["license_receipt"] = license_receipts[row["id"]]
        projected = dict(license_projection(canonical))
        projected["filtration"] = filtration(canonical, observations.get(row["id"]))
        # Withheld API rows omit license quotations. Canonical receipts are for
        # verification only and must never escape into the public baseline.
        if "license_receipt" in row:
            projected["license_receipt"] = row["license_receipt"]
        else:
            projected.pop("license_receipt", None)
        rows.append(projected)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("The catalog contains duplicate source IDs")
    task_totals(rows)
    return {**data, "sources": rows}


def projected_contract_inventory(data: dict[str, Any], query: SqlQuery) -> dict[str, Any]:
    receipts = query("SELECT source_id,receipt FROM atlas_derived_contracts ORDER BY receipt_id", {})["rows"]
    return {
        **data,
        "sources": [
            contract_projection(row, [record["receipt"] for record in receipts if record["source_id"] == row["id"]])
            for row in data["sources"]
        ],
    }


DUPLICATE_REVIEW_BATCH = 100


def projected_duplicate_inventory(data: dict[str, Any], query: SqlQuery, load_id: str) -> dict[str, Any]:
    """Recompute display groups from frozen reviews and current displayed standings."""
    reviews = []
    offset = 0
    while True:
        rows = query(
            "SELECT review FROM (" + IDENTITY_REVIEWS_SQL + ") selected "
            "ORDER BY review->'similarity'->>'left',review->'similarity'->>'right' LIMIT :limit OFFSET :offset",
            {"load_id": load_id, "limit": DUPLICATE_REVIEW_BATCH, "offset": offset},
        )["rows"]
        reviews.extend(DuplicateReview.model_validate(canonical_duplicate_review(row["review"])) for row in rows)
        if len(rows) < DUPLICATE_REVIEW_BATCH:
            break
        offset += len(rows)
    standings = {
        row["id"]: SourceStanding(row["within_source_dedup"]["unique_count"], row["quality"]) for row in data["sources"]
    }
    reviews = [
        review for review in reviews if review.similarity.left in standings and review.similarity.right in standings
    ]
    groups = fold_groups(reviews, standings)
    by_source = {member.source_id: group.model_dump(mode="json") for group in groups for member in group.members}
    notes = partial_overlap_notes(reviews, groups)
    return {
        **data,
        "sources": [
            {**row, "duplicate_group": by_source.get(row["id"]), "partial_overlaps": notes.get(row["id"], [])}
            for row in data["sources"]
        ],
    }


def stored_duplicate_groups(query: SqlQuery, load_id: str) -> list[dict[str, Any]]:
    rows = query(
        "SELECT DISTINCT duplicate_group FROM atlas_sources WHERE load_id=:load_id AND duplicate_group IS NOT NULL",
        {"load_id": load_id},
    )["rows"]
    return sorted(
        (canonical_duplicate_group(row["duplicate_group"]) for row in rows), key=lambda group: group["group_id"]
    )


def catalog_selections(query: SqlQuery) -> CatalogSelections:
    """Read the release selections in one database snapshot."""
    state = query(
        """
        SELECT jsonb_build_object('load_id', c.load_id, 'snapshot_id', l.snapshot_id) AS selected,
            (SELECT COALESCE(jsonb_agg(p ORDER BY name), '[]')
             FROM (SELECT name, load_id, previous_load_id FROM curriculum_current) p) AS curriculum,
            (SELECT COALESCE(jsonb_agg(p ORDER BY load_id), '[]')
             FROM (SELECT load_id, measurement_id FROM atlas_identity_measurement_current) p) AS identity_selection
        FROM atlas_current c JOIN atlas_loads l USING(load_id) WHERE c.name=:selected
        """,
        {"selected": SELECTED_LOAD_NAME},
    )["rows"]
    if len(state) != 1:
        raise ValueError("Atlas has no unique selected catalog")
    row = state[0]
    return CatalogSelections(
        CatalogLoadSelection(**row["selected"]),
        [CurriculumLoadSelection(**selection) for selection in row["curriculum"]],
        [IdentityLoadSelection(**selection) for selection in row["identity_selection"]],
    )


def seal_release_selection(query: SqlQuery, selections: CatalogSelections) -> None:
    """Freeze the selected load pair before verification reads its contents."""
    curricula = [row.load_id for row in selections.curriculum if row.name == SELECTED_LOAD_NAME]
    if len(curricula) != 1 or curricula[0] is None:
        raise ValueError("Atlas has no selected curriculum load to seal")
    query(
        "SELECT atlas_seal_release_selection(:catalog, :curriculum)",
        {"catalog": selections.selected.load_id, "curriculum": curricula[0]},
    )


def verify_selection_preservation(
    before: CatalogSelections, after: CatalogSelections, *, refresh_snapshot: str | None = None
) -> None:
    """Require a release to retain its selections or select the intended snapshot."""
    if refresh_snapshot is None:
        if before != after:
            raise ValueError("Atlas selections changed during a code-only release")
    elif after.selected.snapshot_id != refresh_snapshot:
        raise ValueError("Selected catalog does not match the explicitly intended refresh")
