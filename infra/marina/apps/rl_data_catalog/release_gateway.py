# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run candidate read-only API projections through Marina's bounded SQL transport."""

import json
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast
from uuid import UUID

from fastapi.testclient import TestClient
from marina.applets import AppletServices, load_backend_entrypoint, remove_backend_revision
from marina.client import AppletQuery, MarinaRequestError
from sqlalchemy.engine import Engine

from .server.app import create_api

# The catalog selection pointer. A pre-selection probe pins every reference to it,
# so reads answer as if the staged target load were already selected.
CURRENT_RELATION = "atlas_current"
PINNED_LOAD_PARAMETER = "__atlas_pinned_load"
PINNED_CURRENT_SUBQUERY = f"(SELECT 'latest' AS name, :{PINNED_LOAD_PARAMETER} AS load_id)"
# Keywords that can follow the relation without naming it; they must not be read as aliases.
RELATION_FOLLOWERS = frozenset(
    "where join using on group order limit offset union intersect except inner left right full cross "
    "natural fetch for set values with select from into returning and or not exists".split()
)
# A schema qualifier before the relation: pinning would have to guess what it names.
QUALIFIED_RELATION = re.compile(rf"\b\w+\.{CURRENT_RELATION}\b", re.IGNORECASE)
# Single-quoted strings (with '' escapes) and dollar-quoted bodies, scanned left to right.
SQL_LITERAL = re.compile(r"'(?:[^']|'')*'|\$(?P<tag>[A-Za-z_]*)\$.*?\$(?P=tag)\$", re.DOTALL)
WRITE_COMMANDS = re.compile(r"\b(INSERT|UPDATE|DELETE|MERGE|TRUNCATE|CREATE|DROP|ALTER|GRANT|REVOKE|COPY)\b")


# One scanner over the statement: a string literal (passed through untouched) or a
# relation reference (rewritten). Scanning both in one pass keeps every match's
# position, so literals are never rewritten and never hide a reference.
LITERAL_OR_REFERENCE = re.compile(
    rf"{SQL_LITERAL.pattern}|(?<![\w.]){CURRENT_RELATION}\b"
    rf"(?:\s+(?:AS\s+)?(?!{'|'.join(sorted(RELATION_FOLLOWERS))}\b)(?P<alias>[A-Za-z_][A-Za-z0-9_]*))?",
    re.IGNORECASE | re.DOTALL,
)


def pin_target_load(sql: str) -> str:
    """Rewrite catalog-current references so reads answer as the target load were selected.

    The load is not selected yet: ``atlas_current`` still names the prior load. The
    probe must exercise the staged load exactly, so each relation reference —
    bare, aliased, or ``AS``-aliased — becomes a single-row subquery carrying the
    pinned target load ID as a bound parameter. A trailing alias stays bound to
    the subquery; SQL keywords after the relation are never mistaken for one.
    References inside string literals are never rewritten (they are values, not
    relations), and a schema-qualified reference is refused rather than
    mis-pinned: the probe reads the applet's own schema, so a qualifier can only
    name a different catalog than the one being staged.
    """
    if QUALIFIED_RELATION.search(sql):
        raise ValueError("candidate projection qualifies atlas_current with a schema; pinning cannot follow it")

    def rewrite(match: re.Match) -> str:
        alias = match.group("alias")
        return f"{PINNED_CURRENT_SUBQUERY} {alias}" if alias is not None else PINNED_CURRENT_SUBQUERY

    return LITERAL_OR_REFERENCE.sub(
        lambda match: match.group(0) if match.group(0).startswith(("'", "$")) else rewrite(match),
        sql,
    )


def require_read_only(sql: str) -> str:
    """Reject anything that is not one plain read statement.

    This is the gateway's shape contract, not its security boundary. The boundary
    is the transport behind it: the released-factory probe runs on Marina's
    read-only applet query mode — a reader-role engine whose transactions
    Postgres itself keeps read-only — so even a statement these textual checks
    miss cannot write.
    """
    statement = sql.strip()
    if ";" in statement.rstrip(";"):
        raise ValueError("candidate projection must be one statement")
    if not statement.upper().startswith(("SELECT", "WITH")):
        raise ValueError("candidate projection cannot mutate the catalog")
    if WRITE_COMMANDS.search(statement):
        raise ValueError("candidate projection cannot mutate the catalog")
    return statement


def bounded_read_query(query: AppletQuery, sql: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """Page only oversized read results, retaining the original query's bounds and ordering."""
    try:
        return query(sql, parameters)
    except MarinaRequestError as error:
        if error.status_code != 413:
            raise
    if not sql.lstrip().upper().startswith(("SELECT", "WITH")):
        raise ValueError("Only read-only candidate queries may be paged")
    rows = []
    limit = 64
    while True:
        try:
            result = query(
                "SELECT * FROM (" + sql.strip().removesuffix(";") + ") AS atlas_gate_rows "
                "LIMIT :__atlas_gate_limit OFFSET :__atlas_gate_offset",
                {**parameters, "__atlas_gate_limit": limit, "__atlas_gate_offset": len(rows)},
            )
        except MarinaRequestError as error:
            if error.status_code != 413 or limit == 1:
                raise
            limit = max(1, limit // 2)
            continue
        rows.extend(result["rows"])
        if len(result["rows"]) < limit:
            return {**result, "rows": rows, "row_count": len(rows)}


@dataclass
class GatewayRows:
    rows: list[Any]

    def __iter__(self):
        return iter(self.rows)

    def all(self):
        return self.rows

    def one(self):
        if len(self.rows) != 1:
            raise ValueError(f"Expected one SQL row, got {len(self.rows)}")
        return self.rows[0]

    def one_or_none(self):
        return self.one() if self.rows else None

    def first(self):
        return self.rows[0] if self.rows else None


@dataclass
class GatewayResult:
    rows: list[dict[str, Any]]

    def __iter__(self):
        return iter(self.tuples())

    def mappings(self):
        return GatewayRows(self.rows)

    def scalars(self):
        return GatewayRows([next(iter(row.values())) for row in self.rows])

    def tuples(self):
        return GatewayRows([tuple(row.values()) for row in self.rows])

    def one(self):
        return self.tuples().one()

    def scalar_one(self):
        return self.scalars().one()

    def scalar_one_or_none(self):
        return self.scalars().one_or_none()


@dataclass
class GatewayConnection:
    """One bounded read through the validated transport, optionally pinned to a target load."""

    query: AppletQuery
    target_load_id: str | None = None

    def execute(self, statement, parameters=None):
        sql = str(statement)
        parameters = dict(parameters or {})
        if self.target_load_id is not None:
            sql = pin_target_load(sql)
            parameters[PINNED_LOAD_PARAMETER] = self.target_load_id
        require_read_only(sql)
        return GatewayResult(bounded_read_query(self.query, sql, parameters)["rows"])


@dataclass
class GatewayEngine:
    query: AppletQuery
    target_load_id: str | None = None

    @contextmanager
    def connect(self):
        yield GatewayConnection(self.query, self.target_load_id)


@dataclass
class GatewayServices:
    query: AppletQuery
    target_load_id: str | None = None

    def engine(self) -> Engine:
        return cast(Engine, GatewayEngine(self.query, self.target_load_id))


class CandidateApi:
    """Exercise candidate route code against the frozen shared SQL, without publishing it."""

    def __init__(self, query: AppletQuery):
        self.client = TestClient(create_api(cast(AppletServices, GatewayServices(query))))

    def get(self, path: str) -> Any:
        response = self.client.get("/" + path.removeprefix("api/"))
        if not response.is_success:
            raise MarinaRequestError(response.status_code, response.text)
        return response.json()

    def close(self) -> None:
        self.client.close()


@dataclass
class ReleasedFactoryProbe:
    """Exercise one immutable released package factory against the staged target load.

    The package comes from Marina's immutable registry (``AppletStore.package``),
    never from a release receipt's staging directory. Its imported factory serves
    through the same bounded gateway as :class:`CandidateApi`, with every
    catalog-current reference pinned to the target load, so the probe answers
    exactly what the released revision would serve once the load is selected.
    """

    query: AppletQuery
    target_load_id: str | None
    applet_id: UUID
    version: int
    package: Any
    client: TestClient | None = None

    def __post_init__(self) -> None:
        module, factory_name = load_backend_entrypoint(self.applet_id, self.version, self.package)
        factory = getattr(module, factory_name)
        services = GatewayServices(self.query, target_load_id=self.target_load_id)
        # HTTP semantics, not test semantics: an unhandled route error must surface
        # as a 500 response, exactly as the hosted revision would answer it.
        self.client = TestClient(factory(cast(AppletServices, services)), raise_server_exceptions=False)

    def get(self, path: str) -> Any:
        assert self.client is not None
        response = self.client.get("/" + path.removeprefix("api/"))
        if not response.is_success:
            raise MarinaRequestError(response.status_code, response.text)
        return response.json()

    def status(self, path: str) -> int:
        """The raw status of one route, without turning failures into exceptions."""
        assert self.client is not None
        return self.client.get("/" + path.removeprefix("api/")).status_code

    def close(self) -> None:
        """Release the imported revision and its materialized source files."""
        if self.client is not None:
            self.client.close()
            self.client = None
        remove_backend_revision(self.applet_id, self.version, self.package.digest)


def probe_released_compatibility(
    query: AppletQuery,
    target_load_id: str,
    applet_id: UUID,
    version: int,
    package: Any,
    *,
    expected_snapshot_id: str,
) -> dict[str, Any]:
    """Serve the core catalog routes through the released factory over the staged load.

    Runs the exact released package's API factory read-only against the staged
    target load. Every route must answer successfully and carry the release's
    snapshot ID: this is the check that would have caught the v45 outage, where a
    model change made the released factory reject freshly staged evidence. A
    failure blocks selection, and because the probe runs before the lifecycle
    seal, a failed candidate stays resumable and unsealed.

    The shape checks assert only what every released revision serves — the
    sources list and its binding snapshot — never fields a newer revision adds,
    so a compatible older factory is not failed for missing new counts.
    """
    probe = ReleasedFactoryProbe(
        query=query, target_load_id=target_load_id, applet_id=applet_id, version=version, package=package
    )
    try:
        table = probe.get("api/sources?projection=table")
        sources = probe.get("api/sources")
        statuses = probe.get("api/source-statuses")
        taxonomy = probe.get("api/taxonomy")
    finally:
        probe.close()
    problems: list[str] = []
    for name, document in (
        ("sources?projection=table", table),
        ("sources", sources),
        ("source-statuses", statuses),
    ):
        if not isinstance(document, dict):
            problems.append(f"{name}: served document is not an object")
            continue
        rows = document.get("sources")
        if not isinstance(rows, list) or not rows:
            problems.append(f"{name}: served no sources")
        if document.get("snapshot_id") != expected_snapshot_id:
            problems.append(
                f"{name}: snapshot {document.get('snapshot_id')!r} is not the release's {expected_snapshot_id!r}"
            )
    if not isinstance(taxonomy, dict) or not taxonomy:
        problems.append("taxonomy: served no tables")
    if problems:
        raise ValueError("released package cannot serve the staged load: " + "; ".join(problems))
    return {
        "applet_id": str(applet_id),
        "version": version,
        "package_digest": package.digest.hex(),
        "target_load_id": target_load_id,
        "snapshot_id": expected_snapshot_id,
        "served_sources": len(table.get("sources", [])),
        "served_counts": statuses.get("counts", {}),
        "sql_writes": 0,
    }


def probe_candidate_compatibility(
    query: AppletQuery,
    applet_id: UUID,
    version: int,
    package: Any,
) -> dict[str, Any]:
    """Serve the core catalog routes through a candidate package over the live selected load.

    Symmetric counterpart to :func:`probe_released_compatibility`: this is the check that
    would have caught the v47 outage, where a stricter candidate app revision was published
    against a live database carrying pre-migration ``atlas_source_lifecycle`` rows. A failure
    aborts ``marina_release`` before publishing the broken revision.
    """
    probe = ReleasedFactoryProbe(
        query=query, target_load_id=None, applet_id=applet_id, version=version, package=package
    )
    try:
        table = probe.get("api/sources?projection=table")
        sources = probe.get("api/sources")
        statuses = probe.get("api/source-statuses")
        taxonomy = probe.get("api/taxonomy")
    finally:
        probe.close()
    problems: list[str] = []
    for name, document in (
        ("sources?projection=table", table),
        ("sources", sources),
        ("source-statuses", statuses),
    ):
        if not isinstance(document, dict):
            problems.append(f"{name}: served document is not an object")
            continue
        rows = document.get("sources")
        if not isinstance(rows, list) or not rows:
            problems.append(f"{name}: served no sources")
    if not isinstance(taxonomy, dict) or not taxonomy:
        problems.append("taxonomy: served no tables")
    for asset_path in (
        "dist/measurements/oracle-inventory.json",
        "dist/measurements/content-progress.json",
    ):
        raw_asset = package.files.get(asset_path)
        if raw_asset is None:
            continue
        try:
            parsed = json.loads(raw_asset)
        except json.JSONDecodeError as error:
            problems.append(f"{asset_path}: invalid JSON ({error})")
            continue
        if not isinstance(parsed, dict) or not isinstance(parsed.get("sources"), list):
            problems.append(f"{asset_path}: expected object with list 'sources'")
    if problems:
        raise ValueError("candidate package cannot serve the live catalog: " + "; ".join(problems))
    return {
        "applet_id": str(applet_id),
        "version": version,
        "package_digest": package.digest.hex(),
        "snapshot_id": table.get("snapshot_id"),
        "served_sources": len(table.get("sources", [])),
        "served_counts": statuses.get("counts", {}),
        "sql_writes": 0,
    }
