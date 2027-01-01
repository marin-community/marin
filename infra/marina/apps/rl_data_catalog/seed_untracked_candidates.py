# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build and seed the Atlas "Untracked candidates" view.

The script reads the live Atlas catalog, the source identities declared on
``origin/main``, and the three ingest inputs, writes the candidate report, a
Parquet table for ``marina apps table load``, and a shell script that applies
the snapshot through the app's SQL role. Every surviving candidate must carry an
explicit ``P0``-``P3`` priority; otherwise it prints the unprioritized rows and
fails closed before writing a snapshot. It performs no database writes itself.

Export the origin/main declarations first from a clean origin/main checkout:

    uv run --directory <clean-origin-main-checkout> python \
        <this-checkout>/infra/marina/apps/rl_data_catalog/export_main_sources.py \
        --out /tmp/main-sources.json

Export the live Atlas v2 source rows through the app's SQL role:

    uv run marina apps sql c9742a15-fb46-4d56-bc88-aa916351ebd3 \
        "SELECT source_id AS id, status, upstream_json->>'repo' AS dataset_id \
         FROM atlas_v2_source_registry WHERE status IN ('Available', 'Pending', 'Excluded', 'Deprecated')" \
        > /tmp/atlas-v2-sources.json

Export the Source queue rows first (the app is private, so its SQL role is the
supported read path):

    uv run marina apps sql fd307791-de6e-4d59-b89d-721a2ad64f8a \
        "SELECT key, name, url, kind, category, priority, state FROM sources ORDER BY id" \
        > /tmp/source-queue.json

Then build the snapshot, stamping the new Atlas load id and origin/main commit:

    uv run python -m infra.marina.apps.rl_data_catalog.seed_untracked_candidates \
        --app-id c9742a15-fb46-4d56-bc88-aa916351ebd3 \
        --source-queue /tmp/source-queue.json \
        --pool-sources ~/Documents/marin-logbooks-seed-task-rollouts/logbooks/155-seed-task-rollouts/repro/sources.json \
        --candidates-md /path/to/CANDIDATES.md \
        --main-sources-json /tmp/main-sources.json \
        --atlas-v2-sources /tmp/atlas-v2-sources.json \
        --atlas-load-id NEW_LOAD_ID \
        --atlas-main-commit ORIGIN_MAIN_SHA \
        --out /tmp/untracked-candidates.json \
        --parquet-out /tmp/untracked-candidates.parquet \
        --commands-out /tmp/untracked-candidates.sh

``--app-id`` is the released Atlas app that owns the tables; it is not the
``applet_id`` this checkout declares, because the serving Atlas v2 app is its own
revision lineage.

Review the JSON counts, then run the written commands. The app serves only the
newest load row, and candidates are keyed by snapshot, so the staged rows sit
beside the served ones until the load row switches; old rows are deleted after
the switch. A reload that produces the snapshot the app already serves skips the
row rewrite, because the parquet is derived from that same snapshot.
"""

import argparse
import json
import shlex
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import pyarrow as pa
import pyarrow.parquet as pa_parquet

from infra.marina.apps.rl_data_catalog.untracked_candidates import (
    CANDIDATES_TABLE,
    LOADS_TABLE,
    UntrackedCandidate,
    build_candidate_report,
    report_digest,
    report_payload,
)

DEFAULT_ORIGIN = "https://public.applets.marina.oa.dev"


def fetch_json(url: str) -> Any:
    request = Request(url, headers={"User-Agent": "marin-atlas-candidates/1"})
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Read a saved JSON payload that holds either a bare list or a row list."""
    payload = json.loads(path.read_text())
    if isinstance(payload, dict):
        payload = payload.get("rows", payload.get("sources"))
    if not isinstance(payload, list):
        raise ValueError(f"{path} does not hold a row list")
    return payload


def text_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def source_rows_from_url(url: str) -> list[dict[str, Any]]:
    payload = fetch_json(url)
    rows = payload.get("sources") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError(f"{url} does not serve a source list")
    return rows


def served_candidate_load_id(url: str) -> str | None:
    """Return the snapshot the app serves, or None when no snapshot is seeded."""
    payload = fetch_json(url)
    if not isinstance(payload, dict):
        raise ValueError(f"{url} does not serve a candidate snapshot")
    load = payload.get("load")
    if not isinstance(load, dict):
        return None
    served = load.get("load_id")
    return str(served) if served else None


def require_priorities(candidates: Sequence[UntrackedCandidate]) -> None:
    """Fail closed until every surviving candidate has an explicit P0-P3 priority."""
    allowed = {"P0", "P1", "P2", "P3"}
    missing = []
    for candidate in candidates:
        priority = candidate.priority
        if priority is None or getattr(priority, "value", priority) not in allowed:
            missing.append(
                {
                    "candidate_id": candidate.candidate_id,
                    "name": candidate.name,
                    "origin_url": candidate.origin_url,
                    "provenance": [
                        {
                            "input": getattr(item.input, "value", str(item.input)),
                            "detail": item.detail,
                        }
                        for item in candidate.provenance
                    ],
                }
            )
    if missing:
        print(json.dumps(missing, indent=1))
        raise ValueError(f"{len(missing)} untracked candidates lack an explicit P0-P3 priority")


def candidate_table(payload: dict[str, Any], load_id: str) -> pa.Table:
    rows = [
        {
            "candidate_id": candidate["candidate_id"],
            "name": candidate["name"],
            "source_key": candidate["source_key"],
            "origin_url": candidate["origin_url"],
            "proposed_use": candidate["proposed_use"],
            "priority": candidate.get("priority"),
            "rationale": candidate["rationale"],
            "provenance": json.dumps(candidate["provenance"], separators=(",", ":")),
            "seed_load_id": load_id,
        }
        for candidate in payload["candidates"]
    ]
    schema = pa.schema(
        [
            ("candidate_id", pa.string()),
            ("name", pa.string()),
            ("source_key", pa.string()),
            ("origin_url", pa.string()),
            ("proposed_use", pa.string()),
            ("priority", pa.string()),
            ("rationale", pa.string()),
            ("provenance", pa.string()),
            ("seed_load_id", pa.string()),
        ]
    )
    return pa.Table.from_pylist(rows, schema=schema)


def apply_commands(
    *,
    app_id: str,
    load_id: str,
    summary: dict[str, Any],
    parquet_path: Path,
    origin: str,
    served_load_id: str | None = None,
) -> list[str]:
    """Render the commands that publish one snapshot, oldest state last.

    When the app already serves exactly this snapshot, its rows stay untouched and
    only the load summary and the stale cleanups run.
    """
    url_flag = "" if origin.rstrip("/") == DEFAULT_ORIGIN else f" --url {shlex.quote(origin)}"
    app = f"{app_id}{url_flag}"
    # SQL text carries no row values: the API parses ``:name`` as a bind parameter,
    # so a literal JSON summary ("rows":482) would read as a parameter.
    parameters = shlex.quote(
        json.dumps(
            {
                "load_id": load_id,
                "atlas_load_id": summary["atlas_load_id"] or "",
                "atlas_main_commit": summary["atlas_main_commit"] or "",
                "summary": json.dumps(summary["summary"], separators=(",", ":")),
            }
        )
    )
    insert_load = (
        f"INSERT INTO {LOADS_TABLE} (load_id, atlas_load_id, atlas_main_commit, summary) "
        "VALUES (:load_id, :atlas_load_id, :atlas_main_commit, CAST(:summary AS JSONB)) "
        "ON CONFLICT (load_id) DO UPDATE SET summary = EXCLUDED.summary"
    )
    stale_rows = f"DELETE FROM {CANDIDATES_TABLE} WHERE seed_load_id <> {text_literal(load_id)}"
    stale_loads = f"DELETE FROM {LOADS_TABLE} WHERE load_id <> {text_literal(load_id)}"
    replace_rows = f"DELETE FROM {CANDIDATES_TABLE} WHERE seed_load_id = {text_literal(load_id)}"
    commands: list[str] = []
    if served_load_id != load_id:
        commands.append(f"uv run marina apps sql {app} {shlex.quote(replace_rows)}")
        commands.append(f"uv run marina apps table load {app} {CANDIDATES_TABLE} {shlex.quote(str(parquet_path))}")
    commands.append(f"uv run marina apps sql {app} {shlex.quote(insert_load)} --parameters {parameters}")
    commands.append(f"uv run marina apps sql {app} {shlex.quote(stale_rows)}")
    commands.append(f"uv run marina apps sql {app} {shlex.quote(stale_loads)}")
    return commands


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--app-id", required=True, help="Released Atlas app id that owns the candidate tables")
    parser.add_argument("--source-queue", type=Path, required=True, help="JSON rows exported from the Source queue app")
    parser.add_argument("--pool-sources", type=Path, required=True, help="#155 sources.json")
    parser.add_argument("--candidates-md", type=Path, required=True, help="CANDIDATES.md ingest queue")
    parser.add_argument(
        "--main-sources-json",
        type=Path,
        required=True,
        help="Source declarations exported from a clean origin/main checkout",
    )
    parser.add_argument("--atlas-url", default=DEFAULT_ORIGIN, help="Atlas origin that serves /api")
    parser.add_argument("--atlas-statuses", type=Path, help="Use a saved /api/source-statuses payload")
    parser.add_argument("--atlas-sources", type=Path, help="Use a saved /api/sources payload")
    parser.add_argument(
        "--atlas-v2-sources",
        type=Path,
        help="Use saved live atlas_v2 source rows (Available, Pending, Excluded, Deprecated)",
    )
    parser.add_argument("--atlas-load", type=Path, help="Use a saved /api/load-meta payload")
    parser.add_argument("--atlas-load-id", default="", help="Stamp the snapshot with this Atlas load id")
    parser.add_argument("--atlas-main-commit", default="", help="Stamp the snapshot with this origin/main commit")
    parser.add_argument("--out", type=Path, required=True, help="Write the candidate report here")
    parser.add_argument("--parquet-out", type=Path, required=True, help="Write the candidate table here")
    parser.add_argument("--commands-out", type=Path, required=True, help="Write the apply commands here")
    args = parser.parse_args()

    api = f"{args.atlas_url.rstrip('/')}/a/{args.app_id}/api"
    if args.atlas_v2_sources:
        live_records = read_rows(args.atlas_v2_sources)
    else:
        statuses = (
            read_rows(args.atlas_statuses) if args.atlas_statuses else source_rows_from_url(f"{api}/source-statuses")
        )
        sources = read_rows(args.atlas_sources) if args.atlas_sources else source_rows_from_url(f"{api}/sources")
        live_records = [*statuses, *sources]
    main_sources = read_rows(args.main_sources_json)
    if args.atlas_load:
        atlas_load = json.loads(args.atlas_load.read_text())
    elif args.atlas_load_id and args.atlas_main_commit:
        atlas_load = {}
    else:
        atlas_load = fetch_json(f"{api}/load-meta")
    report = build_candidate_report(
        atlas_records=[*live_records, *main_sources],
        queue_rows=read_rows(args.source_queue),
        pool_sources=read_rows(args.pool_sources),
        candidates_markdown=args.candidates_md.read_text(),
    )
    require_priorities(report.candidates)
    payload = report_payload(
        report,
        atlas_load_id=args.atlas_load_id or atlas_load.get("load_id"),
    )
    payload["atlas_main_commit"] = args.atlas_main_commit or atlas_load.get("main_commit_sha")
    load_id = report_digest(payload)
    payload["load_id"] = load_id

    args.out.write_text(json.dumps(payload, indent=1) + "\n")
    pa_parquet.write_table(candidate_table(payload, load_id), args.parquet_out)
    summary = {
        "atlas_load_id": payload["atlas_load_id"],
        "atlas_main_commit": payload["atlas_main_commit"],
        "summary": {key: value for key, value in payload.items() if key != "candidates"},
    }
    served_load_id = served_candidate_load_id(f"{api}/untracked-candidates")
    commands = apply_commands(
        app_id=args.app_id,
        load_id=load_id,
        summary=summary,
        parquet_path=args.parquet_out,
        origin=args.atlas_url,
        served_load_id=served_load_id,
    )
    args.commands_out.write_text("set -eu\n" + "\n".join(commands) + "\n")
    args.commands_out.chmod(0o755)
    print(
        json.dumps(
            {
                "load_id": load_id,
                "candidates": len(payload["candidates"]),
                "inputs": payload["inputs"],
                "skipped_rows": len(payload["skipped_rows"]),
                "out": str(args.out),
                "parquet_out": str(args.parquet_out),
                "commands_out": str(args.commands_out),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
