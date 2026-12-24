# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build one serialized TaskSpec grader per pool row of a held agentic source, from its own reference.

The pool's ``GRADER`` column held prose for every source, so a shard could not grade its rows. This job
reads the pool's rows of a source, reads that source's upstream dataset, joins them (by the pool's task-id
suffix, which is the upstream id or the upstream row's index), and writes one row per pool task with the
serialized grader, the task text the row should carry when the pool's text embeds the reference, and the
reason a task stays ungradeable when the source's own reference cannot check it.

    uv run iris --cluster=marin job run --target-cluster cw-rno2a --no-wait \
      --cpu 8 --memory 32GB --disk 40GB --secret-ref secret/tasks/users/me/hf --no-wait -- \
      uv run --no-sync python -m experiments.seed_rollouts.env_blueprints.build_graders
"""

import argparse
import collections
import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.seed_rollouts.env_blueprints.graders.lean_workspace import lean_workspace_row
from experiments.seed_rollouts.env_blueprints.graders.sources import (
    RULES,
    GradeRule,
    grader_for,
    svg_workspace_row,
    threejs_workspace_row,
    upstream_rows,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("blueprint-graders")

POOL = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/seed_tasks.filtered.v3.parquet"
COMBINED = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/env_blueprints/graders.parquet"
OUT = COMBINED
REPORT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/env_blueprints/graders.json"
COLUMNS = (
    "POOL_TASK_KEY",
    "SOURCE",
    "TASK_ID",
    "GRADER",
    "TASK",
    "UNGRADEABLE_REASON",
    "ENVIRONMENT",
    "VERIFIER_RESOURCES",
    "OUTPUT_PATHS",
    "ANSWER_TYPE",
)
LEAN_WORKSPACE = "lean_workspace"
THREEJS_SCENE = "threejs_scene"
PROBE_CHARS = 24


def pool_rows(pool: str, sources: frozenset[str]) -> dict[str, list[dict[str, Any]]]:
    """The pool's rows of each source, in pool order."""
    by_source: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    with StoragePath(pool).open("rb") as stream:
        parquet = pq.ParquetFile(stream)
        for batch in parquet.iter_batches(batch_size=16384, columns=["POOL_TASK_KEY", "SOURCE", "TASK_ID", "TASK"]):
            for row in batch.to_pylist():
                if row["SOURCE"] in sources:
                    by_source[row["SOURCE"]].append(row)
    return by_source


def identity(rule: GradeRule) -> dict[str, Any]:
    """The upstream join: rows keyed by their id, by their own scene text, or in the source's order."""
    keyed: dict[str | tuple[str, str], dict[str, Any]] = {}
    scenes: dict[str, list[tuple[str, dict[str, Any]]]] = collections.defaultdict(list)
    ordered: list[dict[str, Any]] = []
    for row in upstream_rows(rule):
        ordered.append(row)
        if rule.shape.endswith("by_id"):
            key = row.get("id")
            if key is None:
                raise ValueError(f"{rule.source} has an upstream row without an id")
            identity_key = (str(key), row["text"].strip()) if rule.build == "alea_gold" else str(key)
            keyed[identity_key] = row
        elif rule.shape.endswith("by_scene"):
            reference = scene_reference(row)
            if reference is not None:
                scenes[probe_text(reference)].append((reference, row))
    return {"keyed": keyed, "ordered": ordered, "scenes": scenes}


def scene_of(task: str) -> str | None:
    """The scene a geometry task states, which is the source's own description after its marker."""
    return scene_after_marker(task) or " ".join(task.split())


def probe_text(task: str) -> str:
    """A distinctive fragment of a task's own text, for checking that a join points at the right row."""
    return " ".join(task.split())[:PROBE_CHARS]


SCENE_MARKER = "Scene:"


def scene_after_marker(text: str) -> str | None:
    """The scene a geometry task states: its own wording after the marker the renderer introduces it with."""
    position = text.rfind(SCENE_MARKER)
    if position < 0:
        return None
    return " ".join(text[position + len(SCENE_MARKER) :].split())


def scene_reference(row: dict[str, Any]) -> str | None:
    for message in row.get("messages") or []:
        if message.get("role") == "user":
            return scene_of(str(message.get("content") or ""))
    if description := row.get("description"):
        return scene_of(description)
    return None


def scene_join(task: str, task_id: str, scenes: dict[str, list[tuple[str, dict[str, Any]]]]) -> dict[str, Any] | None:
    scene = scene_of(task)
    if not scene:
        return None
    possibilities = scenes.get(probe_text(scene), ())
    exact = [row for reference, row in possibilities if reference == scene]
    if exact:
        # The two training files can describe the same geometry with different renderers.
        # Match the original explicit id when available, then use a reference for the exact scene.
        return next((row for row in exact if str(row.get("id")) == task_id), exact[0])
    candidates = [row for reference, row in possibilities if scene.startswith(reference)]
    if len(candidates) > 1 and any(row != candidates[0] for row in candidates[1:]):
        return None
    return candidates[0] if candidates else None


def textual_reference(row: dict[str, Any]) -> str | None:
    """The upstream field that carries the task's own wording, when the source ships one.

    A chat-formatted source keeps the wording in its user turn, introduced by the scene marker; the
    reference is the scene itself, so the marker is stripped on both sides of the join.
    """
    for field in ("prompt", "input", "question", "description", "text"):
        value = row.get(field)
        if isinstance(value, str) and len(value.strip()) > PROBE_CHARS:
            return value
    messages = row.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if isinstance(message, dict) and message.get("role") == "user":
                content = str(message.get("content") or "")
                text = scene_after_marker(content) or content
                if len(text.strip()) > PROBE_CHARS:
                    return text
    return None


def legacy_composition(smiles: str) -> str:
    """Replay the old prompt's formula only to validate the sampled row identity."""
    tokens = re.findall(r"Cl|Br|[BCNOPSFIbcnops]", smiles)
    counts = collections.Counter(atom.upper() if len(atom) == 1 else atom for atom in tokens)
    return "".join(f"{atom}{count if count > 1 else ''}" for atom, count in sorted(counts.items()))


NO_EXTRAS: dict[str, Any] = {
    "ENVIRONMENT": None,
    "VERIFIER_RESOURCES": None,
    "OUTPUT_PATHS": None,
    "ANSWER_TYPE": None,
}


def built_row(pool_row: dict[str, Any], source: str, built: dict[str, Any]) -> dict[str, Any]:
    """One grader row from a builder that also states the row's environment, resources and answer type."""
    return {
        "POOL_TASK_KEY": pool_row["POOL_TASK_KEY"],
        "SOURCE": source,
        "TASK_ID": pool_row["TASK_ID"],
        "GRADER": json.dumps(built["grader"], sort_keys=True),
        "TASK": built["task"],
        "UNGRADEABLE_REASON": None,
        "ENVIRONMENT": json.dumps(built["environment"], sort_keys=True) if built["environment"] else None,
        "VERIFIER_RESOURCES": (
            json.dumps(built["verifier_resources"], sort_keys=True) if built["verifier_resources"] else None
        ),
        "OUTPUT_PATHS": json.dumps(built["output_paths"]) if built["output_paths"] else None,
        "ANSWER_TYPE": built["answer_type"],
    }


def ungradeable(pool_row: dict[str, Any], source: str, reason: str) -> dict[str, Any]:
    return {
        "POOL_TASK_KEY": pool_row["POOL_TASK_KEY"],
        "SOURCE": source,
        "TASK_ID": pool_row["TASK_ID"],
        "GRADER": None,
        "TASK": None,
        "UNGRADEABLE_REASON": reason,
        **NO_EXTRAS,
    }


def graded_rows(rule: GradeRule, rows: list[dict[str, Any]], table: dict[str, Any]) -> tuple[list[dict[str, Any]], dict]:
    """One grader row per pool task of ``rule``'s source, with what the join and the reference imply."""
    out = []
    agree = 0
    stated = 0
    for pool_row in rows:
        if rule.build == THREEJS_SCENE:
            built_scene = threejs_workspace_row(pool_row["TASK"])
            if built_scene is None:
                out.append(ungradeable(pool_row, rule.source, "the row states no scene"))
                continue
            out.append(built_row(pool_row, rule.source, built_scene))
            continue
        if rule.build == LEAN_WORKSPACE:
            built_lean = lean_workspace_row(rule.source, pool_row["TASK"])
            if built_lean is None:
                out.append(ungradeable(pool_row, rule.source, "its theorem does not freeze into a Lean contract"))
                continue
            out.append(built_row(pool_row, rule.source, built_lean))
            continue
        suffix = pool_row["TASK_ID"].split(":", 1)[1]
        if rule.shape.endswith("by_index"):
            index = int(suffix)
            upstream = table["ordered"][index] if 0 <= index < len(table["ordered"]) else None
        elif rule.shape.endswith("by_scene"):
            upstream = scene_join(pool_row["TASK"], suffix, table["scenes"])
        elif rule.build == "alea_gold":
            _, _, text = pool_row["TASK"].partition("\n\n## Text\n")
            upstream = table["keyed"].get((suffix, text.strip()))
        else:
            upstream = table["keyed"].get(suffix)
        if upstream is None:
            out.append(
                {
                    "POOL_TASK_KEY": pool_row["POOL_TASK_KEY"],
                    "SOURCE": rule.source,
                    "TASK_ID": pool_row["TASK_ID"],
                    "GRADER": None,
                    "TASK": None,
                    "UNGRADEABLE_REASON": f"no upstream row for {suffix!r}",
                    **NO_EXTRAS,
                }
            )
            continue
        reference = None if rule.shape.endswith("by_scene") else textual_reference(upstream)
        if reference is not None and probe_text(reference) not in " ".join(pool_row["TASK"].split()):
            raise ValueError(
                f"{pool_row['TASK_ID']} does not carry its upstream row's text; the join is misaligned\n"
                f"pool: {' '.join(pool_row['TASK'].split())[-400:]}\n"
                f"upstream: {' '.join(reference.split())[:400]}"
            )
        if rule.build == "svg_drawing":
            drawing = svg_workspace_row(upstream, pool_row["TASK"])
            if drawing is None:
                out.append(ungradeable(pool_row, rule.source, "the reference declares no SVG canvas"))
            else:
                out.append(built_row(pool_row, rule.source, drawing))
            continue
        built = grader_for(rule, upstream)
        if built is None:
            out.append(
                {
                    "POOL_TASK_KEY": pool_row["POOL_TASK_KEY"],
                    "SOURCE": rule.source,
                    "TASK_ID": pool_row["TASK_ID"],
                    "GRADER": None,
                    "TASK": None,
                    "UNGRADEABLE_REASON": f"the source's own reference cannot check this {rule.build} task",
                    **NO_EXTRAS,
                }
            )
            continue
        grader, repaired = built
        if rule.build == "latex_expression":
            repaired = (
                f"{pool_row['TASK'].rstrip()}\n\nCompile your expression in a small LaTeX document using "
                "`pdflatex` in the workspace. Submit only the verified LaTeX expression."
            )
        if rule.build == "smiles":
            match = re.search(r"composition:\s*(\S+)\s*$", pool_row["TASK"])
            if match is None or match.group(1) != legacy_composition(upstream["smiles"]):
                raise ValueError(f"{pool_row['TASK_ID']} did not match the original sampled SMILES composition")
            stated += 1
            agree += int(match.group(1) == grader["parameters"]["heavy_atom_formula"])
        out.append(
            {
                "POOL_TASK_KEY": pool_row["POOL_TASK_KEY"],
                "SOURCE": rule.source,
                "TASK_ID": pool_row["TASK_ID"],
                "GRADER": json.dumps(grader, sort_keys=True),
                "TASK": repaired,
                "UNGRADEABLE_REASON": None,
                **NO_EXTRAS,
                "ANSWER_TYPE": "json" if grader.get("mode") == "structured_exact" else None,
            }
        )
    return out, {"stated_compositions": stated, "agreeing_compositions": agree}


def per_source(out: str, source: str) -> str:
    """The grader file of one source, beside the combined file the pilot reads."""
    slug = source.lower().replace("/", "_").replace(":", "_").replace(" ", "_")
    return str(StoragePath(out).parent / "graders" / f"{slug}.parquet")


def merge(path: str, rows: list[dict[str, Any]]) -> None:
    """Write one source's grader rows, and rebuild the combined file from every source's own file."""
    schema = pa.schema([(name, pa.string()) for name in COLUMNS])
    destination = StoragePath(path)
    destination.parent.mkdirs()
    with destination.open("wb") as stream:
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), stream)
    combined = destination.parent.parent / StoragePath(COMBINED).name
    everything: list[dict[str, Any]] = []
    for part in sorted(destination.parent.ls(), key=str)[:100]:
        with StoragePath(part).open("rb") as stream:
            everything.extend(pq.read_table(stream).to_pylist())
    with combined.open("wb") as stream:
        pq.write_table(pa.Table.from_pylist(everything, schema=schema), stream)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", default=POOL)
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--report", default=REPORT)
    parser.add_argument("--source", action="append", help="Only these sources; default every rule.")
    arguments = parser.parse_args()
    configure_coreweave_s3()
    rules = [rule for rule in RULES if arguments.source is None or rule.source in arguments.source]
    wanted = frozenset(rule.source for rule in rules)
    pool = pool_rows(arguments.pool, wanted)
    missing = wanted - set(pool)
    if missing:
        raise ValueError(f"the pool has no rows of {sorted(missing)}")
    report: dict[str, Any] = {}
    for rule in rules:
        logger.info("%s: reading its upstream dataset", rule.source)
        try:
            table = (
                identity(rule)
                if rule.build not in (LEAN_WORKSPACE, THREEJS_SCENE)
                else {"keyed": {}, "ordered": [], "scenes": {}}
            )
            built, stats = graded_rows(rule, pool[rule.source], table)
        except ValueError as error:
            # A join this lane cannot verify contributes no graders: a wrong reference would grade the
            # right answer wrong, which is worse than holding the source.
            logger.error("%s: %s", rule.source, error)
            report[rule.source] = {"join_failed": str(error)[:1200]}
            continue
        merge(per_source(arguments.out, rule.source), built)
        graded = sum(1 for row in built if row["GRADER"] is not None)
        report[rule.source] = {
            "pool_rows": len(pool[rule.source]),
            "upstream_rows": len(table["ordered"]),
            "graded": graded,
            "repaired_task_text": sum(1 for row in built if row["TASK"] is not None),
            "ungradeable": len(built) - graded,
            "build": rule.build,
            **stats,
        }
        logger.info("%s: %d graded, %d ungradeable", rule.source, graded, len(built) - graded)
    StoragePath(arguments.report).write_text(
        json.dumps(
            {"pool": arguments.pool, "read_at": datetime.now(UTC).isoformat(), "sources": report},
            indent=1,
            sort_keys=True,
        )
    )
    print(json.dumps(report, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
