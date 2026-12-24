# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind pinned SystemVerilog tasks to privately staged DUT and mutation resources."""

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from marin.rollouts.shards import environment_requirements
from pydantic import TypeAdapter
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from shellbox.image import TaskResource
from taskcompendium.models import GraderMachine, ScriptGrader
from taskcompendium.runtime.resources import inline_resource

from experiments.seed_rollouts.env_blueprints.build_graders import COLUMNS, pool_rows, ungradeable
from experiments.seed_rollouts.modes import SOURCE_MODES, environment_document

SOURCE = "AI-Institute-BSC/SystemVerilog-RL-12k"
INSTRUCTIONS = """

Write your completed testbench to `/workspace/testbench.sv`. Put the testbench module named `{instance}` in
that file. The grader supplies the DUT module `{top_module}`. Use `$fatal` to reject an incorrect DUT and
exit normally when all checks pass. The grader compiles with `iverilog -g2012` and simulates with `vvp`.
"""
DESIGN_BLOCK = re.compile(r"```(?:systemverilog|verilog|sv)\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
MODULE = re.compile(r"(?m)^\s*module\s+(\w+)")
IDENTIFIER = re.compile(r"[a-zA-Z_]\w*")
RESOURCE_ADAPTER = TypeAdapter(tuple[TaskResource, ...])
CHECK = Path(__file__).parent / "graders/verilog_check.py"
GRADER = ScriptGrader(
    argv=("python3", "/tests/grade.py"),
    cwd="/workspace",
    placement=GraderMachine(
        environment=environment_requirements(json.dumps(environment_document(SOURCE_MODES[SOURCE])), None, "/workspace")
    ),
    answer_path=None,
).model_dump_json()


def rows(path: str) -> Iterator[dict[str, Any]]:
    with StoragePath(path).open("rt") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def prompt_design(row: dict[str, Any]) -> str | None:
    """Extract the unmutated DUT when the source includes it in the prompt."""
    designs = [block for block in DESIGN_BLOCK.findall(row["prompt"]) if row["top_module"] in MODULE.findall(block)]
    if len(designs) == 1 and row["instance"] not in MODULE.findall(designs[0]):
        return designs[0]
    return None


def mutation_key(row: dict[str, Any]) -> tuple[str, bytes]:
    """Identify a DUT by its module name and exact supplied mutant population."""
    digests = sorted(hashlib.sha256(variant.encode()).digest() for variant in row["mutations"])
    return row["top_module"], hashlib.sha256(b"".join(digests)).digest()


def reference_designs(upstream: str) -> dict[tuple[str, bytes], str | None]:
    """Index unambiguous DUTs for stimulus-only prompts sharing the exact mutation population."""
    references: dict[tuple[str, bytes], str | None] = {}
    for row in rows(upstream):
        if not row["mutations"] or not (design := prompt_design(row)):
            continue
        key = mutation_key(row)
        if key not in references:
            references[key] = design
        elif references[key] != design:
            references[key] = None
    return references


def grade_rows(upstream: str, pool: str, resource_root: StoragePath) -> Iterator[dict[str, Any]]:
    pool_by_index = {int(row["TASK_ID"].rsplit(":", 1)[1]): row for row in pool_rows(pool, frozenset((SOURCE,)))[SOURCE]}
    references = reference_designs(upstream)
    script = inline_resource("grade.py", CHECK.read_bytes())
    for index, upstream_row in enumerate(rows(upstream)):
        pool_row = pool_by_index.pop(index, None)
        if pool_row is None:
            continue
        prompt = upstream_row["prompt"].strip()
        if pool_row["TASK"].strip() != prompt:
            raise ValueError(f"Pinned source prompt differs from pool task {pool_row['TASK_ID']}")
        top_module, instance = upstream_row["top_module"], upstream_row["instance"]
        mutations = upstream_row["mutations"]
        if not mutations or not all(IDENTIFIER.fullmatch(name) for name in (top_module, instance)):
            yield ungradeable(pool_row, SOURCE, "missing mutants or unsupported module identifier")
            continue
        design = prompt_design(upstream_row) or references.get(mutation_key(upstream_row))
        if design is None:
            yield ungradeable(pool_row, SOURCE, "no golden design for this exact mutation population")
            continue
        case = gzip.compress(
            json.dumps({"golden": design, "instance": instance, "mutations": mutations}).encode(), mtime=0
        )
        document = RESOURCE_ADAPTER.dump_json((script, inline_resource("case.json.gz", case)))
        destination = resource_root / f"{hashlib.sha256(document).hexdigest()}.json"
        destination.write_bytes(document)
        yield {
            "POOL_TASK_KEY": pool_row["POOL_TASK_KEY"],
            "SOURCE": SOURCE,
            "TASK_ID": pool_row["TASK_ID"],
            "GRADER": GRADER,
            "TASK": prompt + INSTRUCTIONS.format(instance=instance, top_module=top_module),
            "UNGRADEABLE_REASON": None,
            "ENVIRONMENT": None,
            "VERIFIER_RESOURCES": str(destination),
            "OUTPUT_PATHS": json.dumps(["/workspace/testbench.sv"]),
            "ANSWER_TYPE": "file",
        }
    if pool_by_index:
        raise ValueError(f"{len(pool_by_index)} pool ids have no row in the pinned source")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--resource-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    output = list(grade_rows(args.upstream, args.pool, StoragePath(args.resource_root)))
    schema = pa.schema([(name, pa.string()) for name in COLUMNS])
    with StoragePath(args.out).open("wb") as handle:
        pq.write_table(pa.Table.from_pylist(output, schema=schema), handle, compression="zstd")
    print(json.dumps(Counter(row["UNGRADEABLE_REASON"] or "bound" for row in output), sort_keys=True))


if __name__ == "__main__":
    main()
