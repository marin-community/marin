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
from dataclasses import dataclass
from enum import StrEnum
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
from experiments.seed_rollouts.env_blueprints.release import grader_rows
from experiments.seed_rollouts.modes import SOURCE_MODES, environment_document

SOURCE = "AI-Institute-BSC/SystemVerilog-RL-12k"
INSTRUCTIONS = """

Write your completed testbench to `/workspace/testbench.sv`. Put the testbench module named `{instance}` in
that file. The grader supplies the DUT module `{top_module}`. Use `$fatal` to reject an incorrect DUT and
exit normally when all checks pass. The grader compiles with `iverilog -g2012` and simulates with `vvp`.
"""
DESIGN_BLOCK = re.compile(r"```(?:systemverilog|verilog|sv)?[ \t]*\n(.*?)```", re.IGNORECASE | re.DOTALL)
MODULE = re.compile(r"(?m)^\s*module\s+(\w+)")
IDENTIFIER = re.compile(r"[a-zA-Z_]\w*")
COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
PORT_SIGNAL = re.compile(r"\.(\w+)\s*\(\s*(\w+)\s*\)")
PORT_LIST = re.compile(r"(?:#\((?P<parameters>(?:[^()]|\([^()]*\))*)\))?\w+\((?P<ports>.*)\);")
ASSIGNMENT = re.compile(r"(?m)(?:^|(?<=;))\s*(?:#\s*\d+\s+)?(\w+)\s*(?:<=|=(?!=))\s*([^;\n]+);")
STIMULUS_CALL = re.compile(r"(?m)(?:^|(?<=;))\s*([A-Za-z_]\w*)\s*\(([^()\n]+)\)\s*;")
INTEGER_LITERAL = re.compile(r"[+-]?(?:[0-9][0-9_]*|'[01]|[0-9]*'[sS]?[bBoOdDhH][0-9a-fA-FxXzZ?_]+)")
MIN_DISTINCT_STIMULI = 4
MIN_SOURCE_DECLARATIONS = 5
MIN_DECLARATIONS_WITH_RANGES = 3
MIN_SOURCE_RANGES = 4
NETLIST_DECLARATION = re.compile(
    r'(?m)^[ \t]*\(\* src = "(?P<file>[^"\n]+):(?P<line>\d+)\.(?P<column>\d+)" \*\)\s*'
    r"(?:\(\*[^*]*\*\)\s*)*(?P<kind>module|input|output|inout|wire|reg)\s+"
    r"(?:\[[^\]\n]+\]\s+)?(?P<name>[A-Za-z_]\w*)\b"
)
GENERATED_NAME = re.compile(r"_\d+_")
SOURCE_ATTRIBUTE = re.compile(r'\bsrc\s*=\s*"([^"\n]+)"')
SOURCE_RANGE = re.compile(r"(\d+)\.(\d+)-(\d+)\.(\d+)")
RTL_LEXEME = re.compile(
    r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/|[\w$]+|'
    r"===|!==|==\?|!=\?|(?:<<<|<<|>>>|>>)=?|<->|\|->|\|=>|->>|->|=>|\*>|"
    r"==|!=|<=|>=|&&&?|\|\||\*\*|::|\+:|-:|\+\+|--|[-+*/%&|^]=|~[&|^]|\^~|##|\S",
    re.DOTALL,
)
SYNTHESIS_COMMENT = re.compile(r"(?i)^(?://|/\*)\s*(?:synthesis|synopsys|translate_|verilator|pragma|cadence)")
MISSING_GOLDEN = "no golden design for this exact mutation population"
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


@dataclass(frozen=True)
class Stimulus:
    wiring: str
    assignments: tuple[tuple[str, str], ...]
    named_ports: tuple[str, ...]
    parameters: str
    port_assignments: tuple[tuple[str, str], ...]
    calls: tuple[tuple[str, tuple[str, ...]], ...]


class CompanionMatch(StrEnum):
    STIMULUS = "stimulus"
    SOURCE_COORDINATES = "source-coordinates"


@dataclass(frozen=True)
class SourceDeclaration:
    name: str
    line: int
    column: int


@dataclass(frozen=True, order=True)
class SourceRange:
    start_line: int
    start_column: int
    end_line: int
    end_column: int


@dataclass(frozen=True)
class SourceLocations:
    declarations: tuple[SourceDeclaration, ...]
    ranges: tuple[SourceRange, ...]


def source_locations(netlist: str, top_module: str) -> SourceLocations | None:
    """Read Yosys's locations for named declarations and expressions in the original source file."""
    declarations = tuple(NETLIST_DECLARATION.finditer(netlist))
    top = next((item for item in declarations if item["kind"] == "module" and item["name"] == top_module), None)
    if top is None:
        return None
    found = {SourceDeclaration(top_module, int(top["line"]), int(top["column"]))}
    for item in declarations:
        if item["file"] != top["file"] or item["kind"] == "module" or GENERATED_NAME.fullmatch(item["name"]):
            continue
        found.add(SourceDeclaration(item["name"], int(item["line"]), int(item["column"])))
    ranges = set()
    for attribute in SOURCE_ATTRIBUTE.findall(netlist):
        for entry in attribute.split("|"):
            file, _, coordinate = entry.rpartition(":")
            if file == top["file"] and (match := SOURCE_RANGE.fullmatch(coordinate)):
                ranges.add(SourceRange(*(int(value) for value in match.groups())))
    if len(found) < MIN_SOURCE_DECLARATIONS and (
        len(found) < MIN_DECLARATIONS_WITH_RANGES or len(ranges) < MIN_SOURCE_RANGES
    ):
        return None
    ordered = tuple(sorted(found, key=lambda item: (item.line, item.column, item.name)))
    return SourceLocations(ordered, tuple(sorted(ranges)))


def has_source_locations(lines: list[str], locations: SourceLocations) -> bool:
    """Check each original location against the same whole identifier in the released RTL."""
    for declaration in locations.declarations:
        if not 1 <= declaration.line <= len(lines):
            return False
        line = lines[declaration.line - 1]
        column = declaration.column - 1
        if not 0 <= column < len(line) or (column and (line[column - 1].isalnum() or line[column - 1] == "_")):
            return False
        match = IDENTIFIER.match(line, column)
        if match is None or match.group() != declaration.name:
            return False
    for location in locations.ranges:
        if not 1 <= location.start_line <= location.end_line <= len(lines):
            return False
        start = lines[location.start_line - 1]
        end = lines[location.end_line - 1]
        column = location.start_column - 1
        if not 0 <= column < len(start) or start[column].isspace() or location.end_column > len(end) + 1:
            return False
    return True


def unique_companion_source(designs: set[str]) -> str | None:
    """Resolve otherwise identical copies of the same RTL separated by comments or whitespace."""
    if len(designs) == 1:
        return next(iter(designs))
    if not designs or any("`" in design or "\\" in design for design in designs):
        return None
    terms = {
        tuple(
            token
            for token in RTL_LEXEME.findall(design)
            if not token.startswith(("//", "/*")) or SYNTHESIS_COMMENT.match(token)
        )
        for design in designs
    }
    return min(designs) if len(terms) == 1 else None


def stimulus(text: str, top_module: str, instance: str) -> Stimulus | None:
    """Identify the bench's DUT wiring and ordered input stimuli."""
    bench = next((block for block in DESIGN_BLOCK.findall(text) if instance in MODULE.findall(block)), None)
    if bench is None and instance in MODULE.findall(text) and "```" not in text:
        bench = text
    if bench is None:
        return None
    bench = COMMENTS.sub("", bench)
    binding = re.search(rf"\b{re.escape(top_module)}\b\s*[^;]+;", bench)
    if binding is None:
        return None
    wiring = "".join(binding.group().split())
    signals = {signal for _, signal in PORT_SIGNAL.findall(wiring)}
    events = tuple((name, "".join(value.split())) for name, value in ASSIGNMENT.findall(bench) if name in signals)
    calls = []
    for name, operands in STIMULUS_CALL.findall(bench):
        values = tuple(operand.strip() for operand in operands.split(","))
        if all(INTEGER_LITERAL.fullmatch(value) for value in values):
            calls.append((name, values))
    if len(set(events)) < MIN_DISTINCT_STIMULI and len(set(calls)) < MIN_DISTINCT_STIMULI:
        return None
    binding = PORT_LIST.fullmatch(wiring[len(top_module) :])
    if binding is None:
        return Stimulus(wiring, events, (), "", (), tuple(calls))
    ports = binding["ports"]
    connections = PORT_SIGNAL.findall(ports)
    if ports != ",".join(f".{port}({signal})" for port, signal in connections):
        return Stimulus(wiring, events, (), "", (), tuple(calls))
    ports_by_signal = {signal: port for port, signal in connections}
    if len(ports_by_signal) != len(connections):
        return Stimulus(wiring, events, (), "", (), tuple(calls))
    return Stimulus(
        wiring,
        events,
        tuple(sorted(ports_by_signal.values())),
        binding["parameters"] or "",
        tuple((ports_by_signal[signal], value) for signal, value in events),
        tuple(calls),
    )


def same_stimulus(expected: Stimulus, observed: Stimulus) -> bool:
    """Check that every released stimulus occurs in order in the validated companion bench."""
    if expected.wiring == observed.wiring:
        required = expected.assignments
        sequence = iter(observed.assignments)
    elif (
        expected.named_ports
        and expected.named_ports == observed.named_ports
        and expected.parameters == observed.parameters
    ):
        required = expected.port_assignments
        sequence = iter(observed.port_assignments)
    else:
        return False
    if len(set(required)) >= MIN_DISTINCT_STIMULI and all(event in sequence for event in required):
        return True
    return len(set(expected.calls)) >= MIN_DISTINCT_STIMULI and expected.calls == observed.calls


def companion_designs(upstream: str, companion: str, missing_indices: set[int]) -> dict[int, str]:
    """Bind exact wiring and stimulus matches to unambiguous companion reference DUTs."""
    wanted: dict[str, list[tuple[int, Stimulus]]] = {}
    for index, row in enumerate(rows(upstream)):
        if index in missing_indices:
            key = row["top_module"], row["instance"]
            if target := stimulus(row["prompt"], *key):
                wanted.setdefault(row["top_module"], []).append((index, target))

    designs: dict[int, set[str]] = {}
    for row in rows(companion):
        key = row["top_module"], row["instance"]
        if row["top_module"] not in wanted or not (bench := stimulus(row["response"].split("</think>")[-1], *key)):
            continue
        if design := prompt_design(row):
            for index, target in wanted[row["top_module"]]:
                if same_stimulus(target, bench):
                    designs.setdefault(index, set()).add(design)

    matched = {index: next(iter(candidates)) for index, candidates in designs.items() if len(candidates) == 1}
    comparable = sum(len(targets) for targets in wanted.values())
    print(
        json.dumps(
            {"comparable_stimulus": comparable, "unique_matches": len(matched), "ambiguous": len(designs) - len(matched)}
        ),
        flush=True,
    )
    return matched


def companion_source_designs(upstream: str, companion: str, missing_indices: set[int]) -> dict[int, str]:
    """Recover a unique released DUT using its original Yosys declaration locations."""
    wanted: dict[str, list[tuple[int, SourceLocations, Stimulus | None]]] = {}
    for index, row in enumerate(rows(upstream)):
        top = row["top_module"]
        if index in missing_indices and (locations := source_locations(row["mutations"][0], top)):
            wanted.setdefault(top, []).append((index, locations, stimulus(row["prompt"], top, row["instance"])))

    candidates: dict[int, set[str]] = {}
    checked_stimuli: dict[int, set[str]] = {}
    for row in rows(companion):
        targets = wanted.get(row["top_module"])
        if not targets or not (design := prompt_design(row)):
            continue
        lines = design.splitlines()
        bench = stimulus(row["response"].split("</think>")[-1], row["top_module"], row["instance"])
        for index, locations, expected in targets:
            if not has_source_locations(lines, locations):
                continue
            candidates.setdefault(index, set()).add(design)
            if expected is not None and bench is not None and same_stimulus(expected, bench):
                checked_stimuli.setdefault(index, set()).add(design)
    result = {}
    for index, matches in candidates.items():
        selected = unique_companion_source(matches) or unique_companion_source(checked_stimuli.get(index, set()))
        if selected is not None:
            result[index] = selected
    print(
        json.dumps(
            {
                "comparable_source_coordinates": sum(len(targets) for targets in wanted.values()),
                "unique_matches": len(result),
                "ambiguous": len(candidates) - len(result),
            }
        ),
        flush=True,
    )
    return result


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


def grade_rows(
    upstream: str,
    pool: str,
    resource_root: StoragePath,
    *,
    companion: str | None,
    previous: str | None,
    companion_match: CompanionMatch,
) -> Iterator[dict[str, Any]]:
    pool_by_index = {int(row["TASK_ID"].rsplit(":", 1)[1]): row for row in pool_rows(pool, frozenset((SOURCE,)))[SOURCE]}
    old = grader_rows(previous, SOURCE) if previous else {}
    if companion:
        missing = {
            index
            for index, row in pool_by_index.items()
            if old[row["POOL_TASK_KEY"]]["UNGRADEABLE_REASON"] == MISSING_GOLDEN
        }
        locate = companion_source_designs if companion_match is CompanionMatch.SOURCE_COORDINATES else companion_designs
        recovered = locate(upstream, companion, missing)
        references = {}
    else:
        references = reference_designs(upstream)
        recovered = {}
    script = inline_resource("grade.py", CHECK.read_bytes())
    for index, upstream_row in enumerate(rows(upstream)):
        pool_row = pool_by_index.pop(index, None)
        if pool_row is None:
            continue
        if companion and index not in recovered:
            yield old[pool_row["POOL_TASK_KEY"]]
            continue
        prompt = upstream_row["prompt"].strip()
        if pool_row["TASK"].strip() != prompt:
            raise ValueError(f"Pinned source prompt differs from pool task {pool_row['TASK_ID']}")
        top_module, instance = upstream_row["top_module"], upstream_row["instance"]
        mutations = upstream_row["mutations"]
        if not mutations or not all(IDENTIFIER.fullmatch(name) for name in (top_module, instance)):
            yield ungradeable(pool_row, SOURCE, "missing mutants or unsupported module identifier")
            continue
        design = recovered.get(index) or prompt_design(upstream_row) or references.get(mutation_key(upstream_row))
        if design is None:
            yield ungradeable(pool_row, SOURCE, MISSING_GOLDEN)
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
    parser.add_argument("--companion", help="Pinned SystemVerilog-Distill JSONL for additional reference bindings.")
    parser.add_argument("--previous", help="Base grader parquet to extend with companion matches.")
    parser.add_argument(
        "--companion-match", type=CompanionMatch, choices=list(CompanionMatch), default=CompanionMatch.STIMULUS
    )
    args = parser.parse_args()
    if bool(args.companion) != bool(args.previous):
        parser.error("--companion and --previous are used together")
    configure_coreweave_s3()
    output = list(
        grade_rows(
            args.upstream,
            args.pool,
            StoragePath(args.resource_root),
            companion=args.companion,
            previous=args.previous,
            companion_match=args.companion_match,
        )
    )
    schema = pa.schema([(name, pa.string()) for name in COLUMNS])
    with StoragePath(args.out).open("wb") as handle:
        pq.write_table(pa.Table.from_pylist(output, schema=schema), handle, compression="zstd")
    print(json.dumps(Counter(row["UNGRADEABLE_REASON"] or "bound" for row in output), sort_keys=True))


if __name__ == "__main__":
    main()
