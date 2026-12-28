# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Records derived from NYU-MLDA/OpenABC's released initial netlists.

OpenABC-D synthesized 29 open-source hardware IPs with 1500 random 20-step ABC recipes. The
repository ships each design's initial netlist under ``bench_openabcd/<design>_orig.bench``; the
1.4 TB of intermediate AIGs and the released QoR tables live in the NYU archive and are never
staged. Each retained design yields a LUT-6 size task and a logic-depth task whose label is the
initial netlist's own measured structure.

Only the standard library is imported here: the reader also runs inside the chip image during
in-region grader validation.
"""

import re
from dataclasses import dataclass
from pathlib import Path

REPO = "NYU-MLDA/OpenABC"
COMMIT = "ecd7dde67740556eaf842ccab4dc941c348ad8f6"
ARCHIVE_URL = f"https://github.com/{REPO}/archive/{COMMIT}.tar.gz"
BENCH_DIRECTORY = "bench_openabcd"
BENCH_SUFFIX = "_orig.bench"
NETLIST_LIMIT_BYTES = 800_000
"""A row's verifier resources must stay inside the task resource budget, so larger initial netlists
(the 1 MB to 20 MB designs) are left to the release archive rather than shipped in a task."""
METRICS = ("size", "depth")
IMPROVEMENT_PERCENT = 10
GATE = re.compile(r"^(\S+)\s*=\s*([A-Za-z0-9_]+)\s*\(([^)]*)\)\s*$")
CONSTANT = re.compile(r"^(?:[01]|1'[bdho][01])$")
"""A BENCH constant operand, which has depth zero and needs no declaration."""


@dataclass(frozen=True)
class Summary:
    """Structural facts of one BENCH netlist."""

    inputs: int
    outputs: int
    gates: int
    depth: int

    @property
    def label(self) -> str:
        return f"{self.inputs} inputs, {self.outputs} outputs, {self.gates} gates, logic depth {self.depth}"


def summary(text: str) -> Summary:
    """Read a BENCH netlist's declared interface and compute its gate count and logic depth."""
    inputs: list[str] = []
    outputs: list[str] = []
    depth: dict[str, int] = {}
    gates = 0
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(".inputs"):
            inputs.extend(line.split()[1:])
            depth.update({name: 0 for name in line.split()[1:]})
            continue
        if line.startswith(".outputs"):
            outputs.extend(line.split()[1:])
            continue
        if line.startswith("INPUT(") and line.endswith(")"):
            name = line[len("INPUT(") : -1].strip()
            inputs.append(name)
            depth[name] = 0
            continue
        if line.startswith("OUTPUT(") and line.endswith(")"):
            outputs.append(line[len("OUTPUT(") : -1].strip())
            continue
        match = GATE.match(line)
        if match is None:
            raise ValueError(f"unrecognized BENCH line: {raw[:80]!r}")
        lhs, _, arguments = match.groups()
        fanin = [argument.strip() for argument in arguments.split(",") if argument.strip()]
        if not fanin:
            raise ValueError(f"gate with no operands: {line}")
        missing = [operand for operand in fanin if operand not in depth and CONSTANT.match(operand) is None]
        if missing:
            raise ValueError(f"gate {lhs} reads an unassigned or cyclic signal: {missing}")
        depth[lhs] = 1 + max(depth.get(operand, 0) for operand in fanin)
        gates += 1
    return Summary(
        inputs=len(inputs),
        outputs=len(outputs),
        gates=gates,
        depth=max((depth[signal] for signal in outputs if signal in depth), default=0),
    )


def prompt(name: str, facts: Summary, metric: str) -> str:
    """The solver prompt for one design and one metric."""
    target = (
        f"reduce the LUT-6 count by at least {IMPROVEMENT_PERCENT}%"
        if metric == "size"
        else f"reduce the logic depth (levels after LUT-6 mapping) by at least {IMPROVEMENT_PERCENT}%"
    )
    return f"""\
You are optimizing one open-source hardware design from OpenABC-D with ABC, the logic synthesis
tool. OpenABC-D synthesized each design with 1500 random 20-step recipes against this same initial
netlist; your job is to find a recipe that beats the initial netlist.

Design: `{name}`. Its initial netlist is hidden, but its structure is {facts.label}.

Goal: {target} while preserving the design's function exactly. The grader reads your ABC command
script, runs it on the initial BENCH netlist after `strash`, checks the result equivalent to the
initial netlist, and maps both netlists to 6-input LUTs with `if -K 6`. A result that is not
equivalent, does not map, or improves the target metric by less than {IMPROVEMENT_PERCENT}% scores 0.

Reply with one fenced ```text (or ```abc) block holding ABC commands, one per line. The grader
already reads the BENCH netlist and strashes it, so do not use `read`, `read_aiger`, `read_bench`,
`write`, `write_aiger`, `write_bench`, `source`, `quit`, `echo`, or the `&` command family. Use
core ABC commands such as `balance`, `rewrite`, `rewrite -z`, `refactor`, `refactor -z`, `dc2`,
`fraig`, `resub` and `map`; the installed `yosys-abc` may not provide `abc.rc` script aliases such
as `resyn2`, so write the sequence out. Do not restate the commands in prose.
"""


def record(name: str, data: bytes, facts: Summary, metric: str) -> dict:
    """One row for one metric; the netlist bytes ship as a verifier resource, not in the prompt."""
    return {
        "id": f"{name}:{metric}",
        "name": name,
        "metric": metric,
        "summary": facts.label,
        "inputs": facts.inputs,
        "outputs": facts.outputs,
        "gates": facts.gates,
        "depth": facts.depth,
        "prompt": prompt(name, facts, metric),
        "netlist": data,
    }


def read_records(root: Path) -> list[dict]:
    """Every initial netlist inside the size limit, as one size row and one depth row each."""
    directory = root / BENCH_DIRECTORY
    if not directory.is_dir():
        raise ValueError(f"OpenABC tree has no {BENCH_DIRECTORY} directory: {root}")
    rows = []
    for path in sorted(directory.glob(f"*{BENCH_SUFFIX}")):
        data = path.read_bytes()
        if len(data) > NETLIST_LIMIT_BYTES:
            continue
        facts = summary(data.decode("utf-8"))
        name = path.name[: -len(BENCH_SUFFIX)]
        for metric in METRICS:
            if metric == "depth" and facts.depth <= 1:
                continue
            rows.append(record(name, data, facts, metric))
    return rows


def config(name: str, metric: str) -> dict:
    """The grader's hidden configuration for one row; the netlist is a separate resource."""
    return {"name": name, "metric": metric, "improvement_percent": IMPROVEMENT_PERCENT}

