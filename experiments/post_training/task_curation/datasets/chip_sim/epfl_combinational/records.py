# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Records derived from lsils/benchmarks, the EPFL combinational benchmark suite.

Each record is one combinational circuit's netlist (``arithmetic/*.aig`` and
``random_control/*.aig``) with the structural label the task compares a synthesis result against:
input count, output count, AND count and logic depth read from the netlist itself. The suite's
``.aig`` files use the AIGER header and ASCII output literals, then a compact binary AND table; the
reader also accepts the fully ASCII and fixed-width binary AIGER layouts. Only the standard
library is imported: the reader also runs inside the chip image during grader validation.
"""

from dataclasses import dataclass
from pathlib import Path

REPO = "lsils/benchmarks"
COMMIT = "82d8cc6910419298e713a46644ed59fd3df53038"
ARCHIVE_URL = f"https://github.com/{REPO}/archive/{COMMIT}.tar.gz"
GROUPS = ("arithmetic", "random_control")
METRICS = ("size", "depth")
SUITE_NAME = "EPFL combinational benchmark suite"
CIRCUIT_DESCRIPTION = (
    "a combinational circuit distributed as an AIGER netlist, with no registers, that the "
    "suite intends to be synthesized from a deliberately sub-optimal initial implementation"
)


@dataclass(frozen=True)
class Summary:
    """Structural facts read from one AIGER netlist."""

    inputs: int
    outputs: int
    ands: int
    depth: int

    @property
    def label(self) -> str:
        return f"{self.inputs} inputs, {self.outputs} outputs, {self.ands} AND gates"


def _varint(data: bytes, index: int) -> tuple[int, int]:
    """One unsigned little-endian base-128 integer and the index after it."""
    value = 0
    shift = 0
    while True:
        if index >= len(data):
            raise ValueError("truncated varint in the AIGER AND table")
        byte = data[index]
        index += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, index
        shift += 7


def _mixed_table(body: bytes, inputs: int, outputs: int, ands: int) -> tuple[list[int], list[tuple[int, int]]]:
    """ASCII output literals followed by a varint-delta binary AND table, as the suite distributes."""
    index = 0
    keys = []
    for _ in range(outputs):
        while index < len(body) and body[index] in b" \t\r\n":
            index += 1
        start = index
        if index < len(body) and body[index : index + 1] == b"-":
            index += 1
        while index < len(body) and 48 <= body[index] <= 57:
            index += 1
        if index == start:
            raise ValueError("an AIGER output literal is not an ASCII integer")
        keys.append(int(body[start:index]))
    # Each ASCII output literal is one line; the binary AND table starts right after that newline.
    if body[index : index + 2] == b"\r\n":
        index += 2
    elif body[index : index + 1] == b"\n":
        index += 1
    pairs = []
    for gate in range(ands):
        lhs = 2 * (inputs + gate + 1)
        delta0, index = _varint(body, index)
        delta1, index = _varint(body, index)
        if delta0 == 0 or delta0 > lhs:
            raise ValueError("AIGER delta0 is out of range for gate literal")
        rhs0 = lhs - delta0
        if delta1 > rhs0:
            raise ValueError("AIGER delta1 is out of range for rhs0")
        rhs1 = rhs0 - delta1
        pairs.append((rhs0, rhs1))
    trailing = body[index:].strip()
    if trailing and not all(32 <= byte < 127 or byte in (0, 9, 10, 13) for byte in trailing):
        raise ValueError("binary bytes follow the AIGER AND table")
    return keys, pairs


def _ascii_table(body: bytes, _inputs: int, outputs: int, ands: int) -> tuple[list[int], list[tuple[int, int]]]:
    """A fully ASCII AIGER body: output literals then ``lhs rhs0 rhs1`` gate lines."""
    tokens = body.split()
    needed = outputs + 3 * ands
    if len(tokens) < needed:
        raise ValueError("AIGER body is shorter than its header declares")
    values = [int(token) for token in tokens[:needed]]
    gates = [(values[outputs + 3 * index + 1], values[outputs + 3 * index + 2]) for index in range(ands)]
    return values[:outputs], gates


def _binary_table(body: bytes, _inputs: int, outputs: int, ands: int) -> tuple[list[int], list[tuple[int, int]]]:
    """A fixed-width binary AIGER body: 32-bit big-endian output literals then AND literal pairs."""
    if len(body) < 4 * (outputs + 2 * ands):
        raise ValueError("AIGER body is shorter than its header declares")
    keys = [int.from_bytes(body[4 * index : 4 * index + 4]) for index in range(outputs)]
    base = 4 * outputs
    gates = [
        (
            int.from_bytes(body[base + 8 * index : base + 8 * index + 4]),
            int.from_bytes(body[base + 8 * index + 4 : base + 8 * index + 8]),
        )
        for index in range(ands)
    ]
    return keys, gates


def _table(body: bytes, inputs: int, outputs: int, ands: int) -> tuple[list[int], list[tuple[int, int]]]:
    """Output literals and the AND gates, trying each AIGER layout the suite and its tools use."""
    attempts = [_ascii_table, _binary_table]
    if body[:1] in b"0123456789-":
        attempts.insert(0, _mixed_table)
    errors = []
    for attempt in attempts:
        try:
            keys, gates = attempt(body, inputs, outputs, ands)
        except ValueError as error:
            errors.append(f"{attempt.__name__}: {error}")
            continue
        if all(lhs >> 1 <= inputs + index and rhs >> 1 <= inputs + index for index, (lhs, rhs) in enumerate(gates)):
            return keys, gates
        errors.append(f"{attempt.__name__}: AND table is not topologically ordered")
    raise ValueError("; ".join(errors))


def summary(data: bytes) -> Summary:
    """Read an AIGER header and its AND table, and return its structural facts."""
    header, _, body = data.partition(b"\n")
    fields = header.split()
    if len(fields) != 6 or fields[0] not in {b"aig", b"aag"}:
        raise ValueError(f"not an AIGER netlist: {header[:40]!r}")
    maximum, inputs, latches, outputs, ands = (int(field) for field in fields[1:])
    if latches:
        raise ValueError(f"a combinational circuit has no latches: {latches}")
    keys, gates = _table(body, inputs, outputs, ands)
    depth = [0] * (maximum + 1)
    for index, (lhs, rhs) in enumerate(gates):
        node = inputs + index + 1
        depth[node] = 1 + max(depth[lhs >> 1], depth[rhs >> 1])
    return Summary(inputs=inputs, outputs=outputs, ands=ands, depth=max((depth[key >> 1] for key in keys), default=0))


def prompt(name: str, group: str, facts: Summary, metric: str) -> str:
    """The solver prompt for one circuit and one metric."""
    target = (
        "strictly reduce the LUT-6 count"
        if metric == "size"
        else "strictly reduce the logic depth (levels after LUT-6 mapping)"
    )
    return f"""\
You are optimizing one circuit from the {SUITE_NAME} with ABC, the logic synthesis tool.

Circuit: `{name}` (group `{group}`), {CIRCUIT_DESCRIPTION}. Its initial netlist is hidden, but its
structure is {facts.label}.

Goal: {target} while preserving the circuit's function exactly. The grader reads your ABC command
script, runs it on the initial netlist, checks the result equivalent to the initial netlist, and maps
both the initial and the optimized netlists to 6-input LUTs with ABC's `if -K 6`. A result that is
not equivalent, does not map, or does not improve the target metric scores 0.

Reply with one fenced ```text (or ```abc) block holding ABC commands, one per line. The grader
already reads the netlist and strashes it, so do not use `read`, `read_aiger`, `read_bench`,
`write`, `write_aiger`, `write_bench`, `source`, `quit`, `echo`, or the `&` command family. Use
core ABC commands such as `balance`, `rewrite`, `rewrite -z`, `refactor`, `refactor -z`, `dc2`,
`fraig`, `resub` and `map`; the installed `yosys-abc` may not provide `abc.rc` script aliases such
as `resyn2`, so write the sequence out. Do not restate the commands in prose.
"""


def record(group: str, name: str, data: bytes, facts: Summary, metric: str) -> dict:
    """One row for one metric; the netlist bytes stay out of the row and ship as a verifier resource."""
    return {
        "id": f"{group}:{name}:{metric}",
        "name": name,
        "group": group,
        "metric": metric,
        "summary": facts.label,
        "inputs": facts.inputs,
        "outputs": facts.outputs,
        "ands": facts.ands,
        "depth": facts.depth,
        "prompt": prompt(name, group, facts, metric),
        "netlist": data,
    }


def read_records(root: Path) -> list[dict]:
    """Every circuit of the pinned suite, as one size row and one depth row each."""
    rows = []
    for group in GROUPS:
        directory = root / group
        if not directory.is_dir():
            raise ValueError(f"benchmark tree has no {group} directory: {root}")
        for path in sorted(directory.glob("*.aig")):
            data = path.read_bytes()
            facts = summary(data)
            for metric in METRICS:
                if metric == "depth" and facts.depth <= 1:
                    continue
                rows.append(record(group, path.stem, data, facts, metric))
    return rows


def config(name: str, metric: str) -> dict:
    """The grader's hidden configuration for one row; the netlist is a separate resource."""
    return {"name": name, "metric": metric}
