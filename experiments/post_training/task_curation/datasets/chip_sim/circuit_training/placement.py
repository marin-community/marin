# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The macro-placement problem the circuit_training netlists describe, and its deterministic cost.

A released netlist is a TensorFlow GraphDef text proto. Each ``node`` is a macro, a macro pin, a
standard cell or a port; a net is the ``input`` entry that names the node driving it. Macro pins
carry an offset from their macro's centre, so placement-dependent wirelength follows the pins, not
the macro centres. The cost keeps the three metrics the upstream environment reports — half-perimeter
wirelength over macro and port pins, macro density on a fixed grid, and a routing-congestion proxy
that counts each net's bounding-box cells — and the same module builds the reference placement the
task ships, so the converter and the grader score one definition.
"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Iterator
from dataclasses import dataclass

GRID = 16
"""Cells per side of the density and congestion grids."""
DENSITY_WEIGHT = 1.0
CONGESTION_WEIGHT = 1.0
NET_CAPACITY = 8.0
"""Nets one congestion cell carries before its load counts as excess."""
PLACEMENT_FILE = "/app/placement.csv"
NETLIST_FILE = "/app/netlist.json"
CANDIDATE_CELLS = 24
"""Candidate lattice per side the greedy reference placement searches for each macro."""
SWAP_PASSES = 3
"""Swap passes the reference placement runs over the shelf packing."""

MACRO_KINDS = frozenset({"MACRO"})
PIN_KINDS = frozenset({"MACRO_PIN", "PIN"})
PORT_KINDS = frozenset({"PORT", "IO"})


class NetlistError(ValueError):
    """A released netlist or a submission does not have the expected shape."""


@dataclass(frozen=True)
class Macro:
    name: str
    width: float
    height: float


@dataclass(frozen=True)
class Port:
    name: str
    x: float
    y: float


@dataclass(frozen=True)
class Pin:
    """A macro pin, offset from its macro's centre."""

    name: str
    macro: str
    dx: float
    dy: float


@dataclass(frozen=True)
class Netlist:
    """One released design: its canvas, its macros, its fixed ports and pins, and the nets."""

    design: str
    width: float
    height: float
    macros: tuple[Macro, ...]
    ports: tuple[Port, ...]
    pins: tuple[Pin, ...]
    nets: tuple[tuple[str, str, float], ...]


@dataclass(frozen=True)
class Placed:
    """A macro's lower-left corner in microns."""

    name: str
    x: float
    y: float


@dataclass(frozen=True)
class Cost:
    """The three metrics and the scalar the reward compares."""

    wirelength: float
    density: float
    congestion: float
    total: float

    def as_dict(self) -> dict[str, float]:
        return {
            "wirelength": self.wirelength,
            "density": self.density,
            "congestion": self.congestion,
            "total": self.total,
        }


def _tokens(text: str) -> list[str]:
    tokens: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
        elif char == "#":
            while index < len(text) and text[index] != "\n":
                index += 1
        elif char in "{}:":
            tokens.append(char)
            index += 1
        elif char == '"':
            end = index + 1
            while end < len(text) and text[end] != '"':
                end += 2 if text[end] == "\\" else 1
            tokens.append(text[index : end + 1])
            index = end + 1
        else:
            end = index
            while end < len(text) and not text[end].isspace() and text[end] not in "{}:,#":
                end += 1
            tokens.append(text[index:end])
            index = end
    return tokens


def _value(token: str) -> float | int | str:
    if token.startswith('"'):
        return token[1:-1]
    try:
        return int(token)
    except ValueError:
        return float(token)


def parse_proto(text: str) -> dict[str, list[object]]:
    """Parse protobuf text format into a field-name to repeated-values mapping."""
    tokens = _tokens(text)
    position = 0

    def message() -> dict[str, list[object]]:
        nonlocal position
        fields: dict[str, list[object]] = {}
        while position < len(tokens):
            token = tokens[position]
            if token == "}":
                position += 1
                return fields
            position += 1
            if position < len(tokens) and tokens[position] == ":":
                position += 1
            if position >= len(tokens):
                raise NetlistError(f"Field {token!r} has no value")
            if tokens[position] == "{":
                position += 1
                fields.setdefault(token, []).append(message())
            else:
                fields.setdefault(token, []).append(_value(tokens[position]))
                position += 1
        return fields

    parsed = message()
    if position != len(tokens):
        raise NetlistError("Trailing tokens after the last message")
    return parsed


def _one(fields: dict[str, list[object]], key: str, default: object = None) -> object:
    values = fields.get(key)
    return values[0] if values else default


def _scalar(value_fields: dict[str, list[object]]) -> float | int | str | None:
    for key in ("f", "i", "s", "b", "placeholder", "type"):
        value = _one(value_fields, key)
        if value is not None:
            return value
    return None


def _attributes(node: dict[str, list[object]]) -> dict[str, float | int | str]:
    attributes: dict[str, float | int | str] = {}
    for entry in node.get("attr", []):
        assert isinstance(entry, dict)
        key = _one(entry, "key")
        value = _one(entry, "value")
        if isinstance(key, str) and isinstance(value, dict):
            scalar = _scalar(value)
            if scalar is not None:
                attributes[key] = scalar
    return attributes


def _float(attributes: dict[str, float | int | str], key: str, default: float | None = None) -> float:
    value = attributes.get(key, default)
    if value is None:
        raise NetlistError(f"Node has no {key}")
    return float(value)


def _canvas(text: str, nodes: list[dict[str, list[object]]]) -> tuple[float, float]:
    for line in text.splitlines():
        if "FP bbox:" in line and "{" in line:
            points = line.split("FP bbox:", 1)[1]
            pairs = [part.replace("{", " ").replace("}", " ").split() for part in points.split("}")]
            corners = [tuple(float(value) for value in pair[:2]) for pair in pairs if len(pair) >= 2]
            if len(corners) >= 2:
                return corners[1][0] - corners[0][0], corners[1][1] - corners[0][1]
    edges = [
        _float(_attributes(node), "x", 0.0) + _float(_attributes(node), "width", 0.0) for node in nodes
    ]
    tops = [
        _float(_attributes(node), "y", 0.0) + _float(_attributes(node), "height", 0.0) for node in nodes
    ]
    width, height = max(edges, default=0.0), max(tops, default=0.0)
    if width <= 0 or height <= 0:
        raise NetlistError("The netlist declares no floorplan bounding box")
    return width, height


def read_netlist(text: str, design: str) -> Netlist:
    """Read one released ``netlist.pb.txt`` into the placement problem it states."""
    graph = parse_proto(text)
    nodes = [node for node in graph.get("node", []) if isinstance(node, dict)]
    if not nodes:
        raise NetlistError("The netlist has no nodes")
    width, height = _canvas(text, nodes)
    macros: list[Macro] = []
    ports: list[Port] = []
    pins: list[Pin] = []
    kinds: dict[str, str] = {}
    for index, node in enumerate(nodes):
        name = str(_one(node, "name") or f"node{index}")
        attributes = _attributes(node)
        kind = str(attributes.get("type", "")).upper()
        kinds[name] = kind
        if kind in MACRO_KINDS:
            macros.append(Macro(name, _float(attributes, "width"), _float(attributes, "height")))
        elif kind in PORT_KINDS:
            ports.append(Port(name, _float(attributes, "x", 0.0), _float(attributes, "y", 0.0)))
        elif kind in PIN_KINDS:
            owner = attributes.get("macro_name")
            if isinstance(owner, str) and owner:
                pins.append(Pin(name, owner, _float(attributes, "x_offset", 0.0), _float(attributes, "y_offset", 0.0)))
    if not macros:
        raise NetlistError("The netlist has no macros to place")
    nets = _nets(graph, {macro.name for macro in macros}, {pin.name for pin in pins}, {port.name for port in ports})
    if not nets:
        raise NetlistError("The netlist has no net with both endpoints on a macro or port")
    return Netlist(design, width, height, tuple(macros), tuple(ports), tuple(pins), nets)


def _nets(
    graph: dict[str, list[object]], macros: set[str], pins: set[str], ports: set[str]
) -> tuple[tuple[str, str, float], ...]:
    """One net per driver-sink ``input`` entry whose endpoints are placed by this problem."""
    placed = macros | pins | ports
    nets: list[tuple[str, str, float]] = []
    for node in graph.get("node", []):
        assert isinstance(node, dict)
        name = str(_one(node, "name") or "")
        if name not in placed:
            continue
        for driver in node.get("input", []):
            if isinstance(driver, str) and driver in placed and driver != name:
                nets.append((driver, name, 1.0))
    return tuple(nets)


def _macro_index(netlist: Netlist) -> dict[str, Macro]:
    return {macro.name: macro for macro in netlist.macros}


def _positions(netlist: Netlist, placement: dict[str, Placed]) -> dict[str, tuple[float, float]]:
    """Every placeable endpoint's absolute position for a placement."""
    macros = _macro_index(netlist)
    positions = {port.name: (port.x, port.y) for port in netlist.ports}
    for name, macro in macros.items():
        if name not in placement:
            raise NetlistError(f"Macro {name} has no placement")
        placed = placement[name]
        positions[name] = (placed.x + macro.width / 2.0, placed.y + macro.height / 2.0)
    for pin in netlist.pins:
        if pin.macro not in positions:
            raise NetlistError(f"Pin {pin.name} names a macro that is not placed: {pin.macro}")
        center_x, center_y = positions[pin.macro]
        positions[pin.name] = (center_x + pin.dx, center_y + pin.dy)
    return positions


def _legality(netlist: Netlist, placement: dict[str, Placed]) -> None:
    rectangles: list[tuple[str, float, float, float, float]] = []
    for macro in netlist.macros:
        if macro.name not in placement:
            raise NetlistError(f"Macro {macro.name} is not placed")
        placed = placement[macro.name]
        if (
            placed.x < -1e-6
            or placed.y < -1e-6
            or placed.x + macro.width > netlist.width + 1e-6
            or placed.y + macro.height > netlist.height + 1e-6
        ):
            raise NetlistError(f"Macro {macro.name} lies outside the canvas")
        rectangles.append((macro.name, placed.x, placed.y, macro.width, macro.height))
    rectangles.sort()
    for index, (name, x, y, width, height) in enumerate(rectangles):
        for other, ox, oy, ow, oh in rectangles[index + 1 :]:
            if x < ox + ow and ox < x + width and y < oy + oh and oy < y + height:
                raise NetlistError(f"Macros {name} and {other} overlap")


def cost(
    netlist: Netlist,
    placement: dict[str, Placed],
    weights: tuple[float, float, float] = (1.0, DENSITY_WEIGHT, CONGESTION_WEIGHT),
) -> Cost:
    """Wirelength, density and congestion of a legal placement, and their weighted sum."""
    _legality(netlist, placement)
    positions = _positions(netlist, placement)
    scale = netlist.width + netlist.height
    wirelength_weight, density_weight, congestion_weight = weights
    wirelength = 0.0
    bbox_cells: list[tuple[int, int, int, int]] = []
    for source, target, weight in netlist.nets:
        (sx, sy), (tx, ty) = positions[source], positions[target]
        wirelength += weight * (abs(sx - tx) + abs(sy - ty))
        bbox_cells.append(_bbox_cells(netlist, sx, sy, tx, ty))
    cell_width = netlist.width / GRID
    cell_height = netlist.height / GRID
    coverage = [[0.0] * GRID for _ in range(GRID)]
    for macro in netlist.macros:
        placed = placement[macro.name]
        for column, row, area in _covered_cells(netlist, placed.x, placed.y, macro.width, macro.height):
            coverage[row][column] += area / (cell_width * cell_height)
    density = sum(occupancy * occupancy for line in coverage for occupancy in line) / (GRID * GRID)
    loads = [[0.0] * GRID for _ in range(GRID)]
    for x0, y0, x1, y1 in bbox_cells:
        for row in range(y0, y1 + 1):
            for column in range(x0, x1 + 1):
                loads[row][column] += 1.0 / NET_CAPACITY
    congestion = sum(max(0.0, load - 1.0) ** 2 for line in loads for load in line) / (GRID * GRID)
    total = wirelength_weight * wirelength / scale + density_weight * density + congestion_weight * congestion
    return Cost(wirelength / scale, density, congestion, total)


def _span(low: float, high: float, extent: float) -> range:
    first = max(0, min(GRID - 1, int(low / extent * GRID)))
    last = max(0, min(GRID - 1, math.ceil(high / extent * GRID) - 1))
    return range(min(first, last), max(first, last) + 1)


def _covered_cells(
    netlist: Netlist, x: float, y: float, width: float, height: float
) -> Iterator[tuple[int, int, float]]:
    """Each grid cell the rectangle touches and the rectangle area inside it."""
    cell_width = netlist.width / GRID
    cell_height = netlist.height / GRID
    for column in _span(x, x + width, netlist.width):
        overlap_x = min(x + width, (column + 1) * cell_width) - max(x, column * cell_width)
        for row in _span(y, y + height, netlist.height):
            overlap_y = min(y + height, (row + 1) * cell_height) - max(y, row * cell_height)
            if overlap_x > 0 and overlap_y > 0:
                yield column, row, overlap_x * overlap_y


def _bbox_cells(netlist: Netlist, sx: float, sy: float, tx: float, ty: float) -> tuple[int, int, int, int]:
    x0, x1 = sorted((sx, tx))
    y0, y1 = sorted((sy, ty))
    columns = _span(x0, x1, netlist.width)
    rows = _span(y0, y1, netlist.height)
    return columns.start, rows.start, columns.stop - 1, rows.stop - 1


def _overlaps(macro: Macro, x: float, y: float, others: list[tuple[float, float, float, float]]) -> bool:
    for ox, oy, ow, oh in others:
        if x < ox + ow and ox < x + macro.width and y < oy + oh and oy < y + macro.height:
            return True
    return False


def shelf_placement(netlist: Netlist) -> dict[str, Placed]:
    """Pack the macros into full-width rows in release order, ignoring their nets."""
    placement: dict[str, Placed] = {}
    x = y = 0.0
    row_height = 0.0
    for macro in netlist.macros:
        if x + macro.width > netlist.width:
            x = 0.0
            y += row_height
            row_height = 0.0
        if y + macro.height > netlist.height:
            raise NetlistError("The macros do not fit the canvas in rows")
        placement[macro.name] = Placed(macro.name, x, y)
        x += macro.width
        row_height = max(row_height, macro.height)
    return placement


def _incident(netlist: Netlist) -> dict[str, list[tuple[str, float, float, float]]]:
    """Each macro's incident net endpoints: the other endpoint, the pin offset, and the weight."""
    macros = _macro_index(netlist)
    owner = {pin.name: pin for pin in netlist.pins}
    incident: dict[str, list[tuple[str, float, float, float]]] = {macro.name: [] for macro in netlist.macros}
    for source, target, weight in netlist.nets:
        for here, there in ((source, target), (target, source)):
            pin = owner.get(here)
            if pin is None:
                continue
            incident[pin.macro].append((there, pin.dx, pin.dy, weight))
    return incident


def reference_placement(netlist: Netlist) -> dict[str, Placed]:
    """The reference answer: the cheapest of a connectivity-ordered placement and a swapped shelf.

    Both candidates are legal by construction and neither is scored against the released starting
    coordinates, so the target the converter records compares like with like: a submission has to
    beat a placement that already orders macros by connectivity or swaps equal-sized macros toward
    shorter nets.
    """
    candidates = [shelf_placement(netlist), _greedy_placement(netlist), _swapped_placement(netlist)]
    return min(candidates, key=lambda placement: cost(netlist, placement).total)


def _greedy_placement(netlist: Netlist) -> dict[str, Placed]:
    """Place the best-connected macro first at each step, at its cheapest free lattice position."""
    incident = _incident(netlist)
    positions: dict[str, tuple[float, float]] = {port.name: (port.x, port.y) for port in netlist.ports}
    placement: dict[str, Placed] = {}
    rectangles: list[tuple[float, float, float, float]] = []
    for macro in sorted(netlist.macros, key=lambda item: (-len(incident[item.name]), item.name)):
        best: tuple[float, float, float] | None = None
        for column in range(CANDIDATE_CELLS):
            for row in range(CANDIDATE_CELLS):
                x = column * netlist.width / CANDIDATE_CELLS
                y = row * netlist.height / CANDIDATE_CELLS
                if x + macro.width > netlist.width or y + macro.height > netlist.height:
                    continue
                if _overlaps(macro, x, y, rectangles):
                    continue
                anchor = _anchor(incident[macro.name], positions, macro, x, y)
                if best is None or anchor < best[0]:
                    best = (anchor, x, y)
        if best is None:
            raise NetlistError(f"No legal position is left for {macro.name}")
        _, x, y = best
        placement[macro.name] = Placed(macro.name, x, y)
        rectangles.append((x, y, macro.width, macro.height))
        positions[macro.name] = (x + macro.width / 2.0, y + macro.height / 2.0)
    return placement


def _swapped_placement(netlist: Netlist) -> dict[str, Placed]:
    """Swap equal-sized macros of the shelf packing while the swaps shorten the nets."""
    placement = shelf_placement(netlist)
    macros = _macro_index(netlist)
    pairs = [
        (first.name, second.name)
        for index, first in enumerate(netlist.macros)
        for second in netlist.macros[index + 1 :]
        if first.width == second.width and first.height == second.height
    ]
    for _ in range(SWAP_PASSES):
        current = _wirelength(netlist, _positions(netlist, placement))
        improved = False
        for first, second in pairs:
            trial = dict(placement)
            trial[first], trial[second] = Placed(first, placement[second].x, placement[second].y), Placed(
                second, placement[first].x, placement[first].y
            )
            if _wirelength(netlist, _positions(netlist, trial)) < current - 1e-9:
                placement = trial
                current = _wirelength(netlist, _positions(netlist, placement))
                improved = True
        if not improved:
            break
    return placement


def _wirelength(netlist: Netlist, positions: dict[str, tuple[float, float]]) -> float:
    return sum(
        weight * (abs(positions[source][0] - positions[target][0]) + abs(positions[source][1] - positions[target][1]))
        for source, target, weight in netlist.nets
    )


def _anchor(
    incident: list[tuple[str, float, float, float]],
    positions: dict[str, tuple[float, float]],
    macro: Macro,
    x: float,
    y: float,
) -> float:
    center = (x + macro.width / 2.0, y + macro.height / 2.0)
    return sum(
        weight * (abs(center[0] + dx - positions[other][0]) + abs(center[1] + dy - positions[other][1]))
        for other, dx, dy, weight in incident
        if other in positions
    )


def parse_placement(text: str, netlist: Netlist) -> dict[str, Placed]:
    """Read a submission's ``name,x,y`` rows, rejecting unknown, repeated and missing macros."""
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None or [name.strip() for name in reader.fieldnames] != ["name", "x", "y"]:
        raise NetlistError("The placement file needs a header row: name,x,y")
    movable = {macro.name for macro in netlist.macros}
    placement: dict[str, Placed] = {}
    for row in reader:
        name = (row.get("name") or "").strip()
        if not name:
            continue
        if name not in movable:
            raise NetlistError(f"{name} is not a macro of this design")
        if name in placement:
            raise NetlistError(f"{name} is placed twice")
        try:
            x, y = float(row.get("x") or ""), float(row.get("y") or "")
        except ValueError as error:
            raise NetlistError(f"{name} has a non-numeric position") from error
        placement[name] = Placed(name, x, y)
    missing = sorted(movable - set(placement))
    if missing:
        raise NetlistError(f"{len(missing)} macros are not placed, starting with {missing[0]}")
    return placement


def reference_csv(placement: dict[str, Placed]) -> str:
    """A submission file for ``placement``, ordered by macro name."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["name", "x", "y"])
    for name in sorted(placement):
        writer.writerow([name, f"{placement[name].x:.4f}", f"{placement[name].y:.4f}"])
    return buffer.getvalue()


def reward(total: float, baseline: float, target: float) -> float:
    """The share of the baseline-to-reference improvement a placement keeps, clamped to [0, 1]."""
    if not target < baseline:
        raise NetlistError("The reference placement is not better than the baseline")
    return min(1.0, max(0.0, (baseline - total) / (baseline - target)))
