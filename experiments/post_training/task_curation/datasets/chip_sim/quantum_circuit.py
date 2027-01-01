# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The circuit-program answer contract shared by the quantum-simulator sources.

A solver replies with one fenced Python block that defines ``build()`` and returns a circuit
program: a list of instructions over the small gate set below. The grader validates the program,
runs the candidate's ``build()`` in a child process, and simulates the program with its source's
simulator (Qiskit Aer or PennyLane's ``default.qubit``). Nothing but plain JSON-shaped data crosses
from the child, so the verdict is computed from the program, never from the candidate's process.

Instruction set, with wires numbered from zero::

    ["h", wire]                     ["x", wire]      ["y", wire]      ["z", wire]
    ["s", wire]                     ["sdg", wire]    ["t", wire]      ["tdg", wire]
    ["rx", theta, wire]             ["ry", theta, wire]               ["rz", theta, wire]
    ["u", theta, phi, lam, wire]    ["cp", theta, control, target]
    ["cx", control, target]         ["cz", control, target]
    ["swap", wire, wire]            ["ccx", control, control, target]
"""

import json
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

PROGRAM_CONTRACT = """
Reply with exactly one fenced Python block that defines `build`:

```python
def build():
    return [["h", 0], ["cx", 0, 1]]
```

`build()` returns a circuit program: a list of instructions from this set, with wires numbered from
zero. Gate angles are radians.

    ["h", wire]              ["x", wire]        ["y", wire]        ["z", wire]
    ["s", wire]              ["sdg", wire]      ["t", wire]        ["tdg", wire]
    ["rx", theta, wire]      ["ry", theta, wire]                    ["rz", theta, wire]
    ["u", theta, phi, lam, wire]  ["cp", theta, control, target]
    ["cx", control, target]  ["cz", control, target]
    ["swap", wire, wire]     ["ccx", control, control, target]

Do not include measurements; the grader measures. Use only wires below the circuit width it states.
"""

SINGLE_QUBIT_GATES = frozenset({"h", "x", "y", "z", "s", "sdg", "t", "tdg"})
PARAMETERIZED_GATES = frozenset({"rx", "ry", "rz"})
CONTROLLED_GATES = frozenset({"cx", "cz"})
THREE_WIRE_GATES = frozenset({"swap"})
THREE_QUBIT_GATES = frozenset({"ccx"})
ARITY = {
    **dict.fromkeys(SINGLE_QUBIT_GATES, 2),
    **dict.fromkeys(PARAMETERIZED_GATES, 3),
    **dict.fromkeys(CONTROLLED_GATES, 3),
    **dict.fromkeys(THREE_WIRE_GATES, 3),
    **dict.fromkeys(THREE_QUBIT_GATES, 4),
    "u": 5,
    "cp": 4,
}

CHILD_TIMEOUT_SECONDS = 30.0
STATE_TOLERANCE = 1e-6
UNITARY_TOLERANCE = 1e-6
EXPECTATION_TOLERANCE = 1e-6

_CHILD_HARNESS = """
import json
import sys

directory = sys.argv[1]
sys.path.insert(0, directory)
import candidate

program = candidate.build()
print(json.dumps(program, allow_nan=False))
"""


class InvalidProgram(ValueError):
    """A candidate circuit program does not follow the documented instruction set."""


def extract_python_block(reply: str) -> str | None:
    """The last fenced Python block in a reply, or the whole reply when it fences nothing."""
    blocks: list[str] = []
    lines = reply.splitlines()
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if stripped.startswith("```") and stripped.lstrip("`").strip().lower() in {"", "python", "py"}:
            index += 1
            block: list[str] = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                block.append(lines[index])
                index += 1
            blocks.append("\n".join(block))
        index += 1
    if blocks:
        return blocks[-1]
    return reply if "def build" in reply else None


def run_build(code: str) -> Any:
    """Run the candidate's ``build()`` in a child interpreter and return its JSON value.

    A candidate that does not define ``build``, raises, or exceeds the timeout returns ``None``;
    the caller scores that as zero rather than as an infrastructure error.
    """
    with tempfile.TemporaryDirectory(prefix="quantum-candidate-") as directory:
        Path(directory, "candidate.py").write_text(code, encoding="utf-8")
        try:
            completed = subprocess.run(
                [sys.executable, "-c", _CHILD_HARNESS, directory],
                capture_output=True,
                timeout=CHILD_TIMEOUT_SECONDS,
                text=True,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None
        if completed.returncode != 0:
            return None
        try:
            return json.loads(completed.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            return None


def _angles_and_wires(name: str, operands: Sequence[Any]) -> tuple[Sequence[Any], Sequence[Any]]:
    """The angle operands and the wire operands of one instruction."""
    if name in SINGLE_QUBIT_GATES:
        return (), operands
    if name in PARAMETERIZED_GATES or name == "cp":
        return operands[:1], operands[1:]
    if name == "u":
        return operands[:3], operands[3:]
    return (), operands


def validate_program(program: Any, n_qubits: int) -> list[list[Any]]:
    """Check a candidate program against the documented instruction set."""
    if not isinstance(program, list):
        raise InvalidProgram("A circuit program is a list of instructions")
    instructions: list[list[Any]] = []
    for instruction in program:
        if not isinstance(instruction, list) or not instruction:
            raise InvalidProgram(f"Each instruction is a nonempty list: {instruction!r}")
        name = instruction[0]
        if not isinstance(name, str) or name not in ARITY:
            raise InvalidProgram(f"Unknown gate {name!r}")
        if len(instruction) != ARITY[name]:
            raise InvalidProgram(f"Gate {name!r} takes {ARITY[name] - 1} operands: {instruction!r}")
        angles, wires = _angles_and_wires(name, instruction[1:])
        for angle in angles:
            if not isinstance(angle, int | float) or isinstance(angle, bool) or not np.isfinite(angle):
                raise InvalidProgram(f"Gate {name!r} takes finite numeric angles: {instruction!r}")
        for wire in wires:
            if not isinstance(wire, int) or isinstance(wire, bool):
                raise InvalidProgram(f"Gate {name!r} names integer wires: {instruction!r}")
            if not 0 <= wire < n_qubits:
                raise InvalidProgram(f"Wire {wire} is outside the {n_qubits}-wire circuit: {instruction!r}")
        if name == "ccx" and len({wires[0], wires[1]}) != 2:
            raise InvalidProgram("A Toffoli's two controls are distinct wires")
        if name in CONTROLLED_GATES | THREE_WIRE_GATES | {"cp"} and wires[0] == wires[1]:
            raise InvalidProgram(f"Gate {name!r} names two distinct wires: {instruction!r}")
        instructions.append(list(instruction))
    return instructions


def as_complex(pairs: Sequence[Sequence[float]]) -> np.ndarray:
    """A JSON complex array (``[[real, imaginary], ...]``) as a numpy array."""
    values = np.asarray(pairs, dtype=float)
    if values.shape[-1] != 2:
        raise ValueError("A complex value is a [real, imaginary] pair")
    return values[..., 0] + 1j * values[..., 1]


def complex_pairs(values: np.ndarray) -> list[Any]:
    """A numpy array of complex values as JSON-compatible ``[real, imaginary]`` pairs."""
    values = np.asarray(values, dtype=complex)
    return [[float(value.real), float(value.imag)] for value in values.reshape(-1)]


def state_fidelity(target: np.ndarray, candidate: np.ndarray) -> float:
    """``|<target|candidate>|^2``, with zero for a candidate of the wrong shape or norm."""
    target = np.asarray(target, dtype=complex).reshape(-1)
    candidate = np.asarray(candidate, dtype=complex).reshape(-1)
    if target.shape != candidate.shape:
        return 0.0
    norm = np.linalg.norm(candidate)
    if not np.isfinite(norm) or norm == 0.0:
        return 0.0
    overlap = abs(np.vdot(target, candidate)) ** 2 / (norm**2)
    return float(min(max(overlap, 0.0), 1.0))


def unitary_fidelity(target: np.ndarray, candidate: np.ndarray) -> float:
    """The phase-insensitive fidelity ``|Tr(target^dagger candidate) / d|^2`` of two unitaries."""
    target = np.asarray(target, dtype=complex)
    candidate = np.asarray(candidate, dtype=complex)
    if target.shape != candidate.shape:
        return 0.0
    dimension = target.shape[0]
    overlap = abs(np.trace(target.conj().T @ candidate)) / dimension
    return float(min(max(overlap**2, 0.0), 1.0))


def pauli_matrix(terms: Sequence[Sequence[Any]], n_qubits: int) -> np.ndarray:
    """The matrix of a weighted sum of Pauli words, each written over ``n_qubits``."""
    paulis = {
        "I": np.eye(2, dtype=complex),
        "X": np.array([[0, 1], [1, 0]], dtype=complex),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
        "Z": np.array([[1, 0], [0, -1]], dtype=complex),
    }
    matrix = np.zeros((2**n_qubits, 2**n_qubits), dtype=complex)
    for word, coefficient in terms:
        if len(word) != n_qubits or any(letter not in paulis for letter in word):
            raise ValueError(f"A Pauli word must name one letter per qubit: {word!r}")
        term = np.array([[1.0]], dtype=complex)
        for letter in word:
            term = np.kron(term, paulis[letter])
        matrix += float(coefficient) * term
    return matrix


def expectation_value(terms: Sequence[Sequence[Any]], state: np.ndarray, n_qubits: int) -> float:
    """``<state|H|state>`` for the Hamiltonian ``terms`` and a normalized statevector."""
    state = np.asarray(state, dtype=complex).reshape(-1)
    norm = np.linalg.norm(state)
    if norm == 0.0:
        raise ValueError("A zero statevector has no expectation value")
    state = state / norm
    return float(np.real(state.conj() @ pauli_matrix(terms, n_qubits) @ state))


def bit_reversal(n_qubits: int) -> np.ndarray:
    """The permutation that reads a little-endian basis index as a wire-zero-first one.

    Qiskit's statevector index adds wire ``w`` at ``2**w``, so its amplitudes read wire zero as
    the least significant bit while the catalog's targets read it as the most significant.
    """
    width = 2**n_qubits
    return np.array([int(format(index, f"0{n_qubits}b")[::-1], 2) for index in range(width)], dtype=int)


def from_little_endian_state(values: np.ndarray, n_qubits: int) -> np.ndarray:
    """A little-endian library statevector rewritten with wire zero the most significant bit."""
    return np.asarray(values, dtype=complex).reshape(-1)[bit_reversal(n_qubits)]


def from_little_endian_matrix(matrix: np.ndarray, n_qubits: int) -> np.ndarray:
    """A little-endian library unitary rewritten with wire zero the most significant bit."""
    order = bit_reversal(n_qubits)
    return np.asarray(matrix, dtype=complex)[np.ix_(order, order)]


def basis_state(bits: str) -> np.ndarray:
    """The computational basis statevector for a bitstring read least-significant bit first."""
    index = sum(1 << position for position, bit in enumerate(reversed(bits)) if bit == "1")
    vector = np.zeros(2 ** len(bits), dtype=complex)
    vector[index] = 1.0
    return vector


def evaluate_reference(code: str, n_qubits: int) -> list[list[Any]]:
    """The validated program of a source-authored reference solution."""
    program = run_build(code)
    if program is None:
        raise ValueError("A reference solution failed to build")
    return validate_program(program, n_qubits)
