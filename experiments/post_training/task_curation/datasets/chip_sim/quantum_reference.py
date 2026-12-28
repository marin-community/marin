# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A NumPy simulator for the circuit-program instruction set.

The quantum-simulator sources grade with Qiskit Aer and PennyLane, not with this module. It exists so
the source-authored reference programs and their analytic targets can be checked against each other
without either library, and so two independent simulators can be compared in validation. Wires are
numbered from zero with wire zero the most significant bit, the convention Qiskit and PennyLane share.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

_SQRT_HALF = 1.0 / np.sqrt(2.0)

SINGLE_QUBIT = {
    "h": np.array([[_SQRT_HALF, _SQRT_HALF], [_SQRT_HALF, -_SQRT_HALF]], dtype=complex),
    "x": np.array([[0, 1], [1, 0]], dtype=complex),
    "y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "z": np.array([[1, 0], [0, -1]], dtype=complex),
    "s": np.array([[1, 0], [0, 1j]], dtype=complex),
    "sdg": np.array([[1, 0], [0, -1j]], dtype=complex),
    "t": np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex),
    "tdg": np.array([[1, 0], [0, np.exp(-1j * np.pi / 4)]], dtype=complex),
}


def _rx(theta: float) -> np.ndarray:
    return np.array(
        [[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex
    )


def _ry(theta: float) -> np.ndarray:
    return np.array(
        [[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex
    )


def _rz(theta: float) -> np.ndarray:
    return np.array([[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]], dtype=complex)


def _phase(lam: float) -> np.ndarray:
    return np.array([[1, 0], [0, np.exp(1j * lam)]], dtype=complex)


def single_qubit_matrix(name: str, angles: Sequence[float] = ()) -> np.ndarray:
    """The 2x2 matrix of one single-qubit instruction."""
    if name == "rx":
        return _rx(angles[0])
    if name == "ry":
        return _ry(angles[0])
    if name == "rz":
        return _rz(angles[0])
    if name == "u":
        theta, phi, lam = angles
        return _rz(phi) @ _ry(theta) @ _phase(lam)
    return SINGLE_QUBIT[name]


def _apply_single(state: np.ndarray, matrix: np.ndarray, wire: int, n_qubits: int) -> np.ndarray:
    tensor = state.reshape((2,) * n_qubits)
    tensor = np.moveaxis(tensor, wire, 0)
    tensor = np.tensordot(matrix, tensor, axes=([1], [0]))
    return np.moveaxis(tensor, 0, wire).reshape(-1)


def _apply_controlled(state: np.ndarray, matrix: np.ndarray, controls: Sequence[int], target: int, n: int) -> np.ndarray:
    """Apply ``matrix`` to ``target`` on the branches where every control wire is one."""
    tensor = np.moveaxis(state.reshape((2,) * n), target, 0)
    index = [slice(None)] * n
    for control in controls:
        index[control + 1 if control < target else control - 1] = 1
    block = tensor[tuple(index)]
    tensor[tuple(index)] = (matrix @ block.reshape(2, -1)).reshape(block.shape)
    return np.moveaxis(tensor, 0, target).reshape(-1)


def _apply_swap(state: np.ndarray, first: int, second: int, n: int) -> np.ndarray:
    tensor = state.reshape((2,) * n)
    return np.swapaxes(tensor, first, second).reshape(-1)


def run_program(program: Sequence[Sequence[Any]], n_qubits: int, initial: np.ndarray | None = None) -> np.ndarray:
    """The statevector after applying ``program`` to ``initial`` (``|0...0>`` by default)."""
    state = (
        np.array([1.0] + [0.0] * (2**n_qubits - 1), dtype=complex)
        if initial is None
        else np.asarray(initial, dtype=complex).copy()
    )
    for instruction in program:
        name, operands = instruction[0], list(instruction[1:])
        if name in SINGLE_QUBIT or name in {"rx", "ry", "rz", "u"}:
            angles = operands[:-1] if name in {"rx", "ry", "rz", "u"} else ()
            state = _apply_single(state, single_qubit_matrix(name, angles), int(operands[-1]), n_qubits)
        elif name == "cx":
            state = _apply_controlled(state, single_qubit_matrix("x"), [int(operands[0])], int(operands[1]), n_qubits)
        elif name == "cz":
            state = _apply_controlled(state, single_qubit_matrix("z"), [int(operands[0])], int(operands[1]), n_qubits)
        elif name == "cp":
            state = _apply_controlled(state, _phase(operands[0]), [int(operands[1])], int(operands[2]), n_qubits)
        elif name == "ccx":
            state = _apply_controlled(
                state, single_qubit_matrix("x"), [int(operands[0]), int(operands[1])], int(operands[2]), n_qubits
            )
        elif name == "swap":
            state = _apply_swap(state, int(operands[0]), int(operands[1]), n_qubits)
        else:
            raise ValueError(f"Unknown gate {name!r}")
    return state


def program_matrix(program: Sequence[Sequence[Any]], n_qubits: int) -> np.ndarray:
    """The unitary of ``program``, one column per computational basis input."""
    columns = [run_program(program, n_qubits, initial=basis_vector(index, n_qubits)) for index in range(2**n_qubits)]
    return np.column_stack(columns)


def basis_vector(index: int, n_qubits: int) -> np.ndarray:
    """The computational basis statevector of ``index``, with wire zero the most significant bit."""
    vector = np.zeros(2**n_qubits, dtype=complex)
    vector[index] = 1.0
    return vector
