# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a PennyLane demonstration circuit program on ``default.qubit``.

``config.json`` holds the demonstration task's target: a statevector, a unitary, or a ground-state
energy with its Pauli terms. The reply's circuit program is rebuilt as a PennyLane tape and executed
on ``default.qubit``; the reward is one when the simulated state, unitary or energy matches the
target within ``TOLERANCE`` and zero otherwise. A reply with no program, a program that raises, and
a program outside the documented instruction set all score zero; the reason for a zero is written
to stderr so a failure can be read from the grader's log.
"""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pennylane as qml

from quantum_circuit import (
    as_complex,
    expectation_value,
    extract_python_block,
    run_build,
    state_fidelity,
    unitary_fidelity,
    validate_program,
)

TOLERANCE = 1e-6
CONFIG = Path(__file__).with_name("config.json")
DEFAULT_ANSWER = Path("/app/answer.txt")


def operations(program: list[list[Any]]) -> list[Any]:
    """The submitted program as PennyLane operations, one per instruction."""
    ops: list[Any] = []
    for instruction in program:
        name, operands = str(instruction[0]), list(instruction[1:])
        if name == "u":
            theta, phi, lam, wire = operands
            ops.append(qml.U3(theta, phi, lam, wires=wire))
        elif name == "cp":
            theta, control, target = operands
            ops.append(qml.ControlledPhaseShift(theta, wires=[control, target]))
        elif name in {"rx", "ry", "rz"}:
            gate = {"rx": qml.RX, "ry": qml.RY, "rz": qml.RZ}[name]
            ops.append(gate(operands[0], wires=operands[1]))
        elif name in {"cx", "cz", "swap"}:
            gate = {"cx": qml.CNOT, "cz": qml.CZ, "swap": qml.SWAP}[name]
            ops.append(gate(wires=operands))
        elif name == "ccx":
            ops.append(qml.Toffoli(wires=operands))
        elif name in {"s", "sdg", "t", "tdg"}:
            base = qml.S(operands[0]) if name in {"s", "sdg"} else qml.T(operands[0])
            ops.append(qml.adjoint(base) if name.endswith("dg") else base)
        else:
            ops.append(getattr(qml, {"h": "Hadamard", "x": "PauliX", "y": "PauliY", "z": "PauliZ"}[name])(operands[0]))
    return ops


def tape(program: list[list[Any]]) -> qml.tape.QuantumScript:
    """The submitted program as a measurement-free tape."""
    return qml.tape.QuantumScript(ops=operations(program), measurements=[])


def statevector(program: list[list[Any]], n_qubits: int) -> np.ndarray:
    """The program's statevector on ``default.qubit``, starting from |0...0>.

    The tape asks for ``qml.state()`` explicitly: a measurement-free tape returns no result.
    """
    device = qml.device("default.qubit", wires=n_qubits)
    script = qml.tape.QuantumScript(ops=operations(program), measurements=[qml.state()])
    return np.asarray(qml.execute([script], device, gradient_fn=None)[0], dtype=complex)


def score(program: list[list[Any]], config: dict[str, Any]) -> tuple[float, str]:
    n_qubits = int(config["n_qubits"])
    kind = str(config["kind"])
    if kind == "state":
        fidelity = state_fidelity(as_complex(config["vector"]), statevector(program, n_qubits))
        return (1.0 if fidelity >= 1 - TOLERANCE else 0.0), f"state fidelity {fidelity:.6f}"
    if kind == "unitary":
        candidate = np.asarray(qml.matrix(tape(program), wire_order=list(range(n_qubits))), dtype=complex)
        expected = as_complex(config["matrix"]).reshape(2**n_qubits, 2**n_qubits)
        fidelity = unitary_fidelity(expected, candidate)
        return (1.0 if fidelity >= 1 - TOLERANCE else 0.0), f"unitary fidelity {fidelity:.6f}"
    if kind == "expectation":
        energy = expectation_value(config["terms"], statevector(program, n_qubits), n_qubits)
        return (1.0 if abs(energy - float(config["value"])) <= TOLERANCE else 0.0), f"energy {energy:.6f}"
    raise ValueError(f"Unknown target kind {kind!r}")


def check_config(config: dict[str, Any]) -> None:
    """Reject a malformed target before any candidate code runs, as a grader defect."""
    kind = str(config["kind"])
    n_qubits = int(config["n_qubits"])
    width = 2**n_qubits
    if kind == "state" and len(as_complex(config["vector"])) != width:
        raise ValueError("A state target must have one amplitude per basis state")
    if kind == "unitary" and as_complex(config["matrix"]).size != width**2:
        raise ValueError("A unitary target must have one entry per matrix cell")
    if kind == "expectation":
        terms = config["terms"]
        if not terms or any(len(str(word)) != n_qubits for word, _ in terms):
            raise ValueError("Every Pauli term must name one letter per qubit")


def main() -> None:
    answer = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ANSWER
    config = json.loads(CONFIG.read_text())
    check_config(config)
    reply = answer.read_text() if answer.exists() else ""
    code = extract_python_block(reply)
    if code is None:
        print("no Python block in the reply", file=sys.stderr)
        print(0.0)
        return
    payload = run_build(code)
    if payload is None:
        print("the reply's build() did not return a circuit program", file=sys.stderr)
        print(0.0)
        return
    try:
        program = validate_program(payload, int(config["n_qubits"]))
        reward, detail = score(program, config)
    # A candidate circuit can raise any simulator error; none of them is an infrastructure failure.
    except Exception as error:  # noqa: BLE001
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        print(0.0)
        return
    print(detail, file=sys.stderr)
    print(reward)


if __name__ == "__main__":
    main()
