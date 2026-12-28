# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a Qiskit Textbook circuit program by simulating it on Qiskit Aer.

``config.json`` holds the exercise's target: a statevector, a unitary, or a two-input truth table.
The reply's circuit program is rebuilt on Aer; the reward is one when the simulated state, unitary
or truth table matches the target within ``TOLERANCE`` and zero otherwise. A reply with no program,
a program that raises, and a program outside the documented instruction set all score zero; the
reason for a zero is written to stderr so a failure can be read from the grader's log.
"""

import json
import sys
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator
from qiskit_aer import AerSimulator

from quantum_circuit import (
    as_complex,
    extract_python_block,
    from_little_endian_matrix,
    from_little_endian_state,
    run_build,
    state_fidelity,
    unitary_fidelity,
    validate_program,
)

TOLERANCE = 1e-6
CONFIG = Path(__file__).with_name("config.json")
DEFAULT_ANSWER = Path("/app/answer.txt")
_BACKEND = AerSimulator()


def build_circuit(program: list[list[object]], n_qubits: int, prep: dict[int, int] | None = None) -> QuantumCircuit:
    """The submitted program as a Qiskit circuit, optionally after flipping named wires to |1>."""
    circuit = QuantumCircuit(n_qubits)
    for wire in sorted(prep or {}):
        circuit.x(wire)
    for instruction in program:
        name, operands = str(instruction[0]), list(instruction[1:])
        if name == "u":
            circuit.u(*operands)
        elif name == "cp":
            circuit.cp(operands[0], operands[1], operands[2])
        elif name in {"rx", "ry", "rz"}:
            getattr(circuit, name)(operands[0], operands[1])
        elif name in {"cx", "cz", "swap"}:
            getattr(circuit, name)(*operands)
        elif name == "ccx":
            circuit.ccx(*operands)
        else:
            getattr(circuit, name)(operands[0])
    return circuit


def statevector(circuit: QuantumCircuit) -> np.ndarray:
    """The circuit's exact statevector with wire zero the most significant bit.

    Aer indexes amplitudes with wire ``w`` at ``2**w``; the catalog's targets index wire zero first.
    """
    saved = circuit.copy()
    saved.save_statevector()
    values = np.asarray(_BACKEND.run(transpile(saved, _BACKEND)).result().get_statevector(), dtype=complex)
    return from_little_endian_state(values, circuit.num_qubits)


def basis_state(bits: str) -> np.ndarray:
    """The computational basis statevector for a bitstring whose first character is wire zero."""
    vector = np.zeros(2 ** len(bits), dtype=complex)
    vector[int(bits, 2)] = 1.0
    return vector


def score_gate(program: list[list[object]], config: dict[str, object]) -> tuple[float, str]:
    n_qubits = int(config["n_qubits"])
    table: dict[str, str] = dict(config["table"])
    for bits, output in table.items():
        prep = {wire: 1 for wire, bit in enumerate(bits) if bit == "1"}
        final = statevector(build_circuit(program, n_qubits, prep))
        expected = basis_state(f"{bits}{output}")
        fidelity = state_fidelity(expected, final)
        if fidelity < 1.0 - TOLERANCE:
            observed = int(np.argmax(np.abs(final)))
            return 0.0, f"input {bits} wants |{bits}{output}>, got |{observed:0{n_qubits}b}> (fidelity {fidelity:.6f})"
    return 1.0, "truth table matched"


def score(program: list[list[object]], config: dict[str, object]) -> tuple[float, str]:
    kind = str(config["kind"])
    n_qubits = int(config["n_qubits"])
    if kind == "state":
        fidelity = state_fidelity(as_complex(config["vector"]), statevector(build_circuit(program, n_qubits)))
        return (1.0 if fidelity >= 1.0 - TOLERANCE else 0.0), f"state fidelity {fidelity:.6f}"
    if kind == "unitary":
        candidate = from_little_endian_matrix(Operator(build_circuit(program, n_qubits)).data, n_qubits)
        expected = as_complex(config["matrix"]).reshape(candidate.shape)
        fidelity = unitary_fidelity(expected, candidate)
        return (1.0 if fidelity >= 1.0 - TOLERANCE else 0.0), f"unitary fidelity {fidelity:.6f}"
    if kind == "gate":
        return score_gate(program, config)
    raise ValueError(f"Unknown target kind {kind!r}")


def check_config(config: dict[str, object]) -> None:
    """Reject a malformed target before any candidate code runs, as a grader defect."""
    kind = str(config["kind"])
    n_qubits = int(config["n_qubits"])
    width = 2**n_qubits
    if kind == "state" and len(as_complex(config["vector"])) != width:
        raise ValueError("A state target must have one amplitude per basis state")
    if kind == "unitary" and as_complex(config["matrix"]).size != width**2:
        raise ValueError("A unitary target must have one entry per matrix cell")
    if kind == "gate":
        table = dict(config["table"])
        if len(table) != 2 ** int(config["inputs"]):
            raise ValueError("A truth table must cover every input")
        if any(len(bits) != int(config["inputs"]) for bits in table):
            raise ValueError("Every truth table row names the declared input width")
        if not 1 <= int(config["outputs"]) <= n_qubits - int(config["inputs"]):
            raise ValueError("The truth table's output wires must lie inside the circuit")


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
