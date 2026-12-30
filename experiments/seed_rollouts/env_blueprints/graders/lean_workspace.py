# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind a Lean proof row to the workspace grader #152 validated, with the row's own frozen contract.

The environment and the grader are #152's (lean-snowball): the pinned OCI image
``ghcr.io/marin-community/rollout-images@sha256:f6a9282e...`` (Lean v4.34.1, Mathlib, ``lean-verify``),
the agent's ``/work`` workspace with a ``lean`` shim on ``PATH``, and ``lean_workspace_grade.py`` — which
replays the submitted ``/work/Main.lean`` through ``lean_grade.py`` in the Lean kernel, including the
#12511 prefix and axiom checks.

Each pool row carries its own frozen contract (``prefix``, ``statement``, ``target``) in the verifier's
``config.json`` and seeds ``/work/Main.lean`` with the same statement left as ``sorry``. The contract is
read from the row's own task text, which the pool built from the upstream theorem; nothing is fetched at
grade time.
"""

import base64
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from experiments.post_training.task_curation.datasets.lean.lean_grade import TARGET_NAME, blank_comments
from experiments.post_training.task_curation.datasets.lean.proofs import (
    LEAN_KERNEL_IMAGE,
    ImportRejection,
    statement_contract,
)

HERE = Path(__file__).resolve().parent
LEAN_REPO = Path(__file__).resolve().parents[3] / "post_training/task_curation/datasets/lean"
LEAN_GRADE = LEAN_REPO / "lean_grade.py"
LEAN_WORKSPACE_GRADE = LEAN_REPO / "lean_workspace_grade.py"
SCORER_TIMEOUT = 480.0
GRADER_MEMORY_MB = 8192
MAIN_LEAN = "/work/Main.lean"
INSTRUCTIONS = """Replace the `sorry` in `Main.lean` with a complete Lean 4 proof (Lean v4.34.1, Mathlib v4.34.1).

Your working directory is `/work`.
The fixed target file is `/work/Main.lean` (relative path `Main.lean`).
Mathlib source files are installed at `/opt/lean/mathlib` (also linked at `/deps/mathlib`).
The protected declaration is `{target}`. Its statement and all declarations above it must remain unchanged \
when verified.
{informal_block}
Check your proof with `lean -j1 Main.lean` (you can search Mathlib under `/opt/lean/mathlib` or `/deps/mathlib` \
and use scratch `.lean` files). Do not use `sorry`, `admit`, `native_decide`, or new axioms. Fix every compiler \
error and any `sorry` warning before submitting with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`."""
AGENT_SETUP = (
    "mkdir -p /work /tmp/lean-shims && "
    "([ -e /deps/mathlib ] || (mkdir -p /deps && ln -s /opt/lean/mathlib /deps/mathlib)) 2>/dev/null || true && "
    'printf \'#!/bin/sh\\nexport LEAN_PATH="${LEAN_PATH:-$(cat /opt/lean/lean-path)}"\\n'
    'exec "$(cat /opt/lean/lean-bin)" "$@"\\n\' > /tmp/lean-shims/lean && '
    "chmod 755 /tmp/lean-shims/lean"
)
AGENT_ENV = {"PATH": "/tmp/lean-shims:/opt/elan/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"}
FENCED = re.compile(r"```(?:lean4|lean)?\n(.*?)```", re.DOTALL)
STATEMENT_BLOCK = re.compile(r"(?ms)^## Lean 4 Statement[ \t]*\n```lean4?[ \t]*\n(.*?)\n```[ \t]*\s*\Z")
SIGNATURE_HEADING = re.compile(r"\bLean 4 theorem(?: signature)?\s*:\s*", re.IGNORECASE)
PROOFNET_SOURCE = "marcusm117:ProofNet-Verified (fuzzed)"
KIMINA_SOURCE = "project-numina/Kimina-Prover-Promptset"
PROOFNET_SIGNATURE = re.compile(
    rf"(?s)(?P<code>\b(?:theorem|lemma)\s+{TARGET_NAME.pattern}\s*[:({{\[].*?:=\s*by\s*sorry)\s*`?\s*$"
)
DECLARATION = re.compile(rf"^\s*(?:protected\s+)?(?:theorem|lemma)\s+({TARGET_NAME.pattern})", re.MULTILINE)
MALFORMED_COMMENT = re.compile(r"--/")
GOEDEL_V2_SOURCE_PREFIX = "GoedelLM:RL_dataset_V2/"
LEGACY_BIG_OPERATOR = re.compile(r"([∑∏]\s+[\w'₀-₉]+)\s+in\b")
PARENTHESIZED_BIG_OPERATOR = re.compile(r"([∑∏]\s+\([^()]+\))\s+in\b")
KIMINA_OFFICIAL_SOLUTION = re.compile(r"(?m)^## Solution[ \t]*\n\s*## Official\b")
LEGACY_FINRANK = re.compile(r"(?<![\w.])FiniteDimensional\.finrank\b")
LEGACY_SUBSPACE = re.compile(r"(?<![\w.])Subspace(?=\s+[\u211d\u211a\u2102]\b)")
LEGACY_COMPLEX_ABS = re.compile(r"(?<![\w.'])Complex\.abs(?![\w.'])")
KIMINA_VIETA_HELPER = re.compile(
    r"(lemma vieta_cubic_eq : ∀ x y z, x \+ y \+ z = 3 → x \^ 2 \+ y \^ 2 \+ z \^ 2 = 3 → "
    r"x \^ 3 \+ y \^ 3 \+ z \^ 3 = 3 → x \* y \* z = 1 → CubicEq x ∧ CubicEq y ∧ CubicEq z := by)\s+sorry\b"
)
KIMINA_VIETA_PROOF = """
  intro x y z hsum hsquares _ hprod
  have hpairs : x * y + x * z + y * z = 3 := by
    linear_combination (1 / 2 : \u2102) * (x + y + z + 3) * hsum - (1 / 2 : \u2102) * hsquares
  refine ⟨?_, ?_, ?_⟩ <;> unfold CubicEq
  · linear_combination x ^ 2 * hsum - x * hpairs + hprod
  · linear_combination y ^ 2 * hsum - y * hpairs + hprod
  · linear_combination z ^ 2 * hsum - z * hpairs + hprod"""
KIMINA_DETERMINANT_HELPER = re.compile(
    r"(theorem algebra_85978_1\s*:\s*∃ \(x y : Fin 3 → \u211d\).*?Matrix\.det a = 0 := by)\s+sorry\b", re.DOTALL
)
KIMINA_DETERMINANT_PROOF = """
  refine ⟨fun _ => 0, fun _ => 0, fun _ _ => 0, ?_, ?_⟩
  · intro i j
    simp
  · change Matrix.det (0 : Matrix (Fin 3) (Fin 3) \u211d) = 0
    simp"""
GOEDEL_V2_SUBTYPE_PROOFS = {
    "OMR_problem_323066": (
        (r"(⟨x\.val\s*\+\s*1,\s*)by\s+sorry(?=⟩)", r"\1by exact add_pos x.property zero_lt_one"),
        (r"(⟨x\.val\s*\^\s*2,\s*)by\s+sorry(?=⟩)", r"\1by exact pow_pos x.property 2"),
    ),
    "OMR_problem_341111": (
        (r"(⟨x\.val\s*\^\s*y\.val,\s*)by\s+sorry(?=⟩)", r"\1by exact Real.rpow_pos_of_pos x.property y.val"),
    ),
}


def lean_code(task: str) -> str | None:
    """The Lean code block a Lean task carries: the inner block of a Goedel v3 signature, else the first."""
    if "## Lean 4 Theorem Signature" in task:
        after = task.split("## Lean 4 Theorem Signature", 1)[1]
        blocks = FENCED.findall(after)
        inner = [block for block in blocks if "theorem " in block and "must not be weakened" not in block]
        return inner[0].strip() if inner else None
    if statement := STATEMENT_BLOCK.search(task):
        return statement.group(1).strip()
    if heading := SIGNATURE_HEADING.search(task):
        signature = task[heading.end() :].strip()
        if signature.startswith("`") and not signature.startswith("```"):
            code, closing, _ = signature[1:].partition("`")
            return code.strip() if closing else None
        if signature.startswith(("theorem ", "lemma ", "import ")):
            return signature
    blocks = FENCED.findall(task)
    return blocks[0].strip() if blocks else None


def normalize_goedel_v2(code: str) -> str:
    """Use the pinned Mathlib's notation for Goedel's older library names and binders."""
    code = LEGACY_BIG_OPERATOR.sub(r"\1 ∈", code)
    code = LEGACY_FINRANK.sub("Module.finrank", code)
    code = LEGACY_SUBSPACE.sub("Submodule", code)
    code = LEGACY_COMPLEX_ABS.sub("(‖·‖ : Complex → Real)", code)
    for target, repairs in GOEDEL_V2_SUBTYPE_PROOFS.items():
        if f"theorem {target} " in code:
            for pattern, replacement in repairs:
                code = re.sub(pattern, replacement, code)
    return code


def normalize_kimina(code: str) -> str:
    """Update legacy binder syntax and discharge two supplied helper obligations."""
    code = PARENTHESIZED_BIG_OPERATOR.sub(r"\1 ∈", LEGACY_BIG_OPERATOR.sub(r"\1 ∈", code))
    if "vieta_cubic_eq" not in code and "algebra_85978_1" not in code:
        return code
    declarations = tuple(DECLARATION.finditer(blank_comments(code)))
    if not declarations:
        return code
    end = declarations[-1].start()
    prefix = KIMINA_VIETA_HELPER.sub(lambda match: match[1] + KIMINA_VIETA_PROOF, code[:end])
    prefix = KIMINA_DETERMINANT_HELPER.sub(lambda match: match[1] + KIMINA_DETERMINANT_PROOF, prefix)
    return prefix + code[end:]


def contract_of(source: str, task: str) -> dict[str, Any] | None:
    """The frozen contract of one Lean row, from the theorem its task states."""
    code = lean_code(task)
    if code is None and source == PROOFNET_SOURCE and (signature := PROOFNET_SIGNATURE.search(task)):
        code = signature["code"]
    if code is None:
        return None
    if source.startswith(GOEDEL_V2_SOURCE_PREFIX):
        code = normalize_goedel_v2(code)
    elif source == KIMINA_SOURCE:
        code = normalize_kimina(code)
    # The Goedel-Lean transcripts close their docstring as ``--/``; Lean's docstring closes with ``-/``.
    code = MALFORMED_COMMENT.sub("-/", code)
    uncommented = blank_comments(code)
    declarations = tuple(DECLARATION.finditer(uncommented))
    if not declarations:
        return None
    # These prompt sets place the incomplete target after any supplied helper proofs.
    found = declarations[-1]
    prefix = code[: found.start()].strip() or "import Mathlib"
    if "import Mathlib" not in prefix:
        prefix = f"import Mathlib\n{prefix}"
    statement = code[found.start() :].strip()
    proof_opener = uncommented[found.start() :].rstrip()
    if proof_opener.endswith("by"):
        statement = f"{statement}\n  sorry"
    elif proof_opener.endswith(":="):
        statement = f"{statement}\n  by sorry"
    target = found.group(1).split(".")[-1]
    contract = statement_contract(prefix, statement, target)
    if isinstance(contract, ImportRejection):
        return None
    return asdict(contract)


def inline(name: str, payload: bytes) -> dict[str, Any]:
    """An inline TaskResource for a verifier file."""
    return {
        "path": name,
        "source": {"kind": "inline_file", "content_base64": base64.b64encode(payload).decode("ascii")},
    }


def workspace_prompt(source: str, task: str, prefix: str, statement: str, target: str) -> str:
    """Render the proof prompt for the prepared Lean workspace."""
    if source == "Goedel v3" or (source == KIMINA_SOURCE and KIMINA_OFFICIAL_SOLUTION.search(task)):
        # The frozen Lean file excludes copied prior work and official solutions.
        task = f"## Lean 4 Theorem Signature\n```lean4\n{prefix}\n\n{statement} by\n  sorry\n```"
    instructions = INSTRUCTIONS.format(version="4.34.1", target=target, informal_block="")
    return f"{task}\n\n{instructions}"


def lean_workspace_row(source: str, task: str) -> dict[str, Any] | None:
    """The grader, environment, resources and prompt of one Lean row, or None when its theorem is unusable."""
    contract = contract_of(source, task)
    if contract is None:
        return None
    if source.startswith(GOEDEL_V2_SOURCE_PREFIX):
        original = lean_code(task)
        assert original is not None
        task = task.replace(original, normalize_goedel_v2(original), 1)
    elif source == KIMINA_SOURCE and (original := lean_code(task)) is not None:
        task = task.replace(original, normalize_kimina(original), 1)
    prefix, statement, target = contract["prefix"], contract["statement"], contract["target"]
    initial = f"{prefix.rstrip()}\n\n{statement.rstrip()} by\n  sorry\n"
    write_main = "printf '%s' '" + base64.b64encode(initial.encode()).decode("ascii") + "' | base64 -d > /work/Main.lean"
    environment = {
        "type": "image",
        "image": LEAN_KERNEL_IMAGE,
        "network": "deny",
        "cpus": 4,
        "memory_mb": GRADER_MEMORY_MB,
        "working_directory": "/work",
        "setup_commands": [AGENT_SETUP, write_main],
        "environment_variables": AGENT_ENV,
    }
    grader = {
        "kind": "script",
        "argv": ["python3", "/tests/lean_workspace_grade.py"],
        "cwd": "/",
        "placement": {
            "kind": "grader_machine",
            # A placement's environment is an EnvironmentRequirements record, not a pool environment
            # document: the runtime validates the serialized grader against it.
            "environment": {
                "docker_image": LEAN_KERNEL_IMAGE,
                "command_semantics": "linux_process",
                "network": "deny",
                "cpus": 4,
                "memory_mb": GRADER_MEMORY_MB,
                "working_directory": "/work",
            },
        },
        "answer_path": None,
        "reward": {"kind": "stdout"},
        "timeout": SCORER_TIMEOUT,
    }
    verifier = [
        inline("lean_grade.py", LEAN_GRADE.read_bytes()),
        inline("lean_workspace_grade.py", LEAN_WORKSPACE_GRADE.read_bytes()),
        inline("config.json", json.dumps(contract, sort_keys=True).encode()),
    ]
    return {
        "grader": grader,
        "environment": environment,
        "verifier_resources": verifier,
        "output_paths": [MAIN_LEAN],
        "answer_type": "file",
        "task": workspace_prompt(source, task, prefix, statement, target),
    }
