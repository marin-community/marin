# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Lean theorem-proving sources, graded by kernel replay (``lean_grade.py``).

Each task freezes a theorem statement. The solver sees the statement file with the proof left as
``sorry`` and replies with a proof term, or with the theorem restated and proved. The grader compiles
the result and accepts it only if Prime Intellect's checker replays, in the kernel, a proof of the
frozen statement that uses no axiom beyond ``propext``, ``Classical.choice`` and ``Quot.sound``.

The target may sit inside the prefix's ``namespace`` and ``section`` blocks; the contract records its
fully qualified name, which every grader step uses. A file with a ``module`` header is frozen as the plain
file it reads as without one: its imports become plain imports, and its visibility modifiers, which a plain
file accepts and ignores, stay. The grader needs the plain file, since a module's compiled object file keeps
its theorems without their proofs, which leaves nothing to replay.

The converter rejects, as source defects, the statements the grader could not freeze: no single
``sorry`` proof to replace, any declaration in the statement besides the target, a ``private`` target,
a target name that differs from the one declared, an ``end`` that does not close the innermost scope by
name, a scope command the converter does not read, imports outside Mathlib, of another module's private part,
after the header or on a line with other text, no imports at all, or helpers that use ``sorry``, ``admit`` or
``axiom``. These are text checks on the comment-free source; the grader's own reference check, run by
Lean, is what establishes the contract on every grade.

ProofNet-Verified is the audited ProofNet: undergraduate textbook exercises whose statements target Lean
and Mathlib v4.34.0. At the pinned revision every contract validates with the grader's toolchain
(``check_statements.py``) except two rows the converter leaves out: row 35 ships its proof in place of
``sorry``, and row 351 states Rudin's exercise 4.8a again, as row 168 does. ProofNet-Verified's
proofs are not public, so its tasks carry only the negative control, a ``sorry`` proof that passes
through every grader step and must score zero. It is evaluation data.
"""

import re
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from shellbox.image import DockerBuildContext
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import grade_script, script_package
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.models import EnvironmentRequirements, TaskSpec, TextMessage
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow, Reply
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.datasets.environments import LEAN_KERNEL_GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.lean.lean_grade import (
    DEADLINE_SECONDS,
    LEAN_VERSION,
    TARGET_NAME,
    Contract,
    FileHeader,
    file_header,
    without_comments,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

HERE = Path(__file__).resolve().parent
LEAN_GRADE = grade_script(HERE / "lean_grade.py")
LEAN_SCORER_TIMEOUT = DEADLINE_SECONDS + 30.0
"""Above the grade script's own deadline, which covers all its steps."""
LEAN_GRADER_MEMORY_MB = 8192
"""``lean-verify`` loads Mathlib next to the replayed proof; it peaked near 6 GB on a small proof."""
LEAN_GRADER_STORAGE_MB = 20480
"""The grader image unpacks to about 15 GB, more than a Daytona sandbox's default disk."""
LEAN_KERNEL_IMAGE = (
    "ghcr.io/marin-community/rollout-images@sha256:f6a9282ebf0b853e36a2509cc338126a6a8f843e8101eab28c4169033ff9badb"
)
"""Pinned Lean v4.34.1 + Mathlib + lean-verify OCI image for Shellbox local bwrap on Iris CPU."""
LEAN_DOCKER_BASE_IMAGE = (
    "ghcr.io/marin-community/iris-task@sha256:c646ef8b571571edfc96c75fd9c8cc712ad286b61b33781070bdc29ab9f9a6ab"
)
LEAN_SHIM_DOCKERFILE = (
    "RUN mkdir -p /work /opt/lean/shims \\\n"
    '    && printf \'#!/bin/sh\\nexport LEAN_PATH="${LEAN_PATH:-$(cat /opt/lean/lean-path)}"\\n'
    'exec "$(cat /opt/lean/lean-bin)" "$@"\\n\' > /opt/lean/shims/lean \\\n'
    "    && chmod 755 /opt/lean/shims/lean \\\n"
    "    && chmod 777 /work\n"
    "ENV PATH=/opt/lean/shims:/opt/elan/bin:$PATH\n"
)


def lean_kernel_docker_build() -> DockerBuildContext:
    """Self-contained Dockerfile for Daytona declarative builds of Lean v4.34.1 + Mathlib + lean-verify."""
    dockerfile = f"FROM {LEAN_DOCKER_BASE_IMAGE}\n{(HERE / 'lean.Dockerfile').read_text()}\n{LEAN_SHIM_DOCKERFILE}"
    return DockerBuildContext(files=(inline_resource("Dockerfile", dockerfile.encode()),))


def lean_kernel_environment(*, working_directory: str | None = None) -> EnvironmentRequirements:
    """Declarative Lean v4.34.1 + Mathlib + kernel-replay environment sized for Daytona."""
    return EnvironmentRequirements(
        docker_build=lean_kernel_docker_build(),
        command_semantics=CommandSemantics.LINUX_PROCESS,
        cpus=4,
        memory_mb=LEAN_GRADER_MEMORY_MB,
        storage_mb=LEAN_GRADER_STORAGE_MB,
        working_directory=working_directory,
    )


def lean_local_environment(
    *,
    working_directory: str | None = None,
    setup_commands: tuple[str, ...] = (),
    environment_variables: Mapping[str, str] | None = None,
) -> EnvironmentRequirements:
    """Pinned OCI Lean v4.34.1 + Mathlib + kernel-replay environment for Shellbox local bwrap on Iris CPU."""
    return EnvironmentRequirements(
        docker_image=LEAN_KERNEL_IMAGE,
        command_semantics=CommandSemantics.LINUX_PROCESS,
        cpus=4,
        memory_mb=LEAN_GRADER_MEMORY_MB,
        storage_mb=None,
        network=NetworkPolicy.DENY,
        working_directory=working_directory,
        setup_commands=setup_commands,
        environment_variables=dict(environment_variables or {}),
    )


LEADING_OPTIONS = r"(?:(?:set_option\s+\S+\s+\S+|open(?:[ \t]+(?!in\b)\S+)+)\s+in\s+)*(?:@\[[^\]]*\]\s*)*"
"""``set_option ... in`` and ``open ... in`` before a declaration, and its attributes; an ``open`` clause is
the words on its line before its ``in``."""
SORRY_PROOF = re.compile(r"(?s)^(?P<statement>.*:=)\s*(?:by\s+)?sorry\s*$")
"""A statement whose proof is a single trailing ``sorry``; ``statement`` runs through its final ``:=``."""
LEADING = re.compile(rf"^\s*{LEADING_OPTIONS}")
"""``set_option ... in`` and ``open ... in`` before the theorem, and its attributes."""
DECLARATION = re.compile(
    r"(?<![\w.'])(?:theorem|lemma|def|abbrev|instance|axiom|example|structure|inductive|class|opaque|"
    r"namespace|notation|macro|syntax|elab|attribute|run_cmd)(?![\w'])"
)
"""Keywords of the declarations and commands a frozen statement may hold only one of: the target."""
TARGET = re.compile(rf"(?:protected\s+)?(?P<keyword>theorem|lemma)\s+(?P<name>{TARGET_NAME.pattern})(?![\w'.!?])")
"""The target's declaration, with a name the grader accepts; any other name is not a target. ``protected``
changes only how the name resolves, not what it is."""
PREFIX_DEFECT = re.compile(r"(?<![\w.'])(?:sorry|admit|axiom)(?![\w'])")
SCOPE = re.compile(r"(?<![\w.'«])(?P<keyword>namespace|section|end|mutual)(?![\w'.!?»])(?:[ \t]+(?P<name>\S+))?")
"""A command that opens or closes a scope, with the name on its line; ``noncomputable section`` and the
module system's ``public section`` open a section like ``section``."""
LATE_IMPORT = re.compile(r"^[ \t]*+import\s", re.MULTILINE)
"""An import after the header, which Lean refuses."""
SORRY = re.compile(r"(?<![\w.'])sorry(?![\w'])")

INSTRUCTIONS = """Prove the theorem below in Lean 4, with Lean v{version} and Mathlib v{version}.

{informal}

```lean4
{prefix}

{statement} by
  sorry
```

Reply with a ```lean4 code block holding the proof that replaces `by sorry`, for example

```lean4
by
  simp
```

or restate the theorem, with everything above it after the imports, and prove it there. The last ```lean4 block in
your reply is graded. The statement and the declarations above it must stay unchanged, and the proof may use Mathlib
but not `sorry`, `native_decide` or new axioms."""

PROOFNET_VERIFIED_REVISION = "08d4c516eb92d2c1442612a1e5afd5d25d86f4e4"
REPEATED_EXERCISES = {351: 168}
"""ProofNet-Verified rows that state an exercise an earlier row states, mapped to that row."""


def plain_file(prefix: str, header: FileHeader) -> str:
    """``prefix`` read as a plain file: unchanged if its header is plain, else with its ``module`` header
    rewritten as one plain import line for each module it imports."""
    if header.plain:
        return prefix
    imports = "\n".join(f"import {name}" for name in header.imports)
    return f"{imports}\n\n{prefix[header.end :].strip()}".strip()


UNSUPPORTED_SCOPE = "The converter reads `namespace`, `section` and `end` only with a plain name on the keyword's line"


def enter_scope(scopes: list[tuple[str, str]], keyword: str, name: str) -> ImportRejection | None:
    """Apply one scope command to the open ``scopes``, innermost last, or say why the prefix cannot be frozen.
    As in Lean, each component of a ``namespace`` or ``section`` name opens a scope, and ``end`` closes as many
    as its name has components, matching them by name."""
    if keyword == "mutual":
        scopes.append((keyword, ""))
        return None
    if (keyword == "namespace" and not name) or (name and TARGET_NAME.fullmatch(name) is None):
        return source_defect("unsupported_scope", UNSUPPORTED_SCOPE)
    parts = name.split(".") if name else [""]
    if "_root_" in parts:
        return source_defect("unsupported_scope", UNSUPPORTED_SCOPE)
    if keyword != "end":
        scopes.extend((keyword, part) for part in parts)
        return None
    if scopes and scopes[-1][0] == "mutual" and not name:
        scopes.pop()
        return None
    if len(parts) > len(scopes) or [part for _, part in scopes[-len(parts) :]] != parts:
        return source_defect("unbalanced_scopes", "Each `end` must close the innermost open scope by name")
    del scopes[-len(parts) :]
    return None


def current_namespace(prefix: str) -> list[str] | ImportRejection:
    """The namespace a declaration after ``prefix`` is declared in, by component, as Lean's current namespace
    there, or why the prefix's scopes cannot be read."""
    scopes: list[tuple[str, str]] = []
    for match in SCOPE.finditer(without_comments(prefix, keep_strings=False)):
        if (problem := enter_scope(scopes, match["keyword"], match["name"] or "")) is not None:
            return problem
    if any(keyword == "mutual" for keyword, _ in scopes):
        return source_defect("unbalanced_scopes", "A `mutual` block in the prefix has no `end`")
    return [part for keyword, part in scopes if keyword == "namespace"]


def header_defect(prefix: str, header: FileHeader) -> ImportRejection | None:
    """Why the comment-free ``prefix``, whose header is ``header``, cannot be frozen, if its header is the reason."""
    if header.private_imports:
        return source_defect("imports_private_part", "A plain file cannot import another module's private part")
    if not header.imports:
        return source_defect("no_imports", "The reference check needs Lean, which only the prefix's imports bring")
    if not header.alone or LATE_IMPORT.search(without_comments(prefix[header.end :], keep_strings=False)):
        return source_defect("malformed_header", "Lean takes one module per import, all of them before any command")
    # The Goedel-Lean transcripts import Aesop beside Mathlib, and the pinned grader image provides it
    # (probed: ``import Mathlib`` + ``import Aesop`` compiles in the image). Any other module is refused.
    allowed = {"Mathlib", "Aesop"}
    if any(module not in allowed and not module.startswith("Mathlib.") for module in header.imports):
        return source_defect("non_mathlib_import", "The grader image provides Mathlib and Aesop only")
    return None


def statement_contract(prefix: str, formal_statement: str, target: str) -> Contract | ImportRejection:
    """The grader's frozen contract for ``target``, or why the statement cannot be frozen. ``target`` is the
    theorem's fully qualified name, or a dotted suffix of it; the contract records the full name."""
    prefix, formal_statement = without_comments(prefix).strip(), without_comments(formal_statement).strip()
    if (defect := header_defect(prefix, header := file_header(prefix))) is not None:
        return defect
    prefix = plain_file(prefix, header)
    if PREFIX_DEFECT.search(prefix):
        return source_defect("unproved_helper", "Helpers must be proved and add no axioms")
    if isinstance(namespace := current_namespace(prefix), ImportRejection):
        return namespace
    match = SORRY_PROOF.match(formal_statement)
    if match is None or len(SORRY.findall(formal_statement)) != 1:
        return source_defect("no_sorry_proof", "The statement must end in a single sorry proof to replace")
    statement = match["statement"].strip()
    declaration = statement[LEADING.match(statement).end() :]
    found = TARGET.match(declaration)
    if found is None or len(DECLARATION.findall(declaration)) != 1:
        names = [name for _, name in TARGET.findall(statement)]
        return source_defect("ambiguous_target", f"Expected only the public theorem {target}, found {names}")
    declared = found["name"].split(".")
    qualified = ".".join(declared[1:] if declared[0] == "_root_" else [*namespace, *declared])
    if "_root_" in qualified.split(".") or (qualified != target and not qualified.endswith(f".{target}")):
        return source_defect("ambiguous_target", f"Expected the public theorem {target}, found {qualified}")
    return Contract(prefix=prefix, statement=statement, target=qualified)


def proof_task(
    row: RawRow, context: ConversionContext, contract: Contract, informal: str, evidence: dict[str, Any]
) -> TaskSpec:
    """A conversation task asking for a proof of ``contract``, graded by ``lean_grade.py``."""
    prompt = INSTRUCTIONS.format(
        version=LEAN_VERSION, informal=informal.strip(), prefix=contract.prefix, statement=contract.statement
    )
    package = script_package(
        LEAN_GRADE,
        asdict(contract),
        environment=context.grader_environment or lean_kernel_environment(),
        timeout=LEAN_SCORER_TIMEOUT,
        answer_path=DEFAULT_OUTPUT,
    )
    task = conversation_task(row, events=(TextMessage(role="user", content=prompt),), package=package, evidence=evidence)
    return task.model_copy(update={"tags": ("lean", "proof", "kernel-replay", f"lean-v{LEAN_VERSION}")})


def proofnet_contract(data: Mapping[str, Any]) -> Contract | ImportRejection:
    """The frozen contract of one ProofNet-Verified row; ``helper`` declarations join the header."""
    if (first := REPEATED_EXERCISES.get(data.get("index"))) is not None:
        return source_defect("repeated_exercise", f"Row {first} states the same exercise")
    header, helper = data.get("header"), data.get("helper") or ""
    name, statement = data.get("name"), data.get("formal_stmt")
    if not all(isinstance(value, str) and value.strip() for value in (header, name, statement)):
        return source_defect("missing_input", "header, name and formal_stmt are required")
    if not isinstance(helper, str):
        return source_defect("missing_input", "helper must be text")
    prefix = f"{header.strip()}\n\n{helper.strip()}" if helper.strip() else header
    return statement_contract(prefix, statement, name)


def convert_proofnet_verified(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    informal = row.data.get("informal_stmt")
    if not isinstance(informal, str) or not informal.strip():
        return source_defect("missing_input", "informal_stmt is required")
    contract = proofnet_contract(row.data)
    if isinstance(contract, ImportRejection):
        return contract
    evidence = {key: row.data[key] for key in ("index", "name", "textbook", "informal_proof") if key in row.data}
    return proof_task(row, context, contract, informal, evidence)


def sorry_proof(task: TaskSpec) -> Reply:
    """A proof that compiles and exports but uses ``sorry``, which kernel replay must score zero."""
    return answer_reply(task, "```lean4\nby\n  sorry\n```")


LEAN_PROOF_CONTROLS = Controls(negative=sorry_proof, memory_mb=LEAN_GRADER_MEMORY_MB, storage_mb=LEAN_GRADER_STORAGE_MB)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.MARCUSM117,
                upstream_dataset="ProofNet-Verified",
                upstream_name="ProofNet-Verified",
                build_path="Lean kernel replay",
                family="math-proof",
                tags=("eval", "lean", "theorem-proving", "single-turn", "benchmark", "license:apache-2.0"),
                notes="Audited ProofNet statements for Lean and Mathlib v4.34; proofs are not public.",
            ),
            config=CurationRecipe(
                name="lean-proofnet-verified",
                source=HfSource(
                    "marcusm117/ProofNet-Verified",
                    PROOFNET_VERIFIED_REVISION,
                    ("proofnet-verified.jsonl",),
                    SourceFormat.JSONL,
                ),
                convert=convert_proofnet_verified,
                version="5",
                intended_use=IntendedUse.EVAL,
                controls=LEAN_PROOF_CONTROLS,
                grader=LEAN_KERNEL_GRADER_PACKAGES,
            ),
        )
    ]
