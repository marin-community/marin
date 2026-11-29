# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Declare the laion OpenSWE v7-oracle-success release's fail-closed grader.

The pinned retained release ships every row's verifier machinery verbatim —
``tests/test.sh`` isolates the trusted tests, scores only the tests its guard
plugin saw execute, and writes the numeric reward to the native contract's
``/logs/verifier/reward.txt`` defaulting to 0 — but declares no grader (the
grader-defect claim's substance: the 20261112 conversion left every row a
``NoGrader`` placeholder). This converter declares each row's grader from its
own grading code, exactly the source's machinery, with the native root-delivery
contract: the agent's mutable workspace reaches the grading machine, the
private verifier files restore under ``/tests``, and the numeric reward is
collected from the file the source itself writes. Nothing synthesizes test ids
and nothing reinterprets the tally: a missing, unparsable or out-of-domain
reward scores 0.

Coordinator ruling 2026-11-29: the controls' task machines run on the EVAL
account with declarative builds (3bea588213), so the rows' Docker build
contexts build at machine creation without named snapshots.
"""

import base64
import hashlib
import tomllib

from finestore.rl.curation import TaskFormat
from taskcompendium.harbor.root_delivery import native_file_reward_grader
from taskcompendium.integrity import DeliveredVerifierFile, RootDeliveryContract, SharedDependencyState
from taskcompendium.models import NoGrader, TaskSpec, VerifierCommand
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import (
    Controls,
    ImportFailureKind,
    ImportRejection,
    NormalizationChange,
    NormalizedTask,
    OracleCommand,
    RawRow,
)

from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding

TEST_SCRIPT = "tests/test.sh"
TOML_RESOURCE = "task.toml"
DEFAULT_TIMEOUT = 600.0


def _rejection(reason: str, detail: str) -> ImportRejection:
    # The wiring failures are demonstrated source defects: the row's own
    # grading machinery cannot declare a fail-closed grader.
    return ImportRejection(kind=ImportFailureKind.SOURCE_DEFECT, reason=reason, detail=detail)


def _resource_bytes(task: TaskSpec, path: str) -> bytes | None:
    for resource in task.resources.verifier:
        if resource.path == path:
            return base64.b64decode(resource.source.content_base64)
    return None


def declared_timeout(task: TaskSpec) -> float:
    """The row's own verifier deadline from its task.toml; a missing or unparsable
    deadline falls back to the source family's declared default."""
    raw = _resource_bytes(task, TOML_RESOURCE)
    if raw is None:
        return DEFAULT_TIMEOUT
    try:
        config = tomllib.loads(raw.decode())
    except (UnicodeDecodeError, tomllib.TOMLDecodeError):
        return DEFAULT_TIMEOUT
    timeout = config.get("verifier", {}).get("timeout_sec")
    return float(timeout) if isinstance(timeout, (int, float)) and timeout > 0 else DEFAULT_TIMEOUT


def _delivered_files(task: TaskSpec) -> tuple[DeliveredVerifierFile, ...]:
    files: list[DeliveredVerifierFile] = []
    for resource in sorted(task.resources.verifier, key=lambda item: item.path):
        content = _resource_bytes(task, resource.path)
        files.append(
            DeliveredVerifierFile(
                name=resource.path,
                mode=int(resource.mode, 8),
                sha256=hashlib.sha256(content).hexdigest(),
            )
        )
    return tuple(files)


def _execute_command() -> VerifierCommand:
    """Run the source's verifier verbatim, bridging its outputs to the native
    delivery contract's artifact paths. The machinery itself writes the reward
    file (defaulting to 0 before its tally) — nothing reinterprets it."""
    return VerifierCommand(
        argv=(
            "bash",
            "-c",
            "bash /tests/test.sh > /logs/verifier/test-output.txt 2>&1; " "echo $? > /logs/verifier/exit-code.txt",
        ),
        cwd="/",
    )


def wire_grader(task: TaskSpec) -> TaskSpec:
    """Declare the fail-closed script grader from the row's own verifier machinery."""
    # The root-delivery restore lands every private file at /tests/{path}: the
    # rows' verifier paths already carry the tests/ prefix, so the delivered
    # set drops it (tests/test.sh -> /tests/test.sh) while the setup machinery
    # keeps its relative layout (/tests/setup_files/setup.sh).
    private = []
    for resource in sorted(task.resources.verifier, key=lambda item: item.path):
        relative = resource.path.removeprefix("tests/")
        private.append(resource.model_copy(update={"path": relative}))
    private = tuple(sorted(private, key=lambda item: item.path))
    grader = native_file_reward_grader(
        task.environment_requirements,
        private,
        _execute_command(),
        declared_timeout(task),
    )
    contract = RootDeliveryContract(
        dependency_state=SharedDependencyState.AGENT_MUTABLE,
        agent_user=None,
        undeclared_deadline=False,
        verifier_files=tuple(
            DeliveredVerifierFile(
                name=resource.path,
                mode=int(resource.mode, 8),
                sha256=hashlib.sha256(base64.b64decode(resource.source.content_base64)).hexdigest(),
            )
            for resource in private
        ),
    )
    # The setup_files are agent-side: the source's solve.sh runs them at
    # /setup_files/ on the agent machine (the oracle control's reference path),
    # while the verifier's test.sh runs its copy under /tests/ on the grader.
    agent_setup = tuple(resource for resource in private if resource.path.startswith("setup_files/"))
    return task.model_copy(
        update={
            "grader": grader,
            "integrity_contract": contract,
            "resources": task.resources.model_copy(
                update={"worker": tuple(dict.fromkeys((*task.resources.worker, *agent_setup)))}
            ),
            "tags": tuple(dict.fromkeys((*task.tags, "root-delivery"))),
        }
    )


def convert(row: RawRow, _context: ConversionContext) -> NormalizedTask | ImportRejection:
    original = TaskSpec.model_validate_json(row.data["task_spec"])
    if not isinstance(original.grader, NoGrader):
        return _rejection(
            "v7_grader_present",
            "the pinned release was expected to leave every grader undeclared; a declared grader "
            f"({type(original.grader).__name__}) is a contract the repair did not measure",
        )
    try:
        wired = wire_grader(original)
    except ValueError as error:
        return _rejection("v7_grader_unwirable", str(error)[:1200])
    # The graph's binding replaces the row's internal provenance: the retained
    # release supplies the identity the served declaration carries.
    repaired = wired.model_copy(update={"id": row.id, "source": row.source})
    changes = (
        NormalizationChange(
            field="grader",
            reason=(
                "The grader declares the row's own verifier machinery: tests/test.sh runs verbatim, "
                "the trusted-test guard scores only executed tests, and the reward file the machinery "
                "writes is the numeric reward — missing, unparsable or out-of-domain scores 0."
            ),
            original=type(original.grader).__name__,
            replacement=type(repaired.grader).__name__,
        ),
        NormalizationChange(
            field="integrity_contract",
            reason="The root-delivery contract delivers the agent's mutable workspace and the private verifier files.",
            original="None",
            replacement="RootDeliveryContract(agent_mutable)",
        ),
        NormalizationChange(
            field="source",
            reason="Requalification at the pinned Atlas input through the maintained repair workflow.",
            original=original.source.model_dump_json(),
            replacement=repaired.source.model_dump_json(),
        ),
    )
    return NormalizedTask(repaired, changes)


def golden(task: TaskSpec) -> OracleCommand:
    """The oracle control: the reference solution the source's own solve script applies."""
    return OracleCommand("bash /solution/solve.sh")


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=Controls(golden=golden),
)
