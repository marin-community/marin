# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build nl2bash tasks with captures regenerated against their public fixtures."""

import hashlib
import re
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from taskcompendium.models import DOCKER_IMAGE_PATTERN, validate_output_paths
from verifyit.spec import ScriptSpec

from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import (
    DOCKERFILE,
    INSTRUCTION,
    SOLVE_SH,
    TaskFiles,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.nl2bash_check import DATA_NAME
from experiments.post_training.task_curation.datasets.tasktrove.conversion.result import (
    ConvertedTask,
    ConvertStatus,
    Rejected,
)

CHECKER = Path(__file__).with_name("nl2bash_check.py")
REFERENCE_COLUMN = "runtime_reference"
OUTPUT_PATH = "/output/command_capture.txt"
WORKSPACE = "/workspace"
SEED_SCRIPT = "/setup_files/setup_seeds.sh"
APPEND_TASK = "task_8548"
APPEND_PATH = "/workspace/fake_unbind.txt"
GREP_TASK = "task_5688"

_ASSEMBLY_LINE = (
    "- From `/workspace`, assemble any missing fixtures using standard shell utilities " "before running your command.\n"
)
_SEEDED_LINE = (
    "- The workspace already contains pre-seeded fixtures copied to `/workspace`; "
    "run the command from that directory.\n"
)
_SETUP_HEADER = "## Environment Setup (run before starting)\n\n```bash\nbash /setup_files/setup_seeds.sh\n```\n\n---\n\n"
_FIXTURE_REQUEST = re.compile(
    r"\bstage\b|\bsandboxes task\b|"
    r"\b(?:creat\w*|generat\w*|prepar\w*|provid\w*|assembl\w*|invent\w*|includ\w*|ensur\w*)\b"
    r"[^.!?\n]{0,60}\b(?:dummy|sample|fixture|example|synthetic)\b",
    re.IGNORECASE,
)
_ARCHIVED_SEED_CALL = "bash /tests/setup_seeds.sh\n"
_ARCHIVED_MARKER = (
    "# Ensure seeded fixtures exist (copied during image build)\n"
    'if [[ ! -e "$WORKDIR/.nl2bash_seeded" ]]; then\n'
    '  touch "$WORKDIR/.nl2bash_seeded"\n'
    "fi\n"
)
_ARCHIVED_NONEMPTY_CHECK = (
    'if [[ ! -s "$RESULT_FILE" ]]; then\n' '    echo "Result file is empty" >&2\n' "    exit 1\n" "fi\n"
)
type Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


def validate_effect_paths(paths: tuple[str, ...]) -> None:
    """Require normalized absolute paths to workspace files."""
    validate_output_paths(paths)
    if any(not path.startswith(f"{WORKSPACE}/") for path in paths):
        raise ValueError("nl2bash side effects must be files under /workspace")


class RuntimeReference(BaseModel):
    """Private evidence generated from the task's checked runtime and public seed."""

    model_config = ConfigDict(extra="forbid", strict=True)

    archive_sha256: Sha256
    oracle_sha256: Sha256
    image: str = Field(pattern=DOCKER_IMAGE_PATTERN)
    expected_output: str
    file_sha256: dict[str, Sha256]

    @model_validator(mode="after")
    def validate_evidence(self) -> "RuntimeReference":
        validate_effect_paths(tuple(self.file_sha256))
        if not self.expected_output.strip(" \t\r\n\0") and not self.file_sha256:
            raise ValueError("An empty capture requires a workspace file effect")
        return self


def nl2bash_instruction(task: TaskFiles, path: str) -> str | Rejected:
    """Remove obsolete staging boilerplate and reject goals requiring synthetic inputs."""
    instruction = task.text(INSTRUCTION).removeprefix(_SETUP_HEADER)
    instruction = instruction.replace(_ASSEMBLY_LINE, "").replace(_SEEDED_LINE, "")
    if _FIXTURE_REQUEST.search(instruction):
        return Rejected(
            ConvertStatus.UNSUPPORTED_VARIANT, "The instruction still requires synthetic inputs or packaging"
        )
    if path == GREP_TASK:
        instruction = instruction.replace(
            "within files that have a .txt extension and capture",
            "within files that have a .txt extension. Print each matching line with its filename and capture",
        )
    return f"From `{WORKSPACE}`, run `bash {SEED_SCRIPT}` to load the provided inputs.\n\n{instruction}"


def nl2bash_oracle(task: TaskFiles, path: str) -> str | Rejected:
    """Use the public seed script for the oracle and permit a silent command."""
    if SEED_SCRIPT.lstrip("/") not in task.files:
        return Rejected(ConvertStatus.UNSUPPORTED_VARIANT, "The public seed script is missing")
    if path == APPEND_TASK:
        return (
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            f"bash {SEED_SCRIPT}\n"
            f"{{ printf '%s\\n' dev-3.2.4 >> {APPEND_PATH}; }} > {OUTPUT_PATH} 2>&1\n"
        )
    if path == GREP_TASK:
        return (
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            f"bash {SEED_SCRIPT}\n"
            f"grep -rHw --include='*.txt' -- needle {WORKSPACE} > {OUTPUT_PATH} 2>&1\n"
        )
    solve = task.get_text(SOLVE_SH)
    if not solve or solve.count(_ARCHIVED_SEED_CALL) != 1:
        return Rejected(ConvertStatus.UNSUPPORTED_VARIANT, "The archive has no supported oracle seed call")
    return (
        solve.replace(_ARCHIVED_SEED_CALL, f"bash {SEED_SCRIPT} || exit 1\n")
        .replace(_ARCHIVED_MARKER, "")
        .replace(_ARCHIVED_NONEMPTY_CHECK, "")
    )


def convert_nl2bash(task: TaskFiles, *, path: str, reference: RuntimeReference) -> ConvertedTask | Rejected:
    """Package runtime evidence, the checker and the public seed script."""
    instruction = nl2bash_instruction(task, path)
    if isinstance(instruction, Rejected):
        return instruction
    solve = nl2bash_oracle(task, path)
    if isinstance(solve, Rejected):
        return solve
    solution = solve.encode()
    if hashlib.sha256(solution).hexdigest() != reference.oracle_sha256:
        return Rejected(ConvertStatus.NULL_GRADER, "The oracle changed after the capture was generated")
    if path == APPEND_TASK and (APPEND_PATH not in reference.file_sha256 or reference.expected_output != ""):
        return Rejected(ConvertStatus.NULL_GRADER, "The append requires both its silent capture and its final file")
    return ConvertedTask(
        instruction=instruction,
        spec=ScriptSpec(path=CHECKER.name, args=(OUTPUT_PATH,), workspace="/"),
        dockerfile=task.text(DOCKERFILE),
        tags=("shell", "bash", "nl2bash", "terminal", "dcagent2"),
        language="bash",
        data_files={
            f"tests/{CHECKER.name}": CHECKER.read_bytes(),
            f"tests/{DATA_NAME}": reference.model_dump_json(include={"expected_output", "file_sha256"}).encode(),
            **task.under("setup_files/"),
        },
        solution_files={SOLVE_SH: solution},
    )
