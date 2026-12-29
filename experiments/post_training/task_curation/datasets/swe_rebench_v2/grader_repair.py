# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Embed the maintained shared-source controller in a sealed SWE-rebench package.

A sealed package ships its grading controller as image build inputs
(``environment/taskcompendium-shared/control.py`` and ``shared_pytest.py``), and its setup
payload binds both files' SHA-256 values into the integrity contract. The controller the
2026-12-11 release embeds captures the source ``test.sh`` stdout with a plain write into
``test_output.log``, the same file that script writes with ``| cat >``; the harness's own
lines then land at the capture stream's old offset and overwrite the source's test results,
so a fully passing suite can be scored 0. Replacing both files with the maintained copies
and re-binding their hashes repairs the grader without changing anything else the package
declares. The pinned hashes make the substitution checkable: a package whose embedded
controller no longer matches its own contract fails closed instead of being repaired.
"""

import hashlib
import json
import zlib
from enum import StrEnum
from pathlib import Path

from taskcompendium.models import TaskSpec
from taskcompendium.runtime import shared_pytest, shared_source

from experiments.post_training.task_curation.datasets.swe_rebench_v2.grader_warmup import SOURCE_INPUT

CONTROLLER = "environment/taskcompendium-shared/control.py"
SHARED_CONTROLLER = "environment/taskcompendium-shared/shared_pytest.py"


class GraderRepair(StrEnum):
    """What a package's embedded controller needed."""

    ABSENT = "absent"
    REPAIRED = "repaired"
    MAINTAINED = "maintained"


def repair_embedded_grader(package: Path) -> GraderRepair:
    """Replace a sealed package's embedded controller with the maintained copies.

    Raises when the package's embedded controller differs from the hash its own contract
    pins, so an unexpected release cannot be silently re-bound to different grading code.
    """
    source_input, controller_path, shared_path = (
        package / name for name in (SOURCE_INPUT, CONTROLLER, SHARED_CONTROLLER)
    )
    if not all(path.is_file() for path in (source_input, controller_path, shared_path)):
        return GraderRepair.ABSENT
    controller, shared = controller_path.read_bytes(), shared_path.read_bytes()
    payload = json.loads(zlib.decompress(source_input.read_bytes()))
    contract = payload["contract"]
    if hashlib.sha256(controller).hexdigest() != contract["harness_sha256"]:
        raise ValueError(f"Sealed package embeds a controller that differs from its contract: {package}")
    runner = contract["native"]
    if hashlib.sha256(shared).hexdigest() != runner["shared_controller_sha256"]:
        raise ValueError(f"Sealed package embeds a shared controller that differs from its contract: {package}")

    installed = Path(shared_source.__file__).read_bytes()
    installed_shared = Path(shared_pytest.__file__).read_bytes()
    if controller == installed and shared == installed_shared:
        return GraderRepair.MAINTAINED
    contract["harness_sha256"] = hashlib.sha256(installed).hexdigest()
    runner["shared_controller_sha256"] = hashlib.sha256(installed_shared).hexdigest()
    source_input.write_bytes(zlib.compress(json.dumps(payload).encode()))
    controller_path.write_bytes(installed)
    shared_path.write_bytes(installed_shared)
    return GraderRepair.REPAIRED


def unseal_row(row: dict) -> dict:
    """A published row's task document, checked against the checksum the row records."""
    encoded = row["task_spec"]
    if hashlib.sha256(encoded.encode()).hexdigest() != row["task_sha256"]:
        raise ValueError(f"Task checksum mismatch at {row['path']}")
    return json.loads(encoded)


def reseal_row(row: dict, task: dict) -> dict:
    """Re-encode a modified task document and re-bind its row checksum."""
    encoded = json.dumps(task, ensure_ascii=False)
    TaskSpec.model_validate_json(encoded)
    return {**row, "task_spec": encoded, "task_sha256": hashlib.sha256(encoded.encode()).hexdigest()}
