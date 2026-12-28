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
from pathlib import Path

from taskcompendium.runtime import shared_pytest, shared_source

SOURCE_INPUT = "setup_files/taskcompendium-source-input.zlib"
CONTROLLER = "environment/taskcompendium-shared/control.py"
SHARED_CONTROLLER = "environment/taskcompendium-shared/shared_pytest.py"


def _embedded_controller(package: Path) -> tuple[bytes, bytes] | None:
    """The package's controller bytes, or None when it carries no shared-source controller."""
    source_input, controller, shared = (package / name for name in (SOURCE_INPUT, CONTROLLER, SHARED_CONTROLLER))
    if not all(path.is_file() for path in (source_input, controller, shared)):
        return None
    return controller.read_bytes(), shared.read_bytes()


def repair_embedded_grader(package: Path) -> bool:
    """Replace a sealed package's embedded controller with the maintained copies.

    Returns whether the package changed. Raises when the package's embedded controller
    differs from the hash its own contract pins, so an unexpected release cannot be
    silently re-bound to different grading code.
    """
    embedded = _embedded_controller(package)
    if embedded is None:
        return False
    controller, shared = embedded
    source_input = package / SOURCE_INPUT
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
        return False
    contract["harness_sha256"] = hashlib.sha256(installed).hexdigest()
    runner["shared_controller_sha256"] = hashlib.sha256(installed_shared).hexdigest()
    source_input.write_bytes(zlib.compress(json.dumps(payload).encode()))
    (package / CONTROLLER).write_bytes(installed)
    (package / SHARED_CONTROLLER).write_bytes(installed_shared)
    return True
