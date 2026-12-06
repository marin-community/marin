# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ship a vendored verifyit grader family with a row's hidden grading contract.

A converter stages the family's scorers below ``tests/scorers`` and the row's grading fields as
``tests/contract.json``. The registered verifyit mode loads the staged scorers at grade time in a
fresh grader machine and reads the contract, so the vendored upstream bytes stay outside
``src/verifyit``, out of the published wheel and of the staged grading runtime.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from shellbox.image import TaskResource
from verifyit.spec import CascadeSpec, LitmusSpec, Spec
from verifyit.vendored import vendored_path

from taskcompendium.grader import GraderPackage, verifyit_package
from taskcompendium.models import EnvironmentRequirements, GraderMachine
from taskcompendium.runtime.resources import inline_resource


@dataclass(frozen=True)
class VendoredFamily:
    """The registered mode and vendored scorer modules of one grader family."""

    spec: type[Spec]
    modules: tuple[str, ...]


FAMILIES: dict[str, VendoredFamily] = {
    "cascade": VendoredFamily(CascadeSpec, ("mcqa.py", "structured_outputs.py", "math_with_judge.py")),
    "litmus": VendoredFamily(LitmusSpec, ("litmus_score.py",)),
}


def vendored_grader(
    family: str,
    contract: Mapping[str, Any],
    *,
    environment: EnvironmentRequirements,
) -> GraderPackage:
    """A placed verifyit grader for ``family``, with its staged scorers and row contract.

    The grader machine runs the family's registered mode, which reads ``contract.json`` and the
    staged scorers below ``scorers/`` under ``/tests``. The family's ``LICENSE`` is staged beside
    them so every shipped package carries its upstream grant.
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown vendored grader family: {family}")
    record = FAMILIES[family]
    root = vendored_path(family)
    files: list[TaskResource] = [inline_resource("scorers/LICENSE", (root / "LICENSE").read_bytes())]
    for module in record.modules:
        files.append(inline_resource(f"scorers/{module}", (root / "scorers" / module).read_bytes()))
    files.append(inline_resource("contract.json", json.dumps(dict(contract), allow_nan=False, sort_keys=True).encode()))
    return verifyit_package(
        record.spec(),
        tuple(files),
        placement=GraderMachine(environment=environment),
    )
