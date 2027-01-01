# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind solver-facing input/output examples to actual stdio verifier cases."""

import re
from dataclasses import replace
from pathlib import PurePosixPath

from taskcompendium.grader import verifyit_package
from taskcompendium.models import TaskResource, TaskSpec, VerifyitGrader
from taskcompendium.runtime.resources import inline_resource, resource_bytes
from taskcompendium.submission import final_user_text
from verifyit.spec import Compare, StdioSpec

SAMPLE_HEADER = (
    r"^[ \t]*(?:#{{1,6}}[ \t]+)?(?:\*\*)?(?:sample|example)[ \t]+{kind}"
    r"(?:[ \t]+(?P<{kind}_index>\d+))?[ \t]*:?(?:\*\*)?[ \t]*\n"
)
SAMPLE_BLOCK = r"[ \t]*```(?:text|plaintext)?[ \t]*\n(?P<{kind}_body>[\s\S]*?)^[ \t]*```[ \t]*$"
SAMPLES = re.compile(
    SAMPLE_HEADER.format(kind="input")
    + SAMPLE_BLOCK.format(kind="input")
    + r"\s*"
    + SAMPLE_HEADER.format(kind="output")
    + SAMPLE_BLOCK.format(kind="output"),
    re.IGNORECASE | re.MULTILINE,
)
SAMPLE_REPLAY = "stdio_sample_oracle"


def samples_in_prompt(task: TaskSpec) -> tuple[tuple[bytes, bytes], ...]:
    prompt = final_user_text(task.context.events)
    matches = tuple(SAMPLES.finditer(prompt))
    sample_headers = sum(
        len(re.findall(SAMPLE_HEADER.format(kind=kind), prompt, re.IGNORECASE | re.MULTILINE))
        for kind in ("input", "output")
    )
    if sample_headers != 2 * len(matches):
        return ()
    if any(match["input_index"] != match["output_index"] for match in matches):
        return ()
    return tuple((match["input_body"].encode(), match["output_body"].encode()) for match in matches)


def stdio_case_bytes(task: TaskSpec, spec: StdioSpec) -> set[tuple[bytes, bytes]]:
    """Read the existing verifier case pairs from their declared resources."""
    directory = PurePosixPath(spec.cases)
    files = {
        PurePosixPath(item.path): item
        for item in task.resources.verifier
        if PurePosixPath(item.path).is_relative_to(directory)
    }
    paired = set()
    for path, item in files.items():
        if not path.name.startswith("input_") or path.suffix != ".txt":
            continue
        output_name = path.name.replace("input_", "output_", 1)
        candidates = (path.with_name(output_name), directory / "outputs" / output_name, directory / output_name)
        expected = next((files[candidate] for candidate in candidates if candidate in files), None)
        if expected is not None:
            paired.add((resource_bytes(item), resource_bytes(expected)))
    return paired


def samples_match_cases(task: TaskSpec, spec: StdioSpec, samples: tuple[tuple[bytes, bytes], ...]) -> bool:
    """Find every public example among the private verifier's paired cases."""
    return set(samples) <= stdio_case_bytes(task, spec)


def sample_replay_task(task: TaskSpec, spec: StdioSpec) -> TaskSpec:
    """Grade the oracle against the public examples in the same fresh verifier image."""
    assert isinstance(task.grader, VerifyitGrader)
    samples = samples_in_prompt(task)
    if not samples:
        raise ValueError("A stdio task needs samples before replay")
    cases = "visible-samples"
    resources: tuple[TaskResource, ...] = tuple(
        resource
        for index, (given, expected) in enumerate(samples, start=1)
        for resource in (
            inline_resource(f"{cases}/input_{index}.txt", given),
            inline_resource(f"{cases}/output_{index}.txt", expected),
        )
    )
    grader = verifyit_package(
        replace(spec, cases=cases, compare=Compare.LITERAL, min_cases=len(samples), special_judge=None),
        placement=task.grader.placement,
    ).grader
    supporting = tuple(item for item in task.resources.verifier if not PurePosixPath(item.path).is_relative_to(cases))
    return task.model_copy(
        update={
            "grader": grader,
            "resources": task.resources.model_copy(update={"verifier": (*supporting, *resources)}),
        }
    )
