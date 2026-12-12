# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Package a source scorer with each task's private grading inputs."""

import hashlib
import json
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any

from shellbox.image import TaskResource
from verifyit.spec import EmptyOutputPolicy, JudgeSpec

from taskcompendium.grader import GraderPackage
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import (
    EnvironmentRequirements,
    FileReward,
    GraderMachine,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
)
from taskcompendium.runtime.grading import JUDGE_SPEC_PATH
from taskcompendium.runtime.resources import inline_resource, resource_bytes

SCORERS = Path(__file__).parent / "scorers"
DEPENDENCIES = {
    "pdbthink": ("pdbthink.py",),
    "genomeqa": ("genomeqa.py",),
    "gsm8k_cot": ("math.py", "minerva.py", "amc.py", "relations.py"),
    "minerva_math": ("math.py", "minerva.py", "amc.py", "relations.py"),
    "minerva_math_verify": ("math.py", "minerva.py", "amc.py", "relations.py"),
    "bbh_cot": ("choices.py",),
    "boxed_math": ("math.py", "amc.py", "minerva.py", "relations.py"),
    "amc": ("amc.py",),
    "olympiad": ("olympiad.py", "math.py", "amc.py", "minerva.py", "relations.py"),
    "facts_grounding": ("facts_grounding.py",),
    "gpqa": ("choices.py",),
    "mmlu_pro": ("choices.py",),
    "zeroeval_mcqa": ("zeroeval.py",),
    "chembench": ("chembench.py",),
    "lexam_mcq": ("lexam.py",),
    "mrcr": ("long_context.py",),
    "graphwalks": ("long_context.py",),
    "longbench_v2": ("longbench_v2.py",),
    "nupa": ("nupa.py", "nupa_preparation.py"),
    "jee": ("jee.py", "amc.py"),
    "harness_generation": ("harness_generation.py", "minerva.py", "amc.py"),
    "arc_agi": ("arc_agi.py",),
    "ifeval": ("instructions.py", "instruction_spec.py"),
    "ifbench": ("instructions.py", "instruction_spec.py"),
}


@cache
def scorer_files(scorer: str) -> tuple[TaskResource, ...]:
    paths = ["__init__.py", "main.py", "lm-evaluation-harness-MIT.txt", *DEPENDENCIES[scorer]]
    if scorer == "ifbench":
        paths.extend(
            str(path.relative_to(SCORERS))
            for path in sorted((SCORERS / scorer).rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
        )
    return tuple(inline_resource("source_grader/" + path, (SCORERS / path).read_bytes()) for path in paths)


def scorer_revision(scorer: str) -> str:
    """Include the scorer, entry point and dependency bytes in the corpus identity."""
    digest = canonical_sha256(
        {
            "package.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            **{resource.path: hashlib.sha256(resource_bytes(resource)).hexdigest() for resource in scorer_files(scorer)},
        }
    )
    return "source-script-v1-" + digest[:16]


def source_package(
    scorer: str,
    config: Mapping[str, Any],
    *,
    environment: EnvironmentRequirements,
    judge: JudgeSpec | None = None,
    timeout: float = 60,
) -> GraderPackage:
    """Package the pinned source scorer for a fresh Shellbox verifier machine.

    With a ``judge``, the scorer's command names the path where the runtime stages its contract.
    """
    judge_argv = () if judge is None else ("--judge-spec", JUDGE_SPEC_PATH)
    grader = ScriptGrader(
        argv=("python3", "-m", "source_grader.main", scorer, *judge_argv),
        cwd="/tests",
        placement=GraderMachine(environment=environment),
        judge=judge,
        empty_output=EmptyOutputPolicy.GRADE,
        answer_path="/app/answer.txt",
        timeout=timeout,
        reward=FileReward(
            files=(RewardFile(path="/app/verdict.json", format=RewardFileFormat.VERDICT_JSON),),
        ),
    )
    resource = inline_resource("config.json", json.dumps(dict(config), allow_nan=False, sort_keys=True).encode())
    return GraderPackage(grader, (*scorer_files(scorer), resource))
