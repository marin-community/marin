# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SWE-bench Science with native isolated grading.

Task materials retain their upstream licenses.
"""

import base64
import re
import shlex
import tomllib
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from shellbox.image import InlineFile, TaskResource
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.evaluation.spec import AgentEpisode, EpisodeInputs, EpisodeLimits, PiAgent
from taskcompendium.importers.harbor.package import (
    AGENT_CAPABILITIES,
    INSTRUCTION,
    LOG_DIRECTORIES,
    TEST_SCRIPT,
)
from taskcompendium.importers.harbor.sources import LoweredSource, extend_source
from taskcompendium.models import (
    AnswerType,
    ArtifactKind,
    ConversationInput,
    EnvironmentRequirements,
    FileReward,
    GraderMachine,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    TaskSpec,
    TextMessage,
    VerifierArtifact,
    VerifierCommand,
)
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import IntendedUse, RawRow
from taskcompendium.runtime.environment import task_shell

from experiments.evaluation.benchmark import EvaluationBenchmark, fixed_benchmarks
from experiments.evaluation.benchmarks.harbor import (
    EPISODE_LABEL,
    FULL_CONTEXT_MAX_OUTPUT_TOKENS,
    FULL_CONTEXT_PROTOCOL,
    MODEL_TURN_TIMEOUT,
    PI_MAX_OUTPUT_TOKENS,
    harbor_item,
    harbor_protocol,
    pi_install,
)
from experiments.evaluation.preparation import EvaluationCorpusRecipe, prepare_evaluation
from experiments.post_training.task_curation.harbor_packages import extract_package, package_rows
from experiments.post_training.task_curation.pipeline import CurationRecipe, HarborRepoSource
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "OpenMOSS-Team/SWE-bench-Science"
REVISION = "997408298e8e4d09978b1120b95c4540d1a71bcb"
VERSION = "2026.12.13"
BENCHMARK = "swebench-science"
# The validation workspace accepts 10 GiB per solver. https://github.com/marin-community/marin/issues/12108
SOLVER_DISK_MB = 10 * 1024
PI = PiAgent(version="0.87.0", thinking="xhigh", setup_timeout=360)
PATCH = "/logs/artifacts/model.patch"
REWARD = "/logs/verifier/reward.json"

# The pinned task 057 image builds the clean Cython extensions when the image is
# created. Its verifier rebuilds after applying the submission, before the test
# grader can write a reward. Preserve that order and score an ordinary Cython
# compile failure from the patched tree. Other build failures retain their exit.
_CYTHON_VERIFIER = """set -eu
patch=$1
reward=$2
mkdir -p "${reward%/*}"
git config --global --add safe.directory "$PWD"
git reset --hard HEAD
git clean -ffd
if [ -s "$patch" ]; then
    git apply --binary "$patch"
fi
build_log=$(mktemp)
trap 'rm -f "$build_log"' EXIT
if (cd source && python setup.py build_ext --inplace) >"$build_log" 2>&1; then
    cat "$build_log"
    python /tests/grader.py
else
    status=$?
    cat "$build_log"
    if [ "$status" -eq 1 ] && [ -s "$patch" ] &&
        grep -q '^Cython[.]Compiler[.]Errors[.]CompileError:' "$build_log"; then
        printf '%s\\n' '{"reward":0,"detail":{"failure":"cython_compile"}}' >"$reward"
        exit 0
    fi
    exit "$status"
fi
"""


def benchmark_rows(path: StoragePath, context: ConversionContext) -> Iterator[dict]:
    # Task 019 requires permission to modify pycisTopic (clause 10(i)).
    # https://github.com/aertslab/pycisTopic/blob/cb5f54111d2affd89ad732c20c14dab6138026f0/LICENSE.txt#L19-L26
    if path.name != "task_019.tar.gz":
        yield from package_rows(path, context)


def _offline_image(image: str, *, os: str, allow_internet: bool) -> str:
    if allow_internet or os != "linux" or not re.fullmatch(r"[^@]+@sha256:[0-9a-f]{64}", image):
        raise ValueError("SWE-bench Science requires offline digest-pinned Linux images")
    # Skopeo accepts repository@digest, including registries with ports.
    return re.sub(r":[^/:@]+(?=@)", "", image)


def lower_package(directory: Path, row: RawRow) -> TaskSpec:
    """Build a TaskSpec directly from a pinned SWE-bench Science release package."""
    config = tomllib.loads((directory / "task.toml").read_text())
    agent, verifier = config["agent"], config["verifier"]
    solver_env, verifier_env = config["environment"], verifier["environment"]
    if config["schema_version"] != "1.3" or verifier["environment_mode"] != "separate":
        raise ValueError("Expected SWE-bench Science's schema 1.3 separate-verifier release")
    if config.get("artifacts") != [PATCH]:
        raise ValueError(f"Expected the sole SWE-bench Science artifact to be {PATCH}")
    if any(role["network_mode"] != "no-network" for role in (agent, verifier)):
        raise ValueError("SWE-bench Science requires the native no-network protocol")

    solver = LoweredSource(
        _offline_image(solver_env["docker_image"], os=solver_env["os"], allow_internet=solver_env["allow_internet"]),
        None,
        solver_env["workdir"],
    )
    solver = extend_source(solver, pi_install(PI))
    hook = (directory / "pre_artifacts.sh").read_text()
    command = f"cd {shlex.quote(solver_env['workdir'])} && sh -c {shlex.quote(hook)}"
    episode = EpisodeInputs(
        agent_timeout=agent["timeout_sec"],
        verifier_timeout=verifier["timeout_sec"],
        cpus=solver_env["cpus"],
        memory_mb=solver_env["memory_mb"],
        storage_mb=SOLVER_DISK_MB,
        network=NetworkPolicy.DENY,
    )
    return TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=(directory / INSTRUCTION).read_text()),)),
        environment_requirements=EnvironmentRequirements(
            capabilities=AGENT_CAPABILITIES,
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image=solver.docker_image,
            docker_build=solver.docker_build,
            working_directory=solver.workdir,
            setup_commands=(LOG_DIRECTORIES,),
            environment_variables={**solver_env.get("env", {}), **agent.get("env", {})},
        ),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=(
                ("bash", "-c", _CYTHON_VERIFIER, "cython-verifier", PATCH, REWARD)
                if directory.name == "task_057"
                else ("bash", TEST_SCRIPT)
            ),
            cwd=verifier_env["workdir"],
            answer_path=None,
            timeout=verifier["timeout_sec"],
            reward=FileReward(files=(RewardFile(path=REWARD, format=RewardFileFormat.JSON),)),
            placement=GraderMachine(
                environment=EnvironmentRequirements(
                    command_semantics=CommandSemantics.LINUX_PROCESS,
                    docker_image=_offline_image(
                        verifier_env["docker_image"],
                        os=verifier_env["os"],
                        allow_internet=verifier_env["allow_internet"],
                    ),
                    working_directory=verifier_env["workdir"],
                    environment_variables={**verifier_env.get("env", {}), **verifier.get("env", {})},
                ),
                collect=(VerifierCommand(argv=task_shell(command), timeout=300),),
                artifacts=(VerifierArtifact(source=PATCH, target=PATCH, kind=ArtifactKind.FILE),),
            ),
        ),
        resources=ResourceGroups(
            verifier=(
                TaskResource(
                    path="grader.py",
                    source=InlineFile(
                        content_base64=base64.b64encode((directory / "tests/grader.py").read_bytes()).decode("ascii")
                    ),
                    mode="0644",
                ),
            )
        ),
        tags=("eval",),
        labels={"harbor_path": directory.name, EPISODE_LABEL: episode.model_dump_json()},
    )


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec:
    with TemporaryDirectory(prefix=f"{BENCHMARK}-") as root:
        package = Path(root) / row.data["name"]
        extract_package(row.data["archive"], package)
        return lower_package(package, row)


# Published recipe name shared across SWE-bench Science protocols so task IDs stay identical.
_RECIPE_DATASET = f"{BENCHMARK}-pi-xhigh"


def _source(
    protocol_name: str, *, max_input_tokens: int | None, max_output_tokens: int
) -> RlDataSource[EvaluationCorpusRecipe]:
    episode = AgentEpisode(
        harness=PI,
        max_input_tokens=max_input_tokens,
        limits=EpisodeLimits(
            max_turns=None,
            max_total_tokens=None,
            model_turn_timeout=MODEL_TURN_TIMEOUT,
            total_turn_timeout=None,
            verifier_timeout=None,
            attempt_timeout=10800,
        ),
    )
    recipe = CurationRecipe(
        name=f"harbor-{_RECIPE_DATASET}",
        version=VERSION,
        intended_use=IntendedUse.EVAL,
        source=HarborRepoSource(DATASET, REVISION, read=benchmark_rows, root="tasks"),
        convert=convert,
    )
    return RlDataSource(
        info=SourceInfo(
            upstream_dataset=_RECIPE_DATASET,
            upstream_name="SWE-bench Science",
            origin=SourceOrigin.HARBOR,
            build_path="Harbor",
            data_restriction=DataRestriction.OPEN,
            family="agentic",
            tags=("eval", "source:harbor", "agentic", "multi-turn", "benchmark"),
            task_format=TaskFormat.HARBOR,
        ),
        config=EvaluationCorpusRecipe(
            recipe,
            harbor_protocol(
                BENCHMARK,
                VERSION,
                max_output_tokens=max_output_tokens,
                requires_judge=False,
                trials=1,
            ),
            partial(harbor_item, agent=episode),
            protocol_name=protocol_name,
            agent=episode,
        ),
        pipeline=prepare_evaluation,
    )


def benchmarks() -> list[EvaluationBenchmark]:
    return fixed_benchmarks(
        [
            _source("pi-xhigh", max_input_tokens=65536, max_output_tokens=PI_MAX_OUTPUT_TOKENS),
            _source(
                FULL_CONTEXT_PROTOCOL,
                max_input_tokens=None,
                max_output_tokens=FULL_CONTEXT_MAX_OUTPUT_TOKENS,
            ),
        ]
    )
