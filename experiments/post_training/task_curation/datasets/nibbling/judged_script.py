# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade one reply with a Nibbling package's own judge script.

Each script calls its judge model itself. The runtime gives it a relay on the grading machine that forwards to
the run's endpoint for that judge model and holds the real key, so a package needs only the relay's address, its key
variable and the endpoint's name for the model. The prompts, retries and scoring stay the package's.
"""

from taskcompendium.importers.harbor.package import PACKAGE_REWARD
from taskcompendium.models import EnvironmentRequirements, GraderMachine, ScriptGrader
from verifyit.modes.grade_judge import API_KEY_ENV
from verifyit.spec import RUBRIC_CHECKLIST, JudgeSpec

JUDGE_KEY_VARIABLE = API_KEY_ENV
ANSWER_PATH = "/workspace/answer.txt"


def judged_script(
    argv: tuple[str, ...],
    environment: EnvironmentRequirements,
    *,
    model: str,
    criteria: tuple[str, ...],
    request_timeout: float,
    timeout: float,
) -> ScriptGrader:
    """Run ``argv`` against the final reply, with ``model`` behind the judge relay.

    ``criteria`` records what the script asks its judge; the script words the questions itself.
    A judge that gives no usable verdict exits nonzero without a reward, which is a grading failure, not a zero.
    """
    return ScriptGrader(
        argv=argv,
        cwd="/",
        placement=GraderMachine(environment=environment),
        answer_path=ANSWER_PATH,
        reward=PACKAGE_REWARD,
        timeout=timeout,
        judge=JudgeSpec(rubric=RUBRIC_CHECKLIST, criteria=criteria, model=model, request_timeout=request_timeout),
    )
