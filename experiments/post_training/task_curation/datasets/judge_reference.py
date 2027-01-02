# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Golden control for judge tasks whose references are the source's own answers."""

from taskcompendium.models import TaskSpec, verifyit_spec
from taskcompendium.pipeline.controls import answer_reply, reference_reply
from taskcompendium.pipeline.models import Reply
from verifyit.spec import JudgeSpec


def reference_golden(task: TaskSpec) -> Reply | None:
    """The task's own first reference answer as the known-correct control submission.

    A judge task submits its reference verbatim so the judge can return a verdict on it;
    every other task uses verifyit's own reference reply.
    """
    spec = verifyit_spec(task.grader)
    if isinstance(spec, JudgeSpec) and spec.references:
        return answer_reply(task, spec.references[0])
    return reference_reply(task)
