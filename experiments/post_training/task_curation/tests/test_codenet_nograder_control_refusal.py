# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A NoGrader (native-package) source's control pass refuses, by design.

The codenet rows are native Harbor packages whose verifier is the package's own
tests/test.sh executed inside the trial — the task carries a NoGrader, so the
controls stage marks every grader check ``unsupported`` ("A none grader has no
controls") and ``control_pass`` fails the stage closed. This regression test
pins that measured refusal (the 2026-12-02 e0faa0ef attempt: all 12 sampled
tasks, 24 unsupported checks, source not admitted) so a future admission route
for native-package populations is a deliberate ruling, not an accident.
"""

import pytest
from taskcompendium.models import TaskSpec, TextMessage

from experiments.post_training.task_curation.datasets.tasktrove import codenet_case_regeneration_repair as binding
from experiments.post_training.task_curation.ingest_stages.backend import control_pass


def nograder_task(task_id: str) -> TaskSpec:
    return TaskSpec.model_validate(
        {
            "id": task_id,
            "source": {"dataset": "fixture", "revision": "0" * 40, "row": "tasks.parquet:0", "importer_revision": "r"},
            "context": {"events": [TextMessage(role="user", content="solve").model_dump()]},
            "environment_requirements": {"command_semantics": "linux_process"},
            "answer_type": "text",
            "answer_format": {"kind": "plain_text"},
            "grader": {"kind": "none", "reason": "The native Harbor Trial executes this package's declared verifier"},
        }
    )


def test_control_pass_refuses_a_nograder_population():
    sampled = [nograder_task(f"task-{index}") for index in range(3)]
    with pytest.raises(ValueError, match="reference or noop grading control failed"):
        control_pass(
            sampled,
            controls=binding.INGEST_CONVERTER.controls,
            machines=None,
            judge=None,
            root="unused-the-refusal-precedes-the-seal",
            refusal="reference or noop grading control failed; source cannot be admitted",
        )
