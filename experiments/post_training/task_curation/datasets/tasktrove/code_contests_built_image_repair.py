# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Republish the pinned code-contests built-image envelopes with the v4 reward payload.

The exclusion claim: the pinned payload reads only numeric rewards and can hide
verifier failures. The pinned rows run the same verifyit harness against the
same digest-pinned image the converter-v4 release serves — only the grader's
reward pointer differs (a bare number from ``/logs/verifier/reward.txt`` instead
of the structured ``/logs/verifier/verdict.json`` verdict). The repair unwraps
each published envelope, rebinds the reward payload to the converter-v4 verdict
shape, keeps every other task contract byte-identical, and retargets the row
identity. The population is oracle-less, so the controls stage runs the
documented no-oracle control per task.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.models import FileReward, RewardFileFormat, ScriptGrader, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import NormalizationChange, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.tasktrove.code import EXECUTABLE_CONTROLS
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    TASK_SPEC_COLUMN,
    RowConverterBinding,
    canonical_envelope_row,
    retarget_row_identity,
)

PINNED_REWARD_PATH = "/logs/verifier/reward.txt"
V4_REWARD_PATH = "/logs/verifier/verdict.json"

V4_REWARD_REASON = (
    "The pinned reward payload read a bare number from /logs/verifier/reward.txt, which can "
    "hide verifier failures; the republished grader reads the structured verdict the release's "
    "own verifyit harness writes"
)


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask:
    """One pinned envelope row: unwrap it, rebind the v4 reward payload, retarget identity."""
    canonical = canonical_envelope_row(row)
    original = TaskSpec.model_validate_json(canonical.data[TASK_SPEC_COLUMN])
    grader = original.grader
    if not isinstance(grader, ScriptGrader) or grader.environment is None:
        raise ValueError("code-contests built-image repair requires the shipped script grader and its environment")
    if grader.environment.docker_image is None:
        raise ValueError("the built-image repair requires the release's pinned grader image")
    reward = grader.reward
    if not isinstance(reward, FileReward) or len(reward.files) != 1:
        raise ValueError("the pinned reward payload must carry exactly one reward file")
    pinned = reward.files[0]
    if pinned.path != PINNED_REWARD_PATH or pinned.format != "number":
        raise ValueError(f"unexpected pinned reward payload: {pinned.path} ({pinned.format})")
    repaired_reward = reward.model_copy(
        update={"files": (pinned.model_copy(update={"path": V4_REWARD_PATH, "format": RewardFileFormat.VERDICT_JSON}),)}
    )
    repaired_task = original.model_copy(update={"grader": grader.model_copy(update={"reward": repaired_reward})})
    repaired, identity = retarget_row_identity(repaired_task, row)
    changes = (
        *identity,
        NormalizationChange(
            field="grader.reward",
            reason=V4_REWARD_REASON,
            original=reward.model_dump_json(),
            replacement=repaired_reward.model_dump_json(),
        ),
    )
    return NormalizedTask(repaired, changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    # The digest-pinned grader image is the release's own build — the same image
    # the converter-v4 release serves; no environment is rebuilt.
    grader=None,
    controls=EXECUTABLE_CONTROLS,
)
