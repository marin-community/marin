# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""An OpenSWE cohort admits a task only on the repository license its package records."""

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    NoGrader,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.atlas_v2.adapters.main_converter import convert_prebuilt_cohort_rows
from experiments.post_training.task_curation.datasets.tasktrove.openswe_task_licenses import (
    TaskLicensePolicy,
    decide_task_license,
)
from experiments.post_training.task_curation.prebuilt import TASK_SPEC_COLUMN, PrebuiltCohort
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

SOURCE_ID = "TaskTrove:GAIR__OpenSWE__openswe_oss"


def _task(task_id: str, license_id: str | None) -> TaskSpec:
    """One OpenSWE-shaped task whose package records the repository license."""
    metadata = "" if license_id is None else f'[metadata]\nupstream_license = "{license_id}"\n'
    return TaskSpec(
        id=task_id,
        context=ConversationInput(events=(TextMessage(role="user", content="Fix the failing test."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=NoGrader(reason="the native trial runs the package's verifier"),
        source=Source(dataset="open-athena/task-trove", revision="ec049a4f", row=task_id, importer_revision="1"),
        resources=ResourceGroups(verifier=(inline_resource("task.toml", metadata.encode()),)),
    )


def _source(policy: TaskLicensePolicy | None) -> RlDataSource[PrebuiltCohort]:
    return RlDataSource(
        config=PrebuiltCohort(
            name="tasktrove-gair__openswe__openswe_oss",
            version="2026.12.15.1",
            repo="open-athena/tasktrove-gair-openswe-oss-base-only-20261215-v1",
            revision="f63e303750661a9172c1bbf9921c3fefab24ab78",
            expected_rows=4,
            task_license_policy=policy,
        ),
        info=SourceInfo(
            origin=SourceOrigin.TASKTROVE,
            upstream_dataset="GAIR__OpenSWE__openswe_oss",
            upstream_name="GAIR/OpenSWE__openswe_oss",
            build_path="campaign release",
            data_restriction=DataRestriction.OPEN,
        ),
    )


def test_permissive_tasks_are_kept_with_their_license_and_attribution():
    mit = decide_task_license(_task("octo__alpha-1.tar.gz", "mit"), TaskLicensePolicy.PERMISSIVE)
    cc_by = decide_task_license(_task("octo__beta-2.tar.gz", "cc-by-4.0"), TaskLicensePolicy.PERMISSIVE)

    assert mit.keep and mit.license_id == "mit" and mit.attribution is None
    assert cc_by.keep and cc_by.license_id == "cc-by-4.0"
    assert cc_by.attribution == "octo/beta under cc-by-4.0, task octo__beta-2.tar.gz"


def test_non_permissive_and_unrecorded_licenses_are_dropped_with_their_reason():
    agpl = decide_task_license(_task("octo__gamma-3.tar.gz", "agpl-3.0"), TaskLicensePolicy.PERMISSIVE)
    absent = decide_task_license(_task("octo__delta-4.tar.gz", None), TaskLicensePolicy.PERMISSIVE)

    assert not agpl.keep and agpl.reason == "non-permissive repository license: agpl-3.0"
    assert not absent.keep and absent.reason == "missing: task package records no upstream_license"


def test_converting_the_cohort_drops_non_permissive_tasks_recording_each_reason():
    rows = [
        {TASK_SPEC_COLUMN: _task("octo__alpha-1.tar.gz", "mit").model_dump_json()},
        {TASK_SPEC_COLUMN: _task("octo__gamma-3.tar.gz", "agpl-3.0").model_dump_json()},
        {TASK_SPEC_COLUMN: _task("octo__beta-2.tar.gz", "cc-by-4.0").model_dump_json()},
        {TASK_SPEC_COLUMN: _task("octo__delta-4.tar.gz", None).model_dump_json()},
    ]

    result = convert_prebuilt_cohort_rows(source=_source(TaskLicensePolicy.PERMISSIVE), rows=rows, intended_use="train")

    assert [task.task_id for task in result.tasks] == ["octo__alpha-1.tar.gz", "octo__beta-2.tar.gz"]
    assert result.tasks[0].metadata["upstream_license"] == "mit"
    assert result.tasks[1].metadata["attribution"] == "octo/beta under cc-by-4.0, task octo__beta-2.tar.gz"
    assert result.raw_rows == 4 and result.rejected_rows == 2
    assert result.rejection_reasons == {
        "non-permissive repository license: agpl-3.0": 1,
        "missing: task package records no upstream_license": 1,
    }
    assert {(item.task_id, item.reason) for item in result.rejections} == {
        ("octo__gamma-3.tar.gz", "non-permissive repository license: agpl-3.0"),
        ("octo__delta-4.tar.gz", "missing: task package records no upstream_license"),
    }


def test_a_cohort_without_a_policy_admits_every_published_task():
    rows = [{TASK_SPEC_COLUMN: _task("octo__gamma-3.tar.gz", "agpl-3.0").model_dump_json()}]

    result = convert_prebuilt_cohort_rows(source=_source(None), rows=rows, intended_use="train")

    assert [task.task_id for task in result.tasks] == ["octo__gamma-3.tar.gz"]
    assert "upstream_license" not in result.tasks[0].metadata
    assert not result.rejections
