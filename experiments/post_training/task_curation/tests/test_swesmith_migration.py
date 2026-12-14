# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from shellbox.machine import Backend
from taskcompendium.grading_result import GradeResult, Outcome

from experiments.post_training.task_curation.swesmith_compatibility import compatibility_report, compatibility_signals
from experiments.post_training.task_curation.swesmith_migration import Replay, Verdict, record_compatibility, verdict
from experiments.post_training.task_curation.swesmith_shellsim import Control


def test_controls_reject_shared_false_positives_and_incomplete_runs() -> None:
    results = [
        Replay(
            backend=backend,
            control=control,
            status=Outcome.GRADED,
            reward=reward,
            elapsed=1,
            error=None,
            edit_sha256="a" * 64,
        )
        for backend in (Backend.DOCKER, Backend.SHELLSIM)
        for control, reward in ((Control.EMPTY, 0), (Control.ORACLE, 1), (Control.INCORRECT, 0))
    ]
    assert verdict(results) == Verdict.MATCH
    assert verdict(results[:-1]) == Verdict.INFRA

    wrongly_accepted = results[-1].model_copy(update={"reward": 1})
    assert verdict([*results[:-1], wrongly_accepted]) == Verdict.DISAGREE
    both_wrong = [r.model_copy(update={"reward": 1}) if r.control == Control.INCORRECT else r for r in results]
    assert verdict(both_wrong) == Verdict.BAD_REFERENCE

    failed = results[-1].model_copy(update={"status": Outcome.INFRA_ERROR})
    assert verdict([*results[:-1], failed]) == Verdict.INFRA


def test_mixed_runtime_diagnostics_identify_guest_failures() -> None:
    grade = GradeResult(
        Outcome.INFRA_ERROR,
        None,
        diagnostics={
            "stderr": (
                "unknown import: `wasi_snapshot_preview1::path_symlink` has not been defined\n"
                "rg: command not found\nmount: not implemented in shellsim\n"
            ),
            "stdout": (
                "E   \x1b[31mAttributeError\x1b[0m: module 'os' has no attribute 'getuid'\n"
                "E   ImportError: cannot import name 'fork' from 'os' (unknown location)\n"
                "E   ModuleNotFoundError: No module named 'fcntl'\n"
                "E   NotImplementedError: os.link\n"
                "E   OSError: [Errno 52] Function not implemented\n"
                "E   AssertionError: incorrect answer\n"
            ),
        },
    )
    assert set(compatibility_signals(grade)) == {
        "wasi_snapshot_preview1::path_symlink",
        "command:rg",
        "command:mount",
        "python:os.getuid",
        "python:os.fork",
        "python:fcntl",
        "python:NotImplementedError:os.link",
        "errno:ENOSYS",
    }


def test_report_counts_distinct_tasks_and_suppresses_shared_failures() -> None:
    shared = {"python:calc.answer": "AttributeError: module 'calc' has no attribute 'answer'"}
    missing = {"python:os.getuid": "AttributeError: module 'os' has no attribute 'getuid'"}
    results = [
        Replay(
            backend=backend,
            control=control,
            status=Outcome.GRADED,
            reward=1 if control == Control.ORACLE and backend == Backend.DOCKER else 0,
            elapsed=1,
            error=None,
            edit_sha256="a" * 64,
            signals=shared if backend == Backend.DOCKER else shared | missing,
        )
        for backend in (Backend.DOCKER, Backend.SHELLSIM)
        for control in (Control.EMPTY, Control.ORACLE)
    ]
    impacts = {}
    record_compatibility(impacts, "one", "repo/a", results)
    record_compatibility(impacts, "two", "repo/a", results)
    record_compatibility(impacts, "three", "repo/b", results)
    record_compatibility(impacts, "no-reference", "repo/c", results[2:])
    report = compatibility_report(impacts)
    assert [(row["signature"], row["tasks"], row["repositories"]) for row in report] == [("python:os.getuid", 3, 2)]
    assert report[0]["example"]["task_id"] == "one"
    assert report[0]["example"]["control"] == "oracle"
