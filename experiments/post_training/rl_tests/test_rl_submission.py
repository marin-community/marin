# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse, urlsplit

import click
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner
from finestore.rl.run_records import (
    AttemptRecord,
    read_attempt,
    write_attempt,
)
from iris.client.client import IrisContext, iris_ctx_scope
from iris.cluster.client.job_info import JobInfo, set_job_info
from iris.cluster.types import JobName
from iris.resources.state import JobState
from iris.rpc import job_pb2
from marin.execution.lazy import ArtifactStep, run
from marin.rl import skyrl as skyrl_api
from rigging.provenance import Provenance
from skyrlrecipe.documents import set_path

from experiments.post_training import rl as snowball
from experiments.post_training import rl_compose as recipe
from experiments.post_training import rl_gate as gate
from experiments.post_training import snowball_rl as snowball_model
from experiments.post_training.rl_tests.fixtures import (
    RL_TEST_MARKS,
    SELECTION_IDENTITY,
    append_metrics,
    cohort_from_fixtures,
    controls,
    copy_evaluations,
    edit_receipt,
    fake_iris,
    fake_publication,
    fake_s3,
    printed_status,
    read_eval_rollouts,
    replace_evaluations,
    write_receipt,
    write_skyrl_run_record,
)
from experiments.post_training.skyrl_test_support import read_skyrl_metrics

pytestmark = RL_TEST_MARKS


@pytest.mark.parametrize(
    "case,expected",
    [
        ("fail", 1),
        ("missing", 3),
        ("native-failed", 2),
        ("child", 0),
        ("changed-source", 0),
        ("candidate-compose", 4),
        ("mixed-native-failed", 2),
        ("control-missing-receipt", 3),
        ("partial-retry", 0),
        ("data-short", 0),
        ("unexpected", 3),
    ],
)
def test_submission_exit_codes_and_publication_retries(
    recorded_runs, selection, tmp_path, monkeypatch, preset_table, cache_native_compositions, case, expected
):
    monkeypatch.setenv("WANDB_API_KEY", "test-only-mocked-submission")
    monkeypatch.delenv("IRIS_TASK_ID", raising=False)
    publication_case = case in {
        "changed-source",
        "child",
        "mixed-native-failed",
        "control-missing-receipt",
        "partial-retry",
        "data-short",
    }
    # The data-short case rewrites its validation data before launch.
    preset_name = "data-short" if case == "data-short" else "learning-medium" if publication_case else "speed-medium"
    preset = snowball_model.SNOWBALL.by_name[preset_name]
    if case == "child":
        model = "s3://marin-test/models/child-model"
        preset = replace(
            preset,
            model=replace(
                preset.model,
                step=ArtifactStep.adopt(
                    preset.model.step.name, preset.model.step.version, str(model), kind=preset.model.step.artifact_type
                ),
            ),
        )
    preset_table(preset)
    if case == "child":
        fake_s3(monkeypatch, "marin-test/models/python-init", "marin-test/models/child-model")
    if preset.gated:
        controls(recorded_runs, preset.name)
    replicas = 2 if case in {"partial-retry", "mixed-native-failed", "control-missing-receipt"} else 1
    control = case == "control-missing-receipt"
    if control:
        clean_main = Provenance("tree-one", "commit-one", False, "main", "test")
        monkeypatch.setattr(Provenance, "capture", lambda *_: clean_main)
        monkeypatch.setattr(snowball, "_base_preset", lambda *_: ("commit-one", "current-version"))
    built = snowball.build_experiment(
        preset,
        table=snowball_model.SNOWBALL,
        control="test-batch" if control else None,
        replicates=replicas,
        tasks=selection if case == "data-short" else None,
    )
    sources = (
        []
        if case == "candidate-compose"
        else [
            recorded_runs(
                preset.name,
                training.name,
                speed=150 if case == "fail" else 101,
                score=0.5,
                fingerprint=training.fingerprint(),
                inputs=built.inputs,
                attempt_id=f"native-{index}",
            )
            for index, training in enumerate(built.runs)
        ]
    )
    source = sources[0] if sources else None
    if source is not None and preset.gated and not control:
        cohort = cohort_from_fixtures(source)
        monkeypatch.setattr(snowball, "_base_preset", lambda *_: ("commit-one", cohort.version))
        built = replace(
            built,
            gate=gate.gate_step(preset, built.runs, inputs=built.inputs, cohort=cohort, group_name=built.group_name),
        )
    if case != "child":
        for index, root in enumerate(sources):
            native = read_attempt(str(root / "exports"), f"native-{index}")
            write_attempt(
                str(root / "exports"), AttemptRecord(run_id=native.run_id, attempt_id=native.attempt_id, issue=73)
            )
    if case == "changed-source":
        step = built.runs[0]
        write_skyrl_run_record(source, step.name, step.version, fingerprint=step.fingerprint(), attempt_id="native-0")
    if case == "data-short":
        receipt = json.loads((source / "terminal.json").read_text())
        descriptor = receipt["config"]["inputs"]["validation_data"][0]
        data_path = Path(descriptor["uri"]) / descriptor["relative_path"]
        rows = pq.read_table(data_path).to_pylist()
        for row in rows:
            task = json.loads(row["task_spec"])
            task["id"] = "candidate-" + task["id"]
            row["task_spec"] = json.dumps(task)
        pq.write_table(pa.Table.from_pylist(rows), data_path)
        evaluations = read_eval_rollouts(str(source / "exports"), attempt_id="native-0", evaluation="eval/")
        replace_evaluations(
            source,
            [
                row.model_copy(update={"task_id": "candidate-" + row.task_id, "group_id": "candidate-" + row.group_id})
                for row in evaluations
            ],
        )
    mutation = {
        "native-failed": (source, "result.state", "failed"),
    }.get(case)
    if mutation is not None:
        root, field, value = mutation
        with edit_receipt(root) as receipt:
            set_path(receipt, field, value)
        if case == "native-failed":
            (source / "terminal.json").unlink()
    pending = {}
    if publication_case:
        for root in sources:
            for filename in ("terminal.json", "resolved-launch.yaml"):
                path = root / filename
                pending[path] = path.read_bytes()
                path.unlink()
    phase = {"retry": False, "canceled": False}
    original_provenance = Provenance.capture
    if case == "unexpected":
        path = Path(recipe.selection_artifact(preset.tasks).path()) / recipe.SUMMARY_FILENAME
        summary = json.loads(path.read_text())
        summary.pop("grader_kind_counts")
        path.write_text(json.dumps(summary))

    def assert_submission_link():
        output = click.get_binary_stream("stdout").getvalue().decode()
        urls = [
            line.split("run: ", 1)[1].strip() for line in output.splitlines() if "run: https://grafana.oa.dev/" in line
        ]
        query = next(parse_qs(urlparse(url).query) for url in urls if parse_qs(urlparse(url).query)["to"] == ["now"])
        assert re.fullmatch(f"snowball-{preset.name}-[^/]+-[0-9a-f]{{8}}", query["var-run"][0])
        assert query["var-cluster"] == [preset.recipe.layout.cluster]
        assert query["var-training_type"] == ["sync" if preset_name == "data-short" else "async"]
        assert int(query["from"][0]) > 0

    def finish(*args, **kwargs):
        if phase["canceled"]:
            return SimpleNamespace(state=JobState.KILLED)
        if case != "child":
            assert_submission_link()
        for path, data in pending.items():
            path.write_bytes(data)
        mixed_failure = case == "mixed-native-failed" and not phase["retry"]
        if mixed_failure:
            receipt = json.loads((source / "terminal.json").read_text())
            receipt["result"]["state"] = "failed"
            write_receipt(source, receipt)
            (source / "terminal.json").unlink()
        elif case == "mixed-native-failed":
            receipt = json.loads((source / "terminal.json").read_text())
            metrics = read_skyrl_metrics(str(source), attempt_id="native-0")
            receipt["config"]["run"]["attempt_id"] = "native-retry"
            write_receipt(source, receipt)
            copy_evaluations(source, "native-0", "native-retry")
            for row in metrics.values():
                row["attempt_id"] = "native-retry"
            append_metrics(source, metrics)
        if control and (not phase["retry"]):
            (source / "terminal.json").unlink()
            (source / "resolved-launch.yaml").unlink()
            return SimpleNamespace(state=JobState.FAILED)
        for path in sources:
            native = snowball.read_stored_skyrl_attempt(str(path))
            if native is not None and case != "changed-source":
                launch = native.native.config
                launch["run"]["coordinator_iris_job_id"] = str(job)
                write_attempt(
                    str(path / "exports"),
                    AttemptRecord(run_id=native.run_id, attempt_id=native.attempt_id, config=launch),
                )
        if not mixed_failure and case not in {"missing", "native-failed", "child"} and built.gate is not None:
            run(gate.completed_gate(built.gate))
        if case == "changed-source":
            other = json.loads((source / "terminal.json").read_text())
            other["config"]["run"].update(attempt_id="foreign-attempt", coordinator_iris_job_id="/test-user/other")
            write_receipt(source, other)
            append_metrics(source, {1: {"step": 1, "attempt_id": "foreign-attempt", "policy/entropy": 0.3}})
            assert snowball.read_stored_skyrl_attempt(str(source)).attempt_id == "foreign-attempt"
            monkeypatch.setattr(
                Provenance,
                "capture",
                lambda *args, **kwargs: Provenance(
                    "tree-edited-before-publication", "commit-one", True, "branch", "test"
                ),
            )
        return SimpleNamespace(state=JobState.FAILED if mixed_failure or case == "native-failed" else JobState.SUCCEEDED)

    client, job = fake_iris(monkeypatch, "dashboard-coordinator")
    client.job.return_value.state_only.side_effect = lambda: finish().state
    published = []
    unavailable = {"value": case in {"partial-retry"}}

    def capture_publication(record):
        if unavailable["value"] and record.attempt_id == "native-1":
            raise RuntimeError("Credential unavailable; run iris login")
        published.append(record.model_dump(mode="json"))

    fake_publication(monkeypatch, capture_publication, "https://progress.test")
    if case == "child":
        finish()
        monkeypatch.setattr(
            skyrl_api,
            "_run_launcher",
            lambda *args, **kwargs: pytest.fail("Cached coordinator run invoked native execution"),
        )
    arguments = ["--preset", preset.name, "--version", recipe.RUN_ARTIFACT_VERSION, "--run"]
    if case == "child":
        arguments.extend(["--tracking-gh-issue", "marin-community/marin#73"])
    elif case != "data-short":
        arguments.extend(["--issue", "73"])
    if case != "unexpected":
        arguments.append("--wait")
    if "candidate-compose" in case:
        arguments.extend(["--set", "trainer.algorithm.policy_loss_type=gspo"])
    if control:
        arguments.extend(("--control", "test-batch"))
    if case == "data-short":
        arguments.extend(["--tasks", SELECTION_IDENTITY])
    if replicas == 2:
        arguments.extend(["--replicates", "2"])
    selected = snowball.command(
        snowball_model.SNOWBALL, argv=tuple(arguments), entry_module="experiments.post_training.snowball_rl"
    )
    invoked = arguments
    if case == "child":

        def reenter(**kwargs):
            with monkeypatch.context() as child:
                for key, value in kwargs["environment"].env_vars.items():
                    child.setenv(key, value)
                child.setenv("IRIS_TASK_ID", f"{job}/0")
                child.setattr(client, "submit", lambda **kwargs: pytest.fail("Coordinator submitted another job"))
                child.setattr(
                    "experiments.post_training.rl_publication.publish_result",
                    lambda *args: pytest.fail("Coordinator contacted Marina"),
                )
                child.setattr(
                    "experiments.post_training.rl_index.list_attempts",
                    lambda *_args: pytest.fail("Coordinator selected a different cohort"),
                )
                info = JobInfo(task_id=JobName.from_wire(f"{job}/0"))
                with iris_ctx_scope(IrisContext.from_job_info(info)):
                    completed = CliRunner().invoke(selected, invoked)
                assert completed.exit_code == 0, (completed.output, completed.exception)
                address = gate.gate_address(built.gate, recipe.run_prefix(preset))
                saved = gate.read_gate_report(address.completed_path())
                assert saved is not None
                submitted = gate.ControlCohort.model_validate_json(
                    kwargs["environment"].env_vars[snowball.CONTROL_COHORT_ENV]
                )
                assert saved.control.attempts == submitted.attempts
            set_job_info(None)
            return SimpleNamespace(job_id=job)

        client.submit.side_effect = reenter
    set_job_info(None)
    result = CliRunner().invoke(selected, invoked)
    assert result.exit_code == expected, (result.output, result.exception)
    # "data-short" passes no --issue; its run is already stored under issue 73, like a retry.
    launch_tags = job_pb2.JobTags(category="rl", gh_issue="https://github.com/marin-community/marin/issues/73")
    assert [call.kwargs["tags"] for call in client.submit.call_args_list] == [launch_tags] * client.submit.call_count
    if "candidate-compose" in case:
        assert "Compose document 1/2" in result.output
    if case == "unexpected":
        assert "KeyError" in result.output and "grader_kind_counts" in result.output
    if case == "child":
        assert len(published) == 1 and published[0]["issue"] == 73
        assert snowball.rl_publication.lineage_issue(str(source / "exports")) == 73
        report = gate.completed_gate(built.gate)
        assert Path(report.path(), gate.GATE_REPORT_FILENAME).exists()
        assert gate.GateReport.raw_load(report.path()).verdict == "pass"
        return
    if not publication_case:
        return
    snapshot = printed_status(result.stdout)
    if case == "data-short":
        assert snapshot["publication"]["unserved_records"] == [], snapshot["publication"]
        assert len(published) == 1 and published[0]["status"] == "succeeded"
        assert published[0]["optimizer_steps"] == 0 and published[0]["data_identity"] is None
        assert published[0]["evaluation_data_identity"]
        return
    paths = [
        [f"{training.name}-{recipe.RUN_ARTIFACT_VERSION}", f"native-{index}"]
        for index, training in enumerate(built.runs)
    ]
    if unavailable["value"]:
        assert snapshot["publication"] == {
            "served_records": paths[:1],
            "unserved_records": paths[1:],
            "errors": ["Credential unavailable; run iris login"],
            "retry": "Repeat the original command with --wait.",
        }
    if case == "mixed-native-failed":
        assert [row["attempt_id"] for row in published] == ["native-0", "native-1"]
        assert snapshot["publication"]["unserved_records"] == []
        assert published[1]["failed_facts"] == ["required_gate_report"]
    if case == "mixed-native-failed":
        assert published[0]["status"] == "failed" and published[0]["gate_result"] is None
    if expected == 0 and (not unavailable["value"]):
        for row in snapshot["runs"]:
            assert parse_qs(urlsplit(row["rl_progress_url"]).fragment)["attempt"] == [row["attempt_id"]]
    if case == "changed-source":
        [record] = published
        assert record["attempt_id"] == "native-0" and record["gate_result"]["verdict"] == "pass"
        phase["canceled"] = True
        monkeypatch.setattr(Provenance, "capture", original_provenance)
        repeated = CliRunner().invoke(selected, invoked)
        assert repeated.exit_code == 3, (repeated.output, repeated.exception)
        assert "verdict" not in printed_status(repeated.stdout) and published == [record]
        return
    unavailable["value"] = False
    phase["retry"] = True
    issue_offset = arguments.index("--issue")
    if case == "partial-retry":
        arguments[issue_offset + 1] = "74"
        refused = CliRunner().invoke(snowball.command(snowball_model.SNOWBALL, argv=tuple(arguments)), arguments)
        assert refused.exit_code == 4 and "conflicting lineage issues" in refused.output
    del arguments[issue_offset : issue_offset + 2]
    previously_published = len(published)
    repeated = CliRunner().invoke(
        snowball.command(
            snowball_model.SNOWBALL, argv=tuple(arguments), entry_module="experiments.post_training.snowball_rl"
        ),
        arguments,
    )
    assert repeated.exit_code == (0 if case in {"mixed-native-failed", "control-missing-receipt"} else expected), (
        repeated.output,
        repeated.exception,
    )
    # The retry passed no --issue: its coordinator is still tagged with the run's stored issue.
    assert [call.kwargs["tags"] for call in client.submit.call_args_list] == [launch_tags] * client.submit.call_count
    recovered = printed_status(repeated.stdout)
    assert recovered["publication"]["unserved_records"] == [] and recovered["publication"]["errors"] == []
    assert {row["attempt_id"]: row["issue"] for row in recovered["runs"]} == (
        {"native-retry": 73, "native-1": 73} if case == "mixed-native-failed" else {attempt: 73 for _, attempt in paths}
    )
    if case == "mixed-native-failed":
        retry = next(row for row in published[previously_published:] if row["attempt_id"] == "native-retry")
        assert retry["status"] == "succeeded" and retry["gate_result"]["verdict"] == "pass" and retry["issue"] == 73
    else:
        cached = next(row for row in published[previously_published:] if row["attempt_id"] == "native-0")
        assert cached["issue"] == 73


@pytest.mark.parametrize(
    ("flag", "issue", "message"),
    [
        ("--tracking-gh-issue", "other-org/other-repo#73", "is not in marin-community/marin"),
        ("--issue", "https://github.com/marin-community/marin/pull/73", "is not an issue"),
    ],
)
def test_the_issue_flags_refuse_what_is_not_a_marin_issue(flag, issue, message):
    arguments = ["--preset", "speed-short", "--version", "dev", "--plan", flag, issue]

    refused = CliRunner().invoke(snowball.command(snowball_model.SNOWBALL, argv=tuple(arguments)), arguments)

    assert refused.exit_code == 4 and message in refused.output
