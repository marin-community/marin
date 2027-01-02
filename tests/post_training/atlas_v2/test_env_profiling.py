# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Focused tests for the environment-profiling substage of TaskSpec conversion."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    GraderMachine,
    NoGrader,
    PlainText,
    ScriptGrader,
    Source,
    TextMessage,
)
from taskcompendium.models import TaskSpec as TaskCompendiumSpec

from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import (
    TASKCOMPENDIUM_SPEC_KEY,
    GraderType,
    RLSource,
    StageName,
    TaskSpec,
)
from experiments.post_training.atlas_v2.runner import run_batch_pipeline
from experiments.post_training.atlas_v2.stages.convert import ConversionResult
from experiments.post_training.atlas_v2.stages.env_profiling import (
    RESOURCE_GRID,
    STARTUP_TIMEOUT_GRID,
    TURN_TIMEOUT_GRID,
    EnvironmentProfileFailedError,
    ProbeOutcome,
    ProbeRequest,
    ResourcePoint,
    SandboxRole,
    SandboxSizing,
    SizingBasis,
    UnsizedSandboxError,
    _probe_sizings,
    embedded_taskcompendium_spec,
    profile_source_environments,
    require_sized_sandboxes,
    sandbox_snapshot_names,
    sizing_gaps,
    stamp_sandbox_sizing,
)
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from tests.post_training.atlas_v2.support import make_per_source_deps, make_source, write_jsonl_fixture

IMAGE = "example.invalid/tool@sha256:" + "a" * 64
GRADER_IMAGE = "example.invalid/grader@sha256:" + "b" * 64


def _machine_environment(image: str = IMAGE, **overrides: object) -> EnvironmentRequirements:
    return EnvironmentRequirements(
        docker_image=image,
        command_semantics=CommandSemantics.LINUX_PROCESS,
        **overrides,
    )


GRADER_ONLY = EnvironmentRequirements(docker_image=GRADER_IMAGE, command_semantics=CommandSemantics.LINUX_PROCESS)


def _spec(
    task_id: str,
    *,
    agent_environment: EnvironmentRequirements,
    grader_environment_: EnvironmentRequirements | None = None,
) -> TaskCompendiumSpec:
    """A machine task whose grader runs in the agent machine, or on its own machine when given one."""
    grader = ScriptGrader(
        argv=("true",),
        placement=(AgentMachine() if grader_environment_ is None else GraderMachine(environment=grader_environment_)),
        answer_path=None,
    )
    return TaskCompendiumSpec(
        id=task_id,
        source=Source(dataset="fixture", revision="r1", row=task_id, importer_revision="v1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Do the thing."),)),
        environment_requirements=agent_environment,
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=grader,
    )


def _task(spec: TaskCompendiumSpec, **overrides: object) -> TaskSpec:
    task = TaskSpec(
        task_id=spec.id,
        prompt="Do the thing.",
        grader_type=GraderType.UNIT_TEST,
        grader_config={TASKCOMPENDIUM_SPEC_KEY: spec.model_dump(mode="json")},
    )
    return replace(task, **overrides) if overrides else task


def _agent_task(task_id: str = "agent-1") -> TaskSpec:
    return _task(_spec(task_id, agent_environment=_machine_environment()))


def _grader_task(task_id: str = "grader-1") -> TaskSpec:
    return _task(
        _spec(task_id, agent_environment=_machine_environment(), grader_environment_=_machine_environment(GRADER_IMAGE))
    )


def _in_process_task(task_id: str = "answer-only") -> TaskSpec:
    """An actorless task: one prompt, no agent machine, and no grading machine."""
    return _task(
        TaskCompendiumSpec(
            id=task_id,
            source=Source(dataset="fixture", revision="r1", row=task_id, importer_revision="v1"),
            context=ConversationInput(events=(TextMessage(role="user", content="What is 2 + 2?"),)),
            environment_requirements=EnvironmentRequirements(),
            answer_type=AnswerType.TEXT,
            answer_format=PlainText(),
            grader=NoGrader(reason="answer checked in process"),
        )
    )


@dataclass
class PredicateProbe:
    """A probe that answers from a predicate and records every request it was asked."""

    passes: Callable[[ProbeRequest], bool]
    trial_seconds_per_task: float = 0.0
    requests: list[ProbeRequest] = field(default_factory=list)

    def probe(self, request: ProbeRequest) -> ProbeOutcome:
        ok = self.passes(request)
        self.requests.append(request)
        return ProbeOutcome(
            golden_passed=len(request.tasks) if ok else 0,
            golden_tested=len(request.tasks),
            negative_failed=len(request.tasks) if ok else 0,
            negative_tested=len(request.tasks),
            trial_seconds_per_task=self.trial_seconds_per_task,
            detail="fake probe",
        )


def test_unsized_machine_environment_fails_conversion() -> None:
    task = _agent_task()

    with pytest.raises(UnsizedSandboxError) as error:
        require_sized_sandboxes([task], source_id="demo/unsized")

    message = str(error.value)
    assert "demo/unsized" in message
    assert "agent" in message
    for missing in ("cpus", "memory_mb", "storage_mb", "network"):
        assert missing in message
    assert {gap.role for gap in error.value.gaps if gap.role is not None} == {SandboxRole.AGENT}


def test_unsized_grader_environment_fails_conversion() -> None:
    task = _task(_spec("grader-unsized", agent_environment=_machine_environment(), grader_environment_=GRADER_ONLY))
    sized_agent = stamp_sandbox_sizing(
        task,
        {
            SandboxRole.AGENT: SandboxSizing(
                resources=RESOURCE_GRID[0],
                network=NetworkPolicy.DENY,
                offline_after_setup=False,
                startup_timeout=60.0,
                turn_timeout=60.0,
            )
        },
    )
    gaps = [gap for gap in sizing_gaps(sized_agent) if gap.role is SandboxRole.GRADER]
    assert gaps and gaps[0].role is SandboxRole.GRADER
    assert gaps[0].missing == ("cpus", "memory_mb", "storage_mb", "network")


def test_host_environment_needs_no_disk_quota() -> None:
    """The local backend that runs a package lock allocates no disk, so disk is never its gap."""
    host = _task(
        _spec(
            "host-graded",
            agent_environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="s3://bucket/lock"
            ),
            grader_environment_=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="s3://bucket/grader.lock"
            ),
        )
    )
    sized = stamp_sandbox_sizing(
        host,
        {
            SandboxRole.AGENT: SandboxSizing(
                resources=ResourcePoint(cpus=1, memory_mb=2048),
                network=NetworkPolicy.DENY,
                offline_after_setup=False,
                startup_timeout=60.0,
                turn_timeout=60.0,
            ),
            SandboxRole.GRADER: SandboxSizing(
                resources=ResourcePoint(cpus=1, memory_mb=2048),
                network=NetworkPolicy.DENY,
                offline_after_setup=False,
                startup_timeout=60.0,
                turn_timeout=60.0,
            ),
        },
    )

    require_sized_sandboxes([sized], source_id="demo/host")
    spec = embedded_taskcompendium_spec(sized)
    assert spec is not None
    assert spec.environment_requirements.storage_mb is None
    assert spec.environment_requirements.memory_mb == 2048


def test_nonagentic_task_is_exempt_from_resource_specs() -> None:
    task = _in_process_task()

    require_sized_sandboxes([task], source_id="demo/answers")

    selection = profile_source_environments(source_id="demo/answers", tasks=[task], probe=None)
    assert selection.profile is None
    assert selection.tasks == [task]


def test_grid_search_selects_smallest_passing_point_for_both_environments() -> None:
    tasks = [_agent_task("a1"), _grader_task("g1")]

    def passes(request: ProbeRequest) -> bool:
        if request.role is SandboxRole.AGENT:
            return request.sizing.resources.memory_mb >= 4096
        return True

    probe = PredicateProbe(passes)
    selection = profile_source_environments(source_id="demo/grid", tasks=tasks, probe=probe)

    assert selection.profile is not None
    agent = selection.profile.selected(SandboxRole.AGENT)
    grader = selection.profile.selected(SandboxRole.GRADER)
    assert agent is not None and grader is not None
    assert (agent.resources.cpus, agent.resources.memory_mb, agent.resources.storage_mb) == (2, 4096, 4096)
    assert (grader.resources.cpus, grader.resources.memory_mb, grader.resources.storage_mb) == (1, 2048, 2048)
    assert agent.startup_timeout == STARTUP_TIMEOUT_GRID[0]
    assert agent.turn_timeout == TURN_TIMEOUT_GRID[0]

    stamped_agent = embedded_taskcompendium_spec(selection.tasks[0])
    assert stamped_agent is not None
    assert stamped_agent.environment_requirements.cpus == 2
    assert stamped_agent.environment_requirements.memory_mb == 4096
    assert stamped_agent.environment_requirements.storage_mb == 4096
    assert stamped_agent.environment_requirements.network is NetworkPolicy.DENY
    assert selection.tasks[0].declared_startup_timeout == STARTUP_TIMEOUT_GRID[0]
    assert selection.tasks[0].declared_turn_timeout == TURN_TIMEOUT_GRID[0]

    stamped_grader = embedded_taskcompendium_spec(selection.tasks[1])
    assert stamped_grader is not None
    placement = stamped_grader.grader.placement
    assert isinstance(placement, GraderMachine)
    assert placement.environment.cpus == 1
    assert placement.environment.memory_mb == 2048
    assert placement.environment.storage_mb == 2048


def test_a_source_without_a_golden_control_is_sized_negative_only_with_one_step_of_headroom() -> None:
    """No positive control: the negatives decide, one grid step of headroom is added, and the basis is recorded."""
    task = _agent_task()

    def probe(request: ProbeRequest) -> ProbeOutcome:
        _ = request
        return ProbeOutcome(golden_tested=0, negative_failed=1, negative_tested=1)

    selection = profile_source_environments(
        source_id="demo/no-oracle", tasks=[task], probe=_CallableProbe(probe), positive_controls=False
    )

    role_profile = selection.profile.roles[0]
    selected = selection.profile.selected(SandboxRole.AGENT)
    assert selected is not None
    assert role_profile.basis is SizingBasis.NEGATIVE_ONLY
    assert role_profile.headroom_steps == 1
    assert role_profile.controls_missing is True
    assert role_profile.to_dict()["sizing_basis"] == "negative_only"
    # The smallest clean point is (1, 2048, 2048); one step up is (1, 2048, 4096).
    assert selected.resources.storage_mb == 4096
    assert role_profile.attempts[0].outcome.to_dict()["passed"] is False


def test_a_declared_positive_control_that_yields_no_oracle_falls_back_to_negative_only() -> None:
    """A golden callable that returns nothing for these tasks is a harness fact, not a source defect."""
    task = _agent_task()

    def probe(request: ProbeRequest) -> ProbeOutcome:
        _ = request
        return ProbeOutcome(golden_tested=0, negative_failed=1, negative_tested=1)

    selection = profile_source_environments(source_id="demo/no-oracle", tasks=[task], probe=_CallableProbe(probe))

    role_profile = selection.profile.roles[0]
    assert role_profile.basis is SizingBasis.NEGATIVE_ONLY
    assert role_profile.headroom_steps == 1
    assert role_profile.controls_missing is True
    assert selection.profile.selected(SandboxRole.AGENT) is not None


def test_a_point_passes_only_with_golden_pass_and_negative_fail() -> None:
    task = _agent_task()

    def probe(request: ProbeRequest) -> ProbeOutcome:
        if request.sizing.resources.memory_mb < 4096:
            return ProbeOutcome(golden_passed=0, golden_tested=1, negative_failed=1, negative_tested=1)
        if request.sizing.resources.cpus == 2:
            return ProbeOutcome(golden_passed=1, golden_tested=1, negative_failed=1, negative_tested=1)
        return ProbeOutcome(golden_passed=1, golden_tested=1, negative_failed=0, negative_tested=1)

    selection = profile_source_environments(source_id="demo/controls", tasks=[task], probe=_CallableProbe(probe))

    selected = selection.profile.selected(SandboxRole.AGENT)
    assert selected is not None
    assert (selected.resources.cpus, selected.resources.memory_mb) == (2, 4096)
    profile = selection.profile.roles[0]
    assert profile.attempts[0].outcome.golden_passed == 0
    assert profile.attempts[-1].outcome.passed


@dataclass
class _CallableProbe:
    """A probe backed by a plain function, for tests that assert on outcome shape."""

    function: Callable[[ProbeRequest], ProbeOutcome]

    def probe(self, request: ProbeRequest) -> ProbeOutcome:
        return self.function(request)


def test_network_is_denied_unless_the_task_breaks_without_it() -> None:
    task = _agent_task()

    probe = PredicateProbe(lambda request: request.sizing.network is NetworkPolicy.ALLOW)
    selection = profile_source_environments(source_id="demo/network", tasks=[task], probe=probe)

    attempts = selection.profile.roles[0].attempts
    denied = [attempt for attempt in attempts if attempt.sizing.network is NetworkPolicy.DENY]
    assert denied, "the network-denied points must be probed first"
    assert all(not attempt.outcome.passed for attempt in denied)
    assert attempts[len(denied)].sizing.network is NetworkPolicy.ALLOW

    selected = selection.profile.selected(SandboxRole.AGENT)
    assert selected is not None
    assert selected.network is NetworkPolicy.ALLOW
    assert selected.offline_after_setup is True
    stamped = embedded_taskcompendium_spec(selection.tasks[0])
    assert stamped is not None
    assert stamped.environment_requirements.network is NetworkPolicy.ALLOW
    assert stamped.environment_requirements.offline_after_setup is True


def test_network_stays_denied_when_the_task_runs_offline() -> None:
    selection = profile_source_environments(
        source_id="demo/offline", tasks=[_agent_task()], probe=PredicateProbe(lambda request: True)
    )

    selected = selection.profile.selected(SandboxRole.AGENT)
    assert selected is not None
    assert selected.network is NetworkPolicy.DENY
    assert selected.offline_after_setup is False
    # One resource probe at the largest timeout, then one verification at the derived timeout.
    assert len(selection.profile.roles[0].attempts) == 2
    assert all(attempt.sizing.network is NetworkPolicy.DENY for attempt in selection.profile.roles[0].attempts)


def test_timeouts_come_from_the_measured_trial() -> None:
    task = _agent_task()
    # 200 s of per-task trial time needs a 600 s start (3x) and a 600 s turn (1.5x).
    probe = PredicateProbe(lambda request: True, trial_seconds_per_task=200.0)

    selection = profile_source_environments(source_id="demo/timeouts", tasks=[task], probe=probe)

    selected = selection.profile.selected(SandboxRole.AGENT)
    assert selected is not None
    assert (selected.startup_timeout, selected.turn_timeout) == (600.0, 600.0)
    assert selection.tasks[0].declared_startup_timeout == 600.0
    assert selection.tasks[0].declared_turn_timeout == 600.0
    # The resource search runs at the largest timeouts, then the derived size is verified once.
    assert [attempt.sizing.startup_timeout for attempt in selection.profile.roles[0].attempts] == [
        STARTUP_TIMEOUT_GRID[-1],
        600.0,
    ]
    assert selection.profile.roles[0].attempts[-1].outcome.trial_seconds_per_task == 200.0


def test_no_passing_grid_point_fails_the_stage() -> None:
    with pytest.raises(EnvironmentProfileFailedError) as error:
        profile_source_environments(
            source_id="demo/broken", tasks=[_agent_task()], probe=PredicateProbe(lambda request: False)
        )

    assert error.value.role is SandboxRole.AGENT
    assert error.value.attempts


def test_absent_probe_cannot_silently_size_an_unsized_sandbox() -> None:
    with pytest.raises(UnsizedSandboxError):
        profile_source_environments(source_id="demo/no-probe", tasks=[_agent_task()], probe=None)


def test_already_sized_source_is_not_reprofiled() -> None:
    sizing = SandboxSizing(
        resources=RESOURCE_GRID[2],
        network=NetworkPolicy.DENY,
        offline_after_setup=False,
        startup_timeout=600.0,
        turn_timeout=600.0,
    )
    sized = stamp_sandbox_sizing(_agent_task(), {SandboxRole.AGENT: sizing})
    probe = PredicateProbe(lambda request: False)

    selection = profile_source_environments(source_id="demo/sized", tasks=[sized], probe=probe)

    assert probe.requests == []
    assert selection.profile is None
    assert selection.tasks == [sized]
    assert selection.tasks[0].declared_startup_timeout == 600.0


class _SpecConverter:
    """A stage-3 row converter that emits already-converted taskcompendium tasks."""

    def convert_rows(
        self,
        *,
        source: RLSource,
        raw_rows: Sequence[dict[str, object]],
        revision: str,
        stage_commit_sha: str,
    ) -> ConversionResult | None:
        _ = (revision, stage_commit_sha)
        tasks = [
            _task(
                _spec(
                    f"{source.source_id}-{index}",
                    agent_environment=_machine_environment(),
                    grader_environment_=_machine_environment(GRADER_IMAGE),
                )
            )
            for index in range(len(raw_rows))
        ]
        return ConversionResult(tasks=tasks, raw_rows=len(raw_rows), rejection_reasons={})


def test_convert_records_profile_evidence_and_writes_sized_tasks(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    fixture_dir = write_jsonl_fixture(
        tmp_path / "upstream_machine",
        [{"task_id": f"t{index}", "prompt": f"Task {index}", "answer": "42"} for index in range(3)],
    )
    source = make_source(source_id="demo/machine-tasks", repo="demo/machine-tasks")
    probe = PredicateProbe(lambda request: request.sizing.resources.memory_mb >= 4096)
    deps = replace(
        make_per_source_deps(
            store=object_store,
            fixtures_by_repo={"demo/machine-tasks": fixture_dir},
            licenses_by_repo={"demo/machine-tasks": ("Apache-2.0",)},
        ),
        row_converter=_SpecConverter(),
        sandbox_probe=probe,
    )

    batch = run_batch_pipeline(
        db=atlas_db,
        deps=deps,
        specs=[source],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
        stop_after=StageName.CONVERT,
    )
    convert = batch.outcomes[0].receipts[StageName.CONVERT]
    evidence = convert.output_ref["environment_profile"]

    assert evidence["sample_size"] == 3
    assert evidence["resource_grid"][0] == {"cpus": 1, "memory_mb": 2048, "storage_mb": 2048}
    # One agent environment and one grader environment; the only machine is the agent's here.
    assert [role["role"] for role in evidence["roles"]] == ["agent", "grader"]
    agent_evidence = evidence["roles"][0]
    assert agent_evidence["selected"]["memory_mb"] == 4096
    assert agent_evidence["selected"]["cpus"] == 2
    assert agent_evidence["attempts"][0]["outcome"]["passed"] is False
    assert agent_evidence["attempts"][-1]["outcome"]["passed"] is True
    assert agent_evidence["sample_task_ids"] == [task.task_id for task in probe.requests[0].tasks]

    rows = object_store.read_parquet_verified(
        convert.output_ref["converted_uri"], expected_sha256=convert.output_ref["converted_sha256"]
    )
    assert len(rows) == 3
    for row in rows:
        spec = TaskCompendiumSpec.model_validate_json(row["task_json"])
        assert spec.environment_requirements.cpus == 2
        assert spec.environment_requirements.memory_mb == 4096
        placement = spec.grader.placement
        assert isinstance(placement, GraderMachine)
        assert placement.environment.cpus == 2
        assert row["declared_startup_timeout"] == STARTUP_TIMEOUT_GRID[0]
        assert row["declared_turn_timeout"] == TURN_TIMEOUT_GRID[0]


def test_convert_fails_when_no_probe_is_available_for_machine_tasks(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    fixture_dir = write_jsonl_fixture(
        tmp_path / "upstream_machine_2",
        [{"task_id": "t0", "prompt": "Task 0", "answer": "42"}],
    )
    source = make_source(source_id="demo/unsized-tasks", repo="demo/unsized-tasks")
    deps = replace(
        make_per_source_deps(
            store=object_store,
            fixtures_by_repo={"demo/unsized-tasks": fixture_dir},
            licenses_by_repo={"demo/unsized-tasks": ("Apache-2.0",)},
        ),
        row_converter=_SpecConverter(),
    )

    with pytest.raises(UnsizedSandboxError):
        run_batch_pipeline(
            db=atlas_db,
            deps=deps,
            specs=[source],
            stage_commit_sha="1" * 40,
            main_commit_sha="1" * 40,
            stop_after=StageName.CONVERT,
        )


def test_a_probe_names_only_the_image_snapshots_it_boots() -> None:
    """Daytona builds one snapshot per (image, size); a host environment boots none."""
    pytest.importorskip("daytona")
    image_task = _grader_task("image-1")
    host_task = _task(
        _spec(
            "host-1",
            agent_environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="s3://bucket/lock"
            ),
            grader_environment_=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="s3://bucket/grader.lock"
            ),
        )
    )
    sizing = SandboxSizing(
        resources=ResourcePoint(cpus=1, memory_mb=2048, storage_mb=2048),
        network=NetworkPolicy.DENY,
        offline_after_setup=False,
        startup_timeout=60.0,
        turn_timeout=60.0,
    )
    stamped = stamp_sandbox_sizing(image_task, _probe_sizings(SandboxRole.GRADER, sizing, None))
    names = sandbox_snapshot_names(ProbeRequest(role=SandboxRole.GRADER, tasks=(stamped,), sizing=sizing))

    assert names, "an image-backed grader boots a named snapshot"
    assert all(name.startswith("shellbox-") for name in names)

    host_stamped = stamp_sandbox_sizing(host_task, _probe_sizings(SandboxRole.GRADER, sizing, None))
    assert sandbox_snapshot_names(ProbeRequest(role=SandboxRole.GRADER, tasks=(host_stamped,), sizing=sizing)) == ()
