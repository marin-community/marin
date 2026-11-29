# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Local, SHA-sealed paired outcomes for qualification behavior tests."""


from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import read_ref
from experiments.post_training.task_curation.release_stages.reverification import (
    DefinitionProbe,
    FrozenDefinition,
    SampleCandidate,
    TaskProbe,
    compare_definitions,
    qualify_current_definition,
    stratified_sample,
)
from experiments.post_training.task_curation.release_stages.reverification_plan import (
    ReverificationPlan,
    SourceReverification,
)


def pass_evidence(tmp_path, state, *, unreplayable=False, source_id="Fixture:source", deferred=None):
    code = seal(str(tmp_path / "code.json"), {})
    definition = FrozenDefinition(revision="a" * 40, tree_sha="b" * 40, definition_sha256="c" * 64, code=code)
    sample = stratified_sample(
        source_id,
        [
            SampleCandidate(
                task_id="task",
                task_sha256="d" * 64,
                shard_uri="s3://fixture/tasks",
                row_index=0,
                grader="script",
                backend="daytona",
                blocker_contract="separate",
            )
        ],
    )
    sample_ref = seal(str(tmp_path / "sample.json"), sample.model_dump(mode="json"))
    source = SourceReverification(
        source_id=source_id,
        mode="controls",
        declaration={},
        population={},
        current_input={
            "dataset_id": "fixture/data",
            "dataset_revision": "pin",
            "converter_version": "1",
            "converter_revision": "a" * 40,
            "measured_tasks": 1,
            "task_specs_sha256": "d" * 64,
            "evidence_url": "s3://fixture/census.json",
        },
        recipe={},
        old_definition=definition,
        current_definition=definition,
    )
    plan = ReverificationPlan(
        triggers=code,
        bindings=code,
        current_revision=definition.revision,
        current_tree_sha=definition.tree_sha,
        artifact_root=str(tmp_path),
        cluster="cw-us-east-02a",
        prepare_job="prepare",
        controls_job="controls",
        controls_concurrency=1,
        sources=(source,),
        unavailable={},
        pending=(),
        out_of_scope=(),
        deferred=deferred or {},
    )
    plan_ref = seal(str(tmp_path / "plan.json"), plan.model_dump(mode="json"))
    old = DefinitionProbe(
        source_id=source.source_id,
        definition=definition,
        sample=sample_ref,
        tasks=(TaskProbe(task_id="task", state="passed", outcome={"oracle": {"reward": 1}, "noop": {"reward": 0}}),),
        elapsed_seconds=1,
    )
    current = old.model_copy(
        update={
            "tasks": (
                TaskProbe(
                    task_id="task",
                    state=state,
                    outcome=(
                        None
                        if state == "unavailable"
                        else {"oracle": {"reward": 1 if state == "passed" else 0}, "noop": {"reward": 0}}
                    ),
                ),
            )
        }
    )
    if unreplayable:
        old = old.model_copy(
            update={
                "tasks": (
                    TaskProbe(
                        task_id="task",
                        state="unavailable",
                        outcome=None,
                        detail="Old runtime cannot execute the qualification protocol",
                    ),
                )
            }
        )
    old_ref = seal(str(tmp_path / "old.json"), old.model_dump(mode="json"))
    current_ref = seal(str(tmp_path / "current.json"), current.model_dump(mode="json"))
    comparison = (
        qualify_current_definition(sample, sample_ref, old, old_ref, current)
        if unreplayable
        else compare_definitions(sample, sample_ref, old, current)
    )
    comparison_ref = seal(
        str(tmp_path / "comparison.json"),
        {
            "comparison": comparison.model_dump(mode="json"),
            "current_input": source.current_input,
            "old": old_ref.model_dump(mode="json"),
            "current": current_ref.model_dump(mode="json"),
        },
    )
    preparation = seal(
        str(tmp_path / "preparation.json"),
        {
            "plan": plan_ref.model_dump(mode="json"),
            "revision": plan.current_revision,
            "tree_sha": plan.current_tree_sha,
            "results": [{"source_id": source.source_id, "state": "CONTROLS_READY"}],
        },
    )
    controls = seal(
        str(tmp_path / "controls.json"),
        {
            "preparation": preparation.model_dump(mode="json"),
            "revision": plan.current_revision,
            "tree_sha": plan.current_tree_sha,
            "driver": {"scope_exclusions": {}},
            "out_of_scope": {},
            "admission_blocked": None,
            "results": [
                {
                    "source_id": source.source_id,
                    "state": comparison.state.value,
                    "comparison": comparison_ref.model_dump(mode="json"),
                }
            ],
        },
    )
    return plan_ref, preparation, controls


def combined_pass_evidence(tmp_path, states):
    """Combine independently measured source panels under one frozen pass."""
    panels = [pass_evidence(tmp_path / source, state, source_id=source) for source, state in states.items()]
    plan = read_ref(panels[0][0])
    plan["sources"] = [source for panel in panels for source in read_ref(panel[0])["sources"]]
    plan_ref = seal(str(tmp_path / "combined-plan.json"), plan)
    preparation = read_ref(panels[0][1])
    preparation["plan"] = plan_ref.model_dump(mode="json")
    preparation["results"] = [row for panel in panels for row in read_ref(panel[1])["results"]]
    preparation_ref = seal(str(tmp_path / "combined-preparation.json"), preparation)
    controls = read_ref(panels[0][2])
    controls["preparation"] = preparation_ref.model_dump(mode="json")
    controls["results"] = [row for panel in panels for row in read_ref(panel[2])["results"]]
    controls_ref = seal(str(tmp_path / "combined-controls.json"), controls)
    return plan_ref, preparation_ref, controls_ref
