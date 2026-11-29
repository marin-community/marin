# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Qualification seals require recomputed complete, conclusive paired outcomes."""

import pytest

from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification import (
    DefinitionProbe,
    FrozenDefinition,
    SampleCandidate,
    TaskProbe,
    compare_definitions,
    qualify_current_definition,
    stratified_sample,
)
from experiments.post_training.task_curation.release_stages.reverification_index import collect_index, publish_index
from experiments.post_training.task_curation.release_stages.reverification_plan import (
    ReverificationPlan,
    SourceReverification,
)


def pass_evidence(tmp_path, state, *, unreplayable=False):
    code = seal(str(tmp_path / "code.json"), {})
    definition = FrozenDefinition(revision="a" * 40, tree_sha="b" * 40, definition_sha256="c" * 64, code=code)
    sample = stratified_sample(
        "Fixture:source",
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
        source_id="Fixture:source",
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


@pytest.mark.parametrize("state", ["passed", "failed", "unavailable"])
def test_paired_outcomes_seal_matches_demote_failures_and_block_missing_grades(tmp_path, state):
    refs = pass_evidence(tmp_path, state)
    index = collect_index(*refs)
    source_id = "Fixture:source"
    if state == "unavailable":
        assert source_id in index.unavailable and not index.qualified
        with pytest.raises(ValueError, match="blocks qualification index publication"):
            publish_index(index, str(tmp_path / "published"))
        assert not (tmp_path / "published").exists()
    elif state == "failed":
        assert not index.blocked and not index.qualified
        claim = index.demotions[source_id][0]
        assert claim.reason.value == "recipe-drift"
        assert claim.evidence.uri == str(tmp_path / "comparison.json")
    else:
        assert not index.blocked and not index.demotions
        reference = publish_index(index, str(tmp_path / "published"))
        assert read_ref(reference)["qualified"][source_id]["comparison"]["uri"] == str(tmp_path / "comparison.json")


def test_a_matching_summary_cannot_hide_a_changed_actual_probe(tmp_path):
    refs = pass_evidence(tmp_path, "passed")
    controls = read_ref(refs[2])
    comparison = read_ref(ArtifactRef.model_validate(controls["results"][0]["comparison"]))
    probe = read_ref(ArtifactRef.model_validate(comparison["current"]))
    probe["tasks"][0]["outcome"]["oracle"] = 0
    changed = seal(str(tmp_path / "changed-probe.json"), probe)
    comparison["current"] = changed.model_dump(mode="json")
    tampered = seal(str(tmp_path / "tampered-comparison.json"), comparison)
    controls["results"][0]["comparison"] = tampered.model_dump(mode="json")
    tampered_controls = seal(str(tmp_path / "tampered-controls.json"), controls)
    with pytest.raises(ValueError, match="differs from its actual task probes"):
        collect_index(refs[0], refs[1], tampered_controls)


def test_removing_unavailable_from_an_index_does_not_permit_publication(tmp_path):
    refs = pass_evidence(tmp_path, "unavailable")
    index = collect_index(*refs)
    forged = index.model_copy(update={"unavailable": {}})
    with pytest.raises(ValueError, match="differs from its paired receipt evidence"):
        publish_index(forged, str(tmp_path / "published"))
    assert not (tmp_path / "published").exists()


@pytest.mark.parametrize("state", ["passed", "failed", "unavailable"])
def test_fresh_current_seals_preserve_the_unreplayable_baseline_provenance(tmp_path, state):
    refs = pass_evidence(tmp_path, state, unreplayable=True)
    index = collect_index(*refs)
    if state == "passed":
        qualified = index.qualified["Fixture:source"]
        assert qualified.state.value == "CURRENT_QUALIFIED"
        assert qualified.baseline_unreplayable.kind == "old-baseline-unreplayable"
        assert qualified.baseline_unreplayable.old_probe.uri == str(tmp_path / "old.json")
        assert not index.blocked
    elif state == "failed":
        assert index.demotions["Fixture:source"][0].reason.value == "recipe-drift"
        assert not index.qualified
    else:
        assert index.blocked and not index.qualified
