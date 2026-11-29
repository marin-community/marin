# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One ruled build failure may change only one deterministically selected panel row."""

import hashlib
import io
import json
import tarfile
from datetime import UTC, datetime, timedelta

import pytest
import zstandard
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification import (
    DefinitionProbe,
    DeterministicSample,
    SampleCandidate,
    TaskProbe,
    compare_definitions,
    sample_order,
    stratified_sample,
)
from experiments.post_training.task_curation.release_stages.reverification_controls import PhysicalPass
from experiments.post_training.task_curation.release_stages.reverification_index import (
    checked_comparison,
    collect_index,
    publish_index,
)
from experiments.post_training.task_curation.release_stages.reverification_ownership import (
    ControlCreationDiscovery,
    ControlOwnedAbsence,
    ReconciliationProducer,
    UnboundControlAttempt,
    archived_requests,
)
from experiments.post_training.task_curation.release_stages.reverification_plan import ReverificationPlan
from experiments.post_training.task_curation.release_stages.reverification_replacement import (
    SampleReplacement,
    TaskPanelReplacement,
    TaskReplacementRequest,
    replacement_sample,
    validate_panel_replacement,
)
from experiments.post_training.task_curation.tests.test_reverification_index import pass_evidence


def candidates(count=64):
    return tuple(
        SampleCandidate(
            task_id=f"task-{index}",
            task_sha256=f"{index:064x}",
            shard_uri="s3://fixture/tasks.parquet",
            row_index=index,
            grader="script",
            backend="daytona" if index % 2 else "local",
            blocker_contract="separate",
        )
        for index in range(count)
    )


def test_replacement_keeps_31_proofs_and_uses_next_seeded_same_stratum():
    rows = candidates()
    original = stratified_sample("Fixture:source", reversed(rows))
    excluded = original.selected[0]
    result = replacement_sample(SampleReplacement(original, excluded.task_id), rows)
    assert result.population == 64 and len(result.selected) == 32
    assert [row for row in original.selected if row != excluded] == [
        row for row in result.selected if row.task_id in {item.task_id for item in original.selected}
    ]
    expected = min(
        (row for row in rows if row.stratum == excluded.stratum and row not in original.selected),
        key=lambda row: sample_order(original.source_id, row.task_id),
    )
    assert result.selected[0] == expected
    assert replacement_sample(SampleReplacement(original, excluded.task_id), reversed(rows)).selected == result.selected
    with pytest.raises(ValueError, match="second failed build"):
        replacement_sample(SampleReplacement(result, expected.task_id), rows)


def test_replacement_cannot_borrow_a_different_family_or_a_changed_population():
    rows = tuple(
        row.model_copy(update={"backend": "unique" if index == 0 else "shared"})
        for index, row in enumerate(candidates(40))
    )
    original = stratified_sample("Fixture:source", rows)
    with pytest.raises(ValueError, match="same-stratum"):
        replacement_sample(SampleReplacement(original, rows[0].task_id), rows)
    with pytest.raises(ValueError, match="original full population"):
        replacement_sample(SampleReplacement(original, original.selected[1].task_id), rows[:-1])


def test_panel_record_rejects_a_handpicked_later_candidate(tmp_path):
    rows = candidates()
    original = stratified_sample("Fixture:source", rows)
    excluded = original.selected[0]
    updated = replacement_sample(SampleReplacement(original, excluded.task_id), rows)
    old_ref = seal(str(tmp_path / "old-sample.json"), original.model_dump(mode="json"))
    ref = seal(str(tmp_path / "evidence.json"), {})
    request = TaskReplacementRequest(
        source_id=original.source_id,
        job_name="registered-v8",
        prepared=ref,
        prior_controls=ref,
        owned_discovery=ref,
        owned_absence=ref,
        purge=ref,
        failed_archive=ref,
        exclusion={
            "task_id": excluded.task_id,
            "reason": "environment-build-failed",
            "ruling": "ruling",
            "evidence": [ref.model_dump(mode="json")],
        },
    )
    request_ref = seal(str(tmp_path / "request.json"), request.model_dump(mode="json"))
    new_ref = seal(str(tmp_path / "new-sample.json"), updated.model_dump(mode="json"))
    record = TaskPanelReplacement(
        request=request_ref,
        original_sample=old_ref,
        replacement_sample=new_ref,
        prepared=ref,
        excluded=excluded,
        replacement=updated.selected[0],
    )
    assert validate_panel_replacement(record) == request
    remaining = [
        row
        for row in rows
        if row.stratum == excluded.stratum and row not in original.selected and row != updated.selected[0]
    ]
    later = remaining[0]
    forged = updated.model_copy(update={"selected": (later, *updated.selected[1:])})
    forged_ref = seal(str(tmp_path / "handpicked.json"), forged.model_dump(mode="json"))
    with pytest.raises(ValueError, match="original seeded"):
        validate_panel_replacement(record.model_copy(update={"replacement_sample": forged_ref, "replacement": later}))


def test_original_frozen_sample_wire_format_remains_unchanged():
    payload = {
        "policy": "atlas-definition-reverification-v1",
        "source_id": "Fixture:source",
        "population": 1,
        "strata": {"script\0daytona\0separate": 1},
        "selected": [candidates(2)[1].model_dump(mode="json")],
    }
    raw = json.dumps(payload, sort_keys=True, indent=2) + "\n"
    assert (
        json.dumps(DeterministicSample.model_validate_json(raw).model_dump(mode="json"), sort_keys=True, indent=2) + "\n"
        == raw
    )


def owned_replacement_panel(tmp_path):
    plan_ref, _, _ = pass_evidence(tmp_path, "passed")
    plan = ReverificationPlan.model_validate(read_ref(plan_ref))
    source = plan.sources[0].model_copy(
        update={"current_input": {**plan.sources[0].current_input, "measured_tasks": 40}}
    )
    plan = plan.model_copy(update={"sources": (source,)})
    plan_ref = seal(str(tmp_path / "plan-40.json"), plan.model_dump(mode="json"))
    documents = {f"task-{index}": {"id": f"task-{index}"} for index in range(40)}
    rows = tuple(
        row.model_copy(update={"task_sha256": canonical_sha256(documents[row.task_id])}) for row in candidates(40)
    )
    original = stratified_sample(source.source_id, rows)
    excluded = original.selected[0]
    original_ref = seal(str(tmp_path / "original.json"), original.model_dump(mode="json"))
    old = DefinitionProbe(
        source_id=source.source_id,
        definition=source.old_definition,
        sample=original_ref,
        tasks=tuple(
            TaskProbe(task_id=row.task_id, state="passed", outcome={"oracle": {"reward": 1}, "noop": {"reward": 0}})
            for row in original.selected
        ),
        elapsed_seconds=0,
    )
    old_ref = seal(str(tmp_path / "old-32.json"), old.model_dump(mode="json"))
    records = {row.task_id: {"task_spec": json.dumps(documents[row.task_id])} for row in original.selected}
    prepared = seal(
        str(tmp_path / "original-prepared.json"),
        {
            "source": source.model_dump(mode="json"),
            "sample": original_ref.model_dump(mode="json"),
            "baseline": old_ref.model_dump(mode="json"),
            "records": records,
        },
    )
    log = (
        json.dumps(
            {
                "kind": "daytona_sandbox_lifecycle",
                "schema_version": 1,
                "event": "create_requested",
                "requested_name": "shellbox-owned",
                "sandbox_id": None,
            }
        )
        + "\n"
    ).encode()

    def archive(name, member_name, compressed):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w") as bundle:
            member = tarfile.TarInfo(member_name)
            member.size = len(log)
            bundle.addfile(member, io.BytesIO(log))
        raw = zstandard.ZstdCompressor().compress(stream.getvalue()) if compressed else None
        if raw is None:
            stream = io.BytesIO()
            with tarfile.open(fileobj=stream, mode="w:gz") as bundle:
                member = tarfile.TarInfo(member_name)
                member.size = len(log)
                bundle.addfile(member, io.BytesIO(log))
            raw = stream.getvalue()
        path = tmp_path / name
        path.write_bytes(raw)
        return ArtifactRef(uri=str(path), sha256=hashlib.sha256(raw).hexdigest())

    failure = archive("failure.tar.gz", "ownership.jsonl", False)
    current = old.model_copy(
        update={
            "definition": source.current_definition,
            "tasks": tuple(
                (
                    TaskProbe(
                        task_id=row.task_id,
                        state="unavailable",
                        outcome=None,
                        detail=(
                            f"Physical control ownership remains unresolved; attempt evidence {failure.uri} "
                            f"sha256={failure.sha256}"
                        ),
                    )
                    if row.task_id == excluded.task_id
                    else row
                )
                for row in old.tasks
            ),
        }
    )
    current_ref = seal(str(tmp_path / "prior-current.json"), current.model_dump(mode="json"))
    comparison = compare_definitions(original, original_ref, old, current)
    compared = seal(
        str(tmp_path / "prior-comparison.json"),
        {
            "comparison": comparison.model_dump(mode="json"),
            "current_input": source.current_input,
            "old": old_ref.model_dump(mode="json"),
            "current": current_ref.model_dump(mode="json"),
            "prepared": prepared.model_dump(mode="json"),
        },
    )
    job = "atlas-drift-reverify-20261128-controls-v7"
    prior = seal(
        str(tmp_path / "prior-controls.json"),
        {
            "kind": "atlas-definition-physical-controls-v1",
            "revision": plan.current_revision,
            "tree_sha": plan.current_tree_sha,
            "admission_blocked": "owned",
            "driver": {"execution_job": job, "daytona": {"account": "eval"}},
            "results": [
                {"source_id": source.source_id, "state": "UNAVAILABLE", "comparison": compared.model_dump(mode="json")}
            ],
        },
    )
    lifecycle = archive("lifecycle.tar.zst", "control-ownership/owned.jsonl", True)
    hashes, requests = archived_requests(lifecycle)
    producer = ReconciliationProducer(revision="c" * 40, tree_sha="d" * 40)
    finished = datetime.now(UTC) - timedelta(hours=3)
    terminal = seal(
        str(tmp_path / "terminal.json"),
        {
            "execution_job": job,
            "account": "eval",
            "attempt_uid": "attempt",
            "producer": producer.model_dump(mode="json"),
            "finished_at": finished.isoformat(),
            "lifecycle_archive": lifecycle.model_dump(mode="json"),
            "original_iris_archive": lifecycle.model_dump(mode="json"),
        },
    )
    attempt = UnboundControlAttempt(
        execution_job=job,
        account="eval",
        attempt_uid="attempt",
        controls=prior,
        iris_terminal_evidence=terminal,
        lifecycle_archive=lifecycle,
        lifecycle_sha256=hashes,
        unbound_requests=requests,
        finished_at=finished,
    )
    discovery = ControlCreationDiscovery(
        ruling={
            "message_id": "1" * 32,
            "execution_job": job,
            "account": "eval",
            "known_created": {"shellbox-owned": "owned-id"},
            "policy": "reconcile-stopped-eval-controls",
        },
        attempt=attempt,
        producer=producer,
        checked_at=finished + timedelta(minutes=1),
        unmatched=(),
        owned=(
            {
                "requested_name": "shellbox-owned",
                "sandbox": {"id": "owned-id", "name": "shellbox-owned", "organization_id": "eval-org", "labels": {}},
                "observed_state": "building_snapshot",
            },
        ),
    )
    discovery_ref = seal(str(tmp_path / "discovery.json"), discovery.model_dump(mode="json"))
    absence = ControlOwnedAbsence(
        discovery=discovery_ref,
        producer=producer,
        checked_at=datetime.now(UTC),
        inventory=(),
        requests=(
            {
                "requested_name": "shellbox-owned",
                "sandbox_id": "owned-id",
                "absent_by_id": True,
                "absent_by_name": True,
                "lookup_errors": (),
                "matching_ids": (),
                "resolution": "CREATED-THEN-ABSENT",
            },
        ),
    )
    absence_ref = seal(str(tmp_path / "absence.json"), absence.model_dump(mode="json"))
    precheck = seal(
        str(tmp_path / "purge-precheck.json"),
        {
            "discovery": discovery_ref.model_dump(mode="json"),
            "controls": prior.model_dump(mode="json"),
            "state": "build_failed",
            "idle_seconds": 3601,
        },
    )
    purge = seal(
        str(tmp_path / "purge.json"),
        {
            "precheck": precheck.model_dump(mode="json"),
            "confirmed_absent": True,
            "id": "owned-id",
            "name": "shellbox-owned",
        },
    )
    request = TaskReplacementRequest(
        source_id=source.source_id,
        job_name="atlas-drift-reverify-20261128-controls-v8",
        prepared=prepared,
        prior_controls=prior,
        owned_discovery=discovery_ref,
        owned_absence=absence_ref,
        purge=purge,
        failed_archive=failure,
        exclusion={
            "task_id": excluded.task_id,
            "reason": "environment-build-failed",
            "ruling": "coordinator",
            "evidence": [ref.model_dump(mode="json") for ref in (prior, purge, failure)],
        },
    )
    request_ref = seal(str(tmp_path / "replacement-request.json"), request.model_dump(mode="json"))
    updated = replacement_sample(SampleReplacement(original, excluded.task_id), rows)
    updated_ref = seal(str(tmp_path / "replacement-sample.json"), updated.model_dump(mode="json"))
    new_old = old.model_copy(
        update={
            "sample": updated_ref,
            "tasks": tuple(
                TaskProbe(task_id=row.task_id, state="passed", outcome={"oracle": {"reward": 1}, "noop": {"reward": 0}})
                for row in updated.selected
            ),
        }
    )
    new_old_ref = seal(str(tmp_path / "replacement-baseline.json"), new_old.model_dump(mode="json"))
    new_prepared = seal(
        str(tmp_path / "replacement-prepared.json"),
        {
            "source": source.model_dump(mode="json"),
            "sample": updated_ref.model_dump(mode="json"),
            "baseline": new_old_ref.model_dump(mode="json"),
            "records": {row.task_id: {"task_spec": json.dumps(documents[row.task_id])} for row in updated.selected},
        },
    )
    decision = TaskPanelReplacement(
        request=request_ref,
        original_sample=original_ref,
        replacement_sample=updated_ref,
        prepared=new_prepared,
        excluded=excluded,
        replacement=updated.selected[0],
    )
    decision_ref = seal(str(tmp_path / "replacement-decision.json"), decision.model_dump(mode="json"))
    return plan, source, plan_ref, prior, request, new_prepared, decision_ref, updated


@pytest.mark.parametrize("outcome", ["passed", "unavailable"])
def test_resolved_owned_retry_executes_only_replacement_and_preserves_row_exclusion(tmp_path, monkeypatch, outcome):
    plan, source, plan_ref, prior, request, prepared, decision, updated = owned_replacement_panel(tmp_path)
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    (secrets / "DAYTONA_EVAL_API_KEY").write_text("fixture-key")
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(secrets))
    driver = {
        "daytona": {"api_url": "https://fixture.invalid/api", "target": "us", "account": "eval", "cpu_budget": 256},
        "retry_of": prior.model_dump(mode="json"),
        "execution_job": request.job_name,
        "scope_exclusions": {},
        "ownership_reconciliation": request.owned_absence.model_dump(mode="json"),
        "task_replacement": read_ref(decision)["request"],
    }
    worker = PhysicalPass(plan, tmp_path, StoragePath(str(tmp_path / "executed")), driver)
    executions = []

    def execute(source, prepared, record, qualification, *, baseline):
        identifier = json.loads(record["task_spec"])["id"]
        executions.append((identifier, baseline))
        return TaskProbe(
            task_id=identifier,
            state=outcome,
            outcome={"oracle": {"reward": 1}, "noop": {"reward": 0}} if outcome == "passed" else None,
        )

    monkeypatch.setattr(worker, "task", execute)
    reference, state = worker.source(prepared, decision)
    expected = "MATCHED" if outcome == "passed" else "UNAVAILABLE"
    assert executions == [(updated.selected[0].task_id, False)] and state == expected
    assert checked_comparison(source, reference, read_ref).state == expected
    assert len(read_ref(reference)["reused_current"]["task_ids"]) == 31
    preparation = seal(
        str(tmp_path / "preparation-40.json"),
        {
            "plan": plan_ref.model_dump(mode="json"),
            "revision": plan.current_revision,
            "tree_sha": plan.current_tree_sha,
            "results": [{"source_id": source.source_id, "state": "CONTROLS_READY"}],
        },
    )
    controls = seal(
        str(tmp_path / "complete-controls.json"),
        {
            "preparation": preparation.model_dump(mode="json"),
            "revision": plan.current_revision,
            "tree_sha": plan.current_tree_sha,
            "driver": driver,
            "out_of_scope": {},
            "admission_blocked": None,
            "results": [
                {"source_id": source.source_id, "state": state, "comparison": reference.model_dump(mode="json")}
            ],
        },
    )
    index = collect_index(plan_ref, preparation, controls)
    if outcome == "unavailable":
        assert index.blocked and source.source_id in index.unavailable and not index.demotions
        with pytest.raises(ValueError):
            publish_index(index, str(tmp_path / "second-build-failure"))
        return
    assert not index.blocked and index.qualified[source.source_id].row_exclusions == (request.exclusion,)
    forged = index.model_copy(
        update={
            "qualified": {source.source_id: index.qualified[source.source_id].model_copy(update={"row_exclusions": ()})}
        }
    )
    with pytest.raises(ValueError):
        publish_index(forged, str(tmp_path / "unrecorded-exclusion"))
    stripped = read_ref(reference)
    stripped.pop("sample_replacement")
    stripped_ref = seal(str(tmp_path / "missing-row-decision.json"), stripped)
    with pytest.raises(ValueError, match="append-only task exclusion"):
        checked_comparison(source, stripped_ref, read_ref)
