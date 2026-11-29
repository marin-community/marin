# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A ruled task exclusion and one deterministic replacement in the same frozen stratum."""

import argparse
import hashlib
import io
import json
import tarfile
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from finestore.rl.curation import RuledTaskExclusion
from pydantic import BaseModel, ConfigDict, model_validator
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification import (
    DefinitionProbe,
    DeterministicSample,
    ProbeState,
    SampleCandidate,
    sample_order,
)
from experiments.post_training.task_curation.release_stages.reverification_plan import (
    ReverificationPlan,
    SourceReverification,
)

Reader = Callable[[ArtifactRef], dict]


class TaskReplacementRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-environment-build-failed-replacement-v1"] = "atlas-environment-build-failed-replacement-v1"
    source_id: str
    job_name: str
    prepared: ArtifactRef
    prior_controls: ArtifactRef
    owned_discovery: ArtifactRef
    owned_absence: ArtifactRef
    purge: ArtifactRef
    failed_archive: ArtifactRef
    reason: Literal["environment-build-failed"] = "environment-build-failed"
    exclusion: RuledTaskExclusion

    @model_validator(mode="after")
    def one_ruled_failure(self):
        if self.exclusion.reason != self.reason:
            raise ValueError("Task replacement requires the typed environment-build-failed exclusion")
        expected = {(ref.uri, ref.sha256) for ref in (self.prior_controls, self.purge, self.failed_archive)}
        if not expected.issubset({(ref.uri, ref.sha256) for ref in self.exclusion.evidence}):
            raise ValueError("Task exclusion must preserve controls, failed build and cleanup evidence")
        return self


class TaskPanelReplacement(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-task-panel-replacement-v1"] = "atlas-task-panel-replacement-v1"
    request: ArtifactRef
    original_sample: ArtifactRef
    replacement_sample: ArtifactRef
    prepared: ArtifactRef
    excluded: SampleCandidate
    replacement: SampleCandidate


@dataclass(frozen=True)
class SampleReplacement:
    original: DeterministicSample
    excluded_task_id: str


def replacement_sample(replacement: SampleReplacement, rows: Iterable[SampleCandidate]) -> DeterministicSample:
    """Select the next unselected task by the original seeded order in the failed task's stratum."""
    sample, excluded_id = replacement.original, replacement.excluded_task_id
    if sample.excluded_task_ids or sample.replacement_candidates:
        raise ValueError("A replacement panel cannot replace a second failed build; stop and report")
    selected = {row.task_id: row for row in sample.selected}
    if excluded_id not in selected:
        raise ValueError("Excluded task is not in the original frozen panel")
    excluded = selected[excluded_id]
    seen, found, strata, next_row, candidates = set(), {}, Counter(), None, []
    for row in rows:
        if row.task_id in seen:
            raise ValueError("Replacement population repeats a task ID")
        seen.add(row.task_id)
        candidates.append(row)
        strata["\0".join(row.stratum)] += 1
        if row.task_id in selected:
            found[row.task_id] = row
        elif row.stratum == excluded.stratum and (
            next_row is None
            or sample_order(sample.source_id, row.task_id) < sample_order(sample.source_id, next_row.task_id)
        ):
            next_row = row
    if len(seen) != sample.population or dict(strata) != sample.strata or found != selected:
        raise ValueError("Replacement scan differs from the original full population and panel")
    if next_row is None:
        raise ValueError("No unselected same-stratum task remains; do not borrow another family")
    return sample.model_copy(
        update={
            "selected": tuple(next_row if row.task_id == excluded_id else row for row in sample.selected),
            "replacement_candidates": tuple(candidates),
            "excluded_task_ids": (excluded_id,),
        }
    )


def validate_panel_replacement(record: TaskPanelReplacement, reader: Reader = read_ref) -> TaskReplacementRequest:
    request = TaskReplacementRequest.model_validate(reader(record.request))
    old = DeterministicSample.model_validate(reader(record.original_sample))
    new = DeterministicSample.model_validate(reader(record.replacement_sample))
    expected = tuple(record.replacement if row == record.excluded else row for row in old.selected)
    if (
        request.source_id != old.source_id
        or request.exclusion.task_id != record.excluded.task_id
        or record.excluded not in old.selected
        or new.selected != expected
        or record.replacement.task_id in {row.task_id for row in old.selected}
        or record.replacement.stratum != record.excluded.stratum
        or (old.source_id, old.population, old.strata, old.policy)
        != (new.source_id, new.population, new.strata, new.policy)
    ):
        raise ValueError("Replacement changed more than the one ruled task or its frozen stratum")
    if replacement_sample(SampleReplacement(old, record.excluded.task_id), new.replacement_candidates) != new:
        raise ValueError("Replacement is not the next task in the original seeded same-stratum order")
    return request


def validate_failed_build(request: TaskReplacementRequest, reader: Reader = read_ref) -> None:
    # The provider SDK/CLI dependency is optional for metadata-only planning.
    from experiments.post_training.task_curation.release_stages.reverification_ownership import (  # noqa: PLC0415
        validate_creation_discovery,
        validate_ownership_reconciliation,
    )

    discovery = validate_creation_discovery(request.prior_controls, request.owned_discovery)
    validate_ownership_reconciliation(request.prior_controls, request.owned_absence)
    purge = reader(request.purge)
    precheck = reader(ArtifactRef.model_validate(purge["precheck"]))
    bindings = {row.sandbox.id: row.requested_name for row in discovery.owned}
    if (
        not purge["confirmed_absent"]
        or purge["id"] not in bindings
        or purge["name"] != bindings[purge["id"]]
        or precheck["discovery"] != request.owned_discovery.model_dump(mode="json")
        or precheck["controls"] != request.prior_controls.model_dump(mode="json")
        or precheck["state"] != "build_failed"
        or precheck["idle_seconds"] <= 3600
    ):
        raise ValueError("Task replacement requires the exact owned terminal build failure and confirmed cleanup")
    prior = reader(request.prior_controls)
    if prior["driver"].get("task_replacement") is not None:
        raise ValueError("A second failed build cannot trigger another substitution; stop and report")
    entries = [row for row in prior["results"] if row["source_id"] == request.source_id]
    if len(entries) != 1 or "comparison" not in entries[0]:
        raise ValueError("Task exclusion lacks its original source comparison")
    compared = reader(ArtifactRef.model_validate(entries[0]["comparison"]))
    current = DefinitionProbe.model_validate(reader(ArtifactRef.model_validate(compared["current"])))
    failed = [row for row in current.tasks if row.task_id == request.exclusion.task_id]
    if (
        len(failed) != 1
        or failed[0].state is not ProbeState.UNAVAILABLE
        or request.failed_archive.uri not in failed[0].detail
        or request.failed_archive.sha256 not in failed[0].detail
        or compared["prepared"] != request.prepared.model_dump(mode="json")
    ):
        raise ValueError("Task exclusion differs from its exact unavailable control archive")
    if any(row.state is not ProbeState.PASSED for row in current.tasks if row.task_id != request.exclusion.task_id):
        raise ValueError("Replacement requires every other original task to have a conclusive pass")
    if any(
        row["state"] not in {"MATCHED", "CURRENT_QUALIFIED"}
        for row in prior["results"]
        if row["source_id"] != request.source_id
    ):
        raise ValueError("Replacement retry cannot execute other unavailable source panels")
    with StoragePath(request.failed_archive.uri).open("rb") as stream:
        raw = stream.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024 or hashlib.sha256(raw).hexdigest() != request.failed_archive.sha256:
        raise ValueError("Task failure archive exceeds its bound or differs from its digest")
    requests, total = set(), 0
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        for member in archive:
            total += member.size
            if total > 8 * 1024 * 1024:
                raise ValueError("Task failure archive expands beyond its metadata bound")
            if member.isfile() and member.name.endswith(".jsonl"):
                for line in archive.extractfile(member).read().splitlines():
                    row = json.loads(line)
                    if row.get("kind") == "daytona_sandbox_lifecycle" and row.get("event") == "create_requested":
                        requests.add(row["requested_name"])
    if bindings[purge["id"]] not in requests:
        raise ValueError("Failed task archive does not own the purged asynchronous creation")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--plan-ref", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Submission/SDK dependencies stay outside the pure selection model imports.
    from experiments.post_training.task_curation.release_stages.reverification_jobs import (  # noqa: PLC0415
        require_clean_landed_checkout,
    )

    require_clean_landed_checkout()
    configure_coreweave_s3()
    plan = ReverificationPlan.model_validate(read_ref(ArtifactRef.model_validate_json(args.plan_ref.read_text())))
    request = TaskReplacementRequest.model_validate_json(args.request.read_text())
    expected = next(source for source in plan.sources if source.source_id == request.source_id)
    prepared = read_ref(request.prepared)
    if SourceReverification.model_validate(prepared["source"]) != expected:
        raise ValueError("Task exclusion belongs to another frozen source/input")
    original = DeterministicSample.model_validate(read_ref(ArtifactRef.model_validate(prepared["sample"])))
    if original.excluded_task_ids:
        raise ValueError("A second build replacement is forbidden; stop and report")
    validate_failed_build(request)
    reference = seal(
        str(
            StoragePath(plan.artifact_root)
            / "task-exclusions"
            / (canonical_sha256(request.model_dump(mode="json")) + ".json")
        ),
        request.model_dump(mode="json"),
    )
    args.output.write_text(reference.model_dump_json() + "\n")
    print(reference.model_dump_json())


if __name__ == "__main__":
    main()
