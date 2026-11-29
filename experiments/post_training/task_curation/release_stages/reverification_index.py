# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recheck paired receipts before publishing definition qualification seals."""

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from finestore.rl.curation import ActorCensusInput, RuledTaskExclusion
from finestore.rl.status_taxonomy import ExclusionClaim, ExclusionEvidence, ExclusionEvidenceKind, ExclusionReason
from pydantic import BaseModel, ConfigDict, Field
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification import (
    BaselineReplayUnavailable,
    ComparisonState,
    DefinitionComparison,
    DefinitionProbe,
    DeterministicSample,
    FrozenDefinition,
    ProbeState,
    compare_definitions,
    qualify_current_definition,
)
from experiments.post_training.task_curation.release_stages.reverification_deferral import ReverificationDeferral
from experiments.post_training.task_curation.release_stages.reverification_plan import (
    ReverificationPlan,
    SourceReverification,
)
from experiments.post_training.task_curation.release_stages.reverification_replacement import (
    TaskPanelReplacement,
    TaskReplacementRequest,
    validate_failed_build,
    validate_panel_replacement,
)
from experiments.post_training.task_curation.release_stages.reverification_scope import (
    ControlScopeExclusion,
    validate_scope_exclusions,
)
from experiments.post_training.task_curation.release_stages.reverification_static_evidence import (
    StaticRouteRequest,
    qualification_route,
)

Reader = Callable[[ArtifactRef], dict]


class DefinitionQualification(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    current_input: ActorCensusInput
    definition: FrozenDefinition
    sample: ArtifactRef
    comparison: ArtifactRef
    state: Literal[ComparisonState.MATCHED, ComparisonState.CURRENT_QUALIFIED]
    baseline_unreplayable: BaselineReplayUnavailable | None = None
    row_exclusions: tuple[RuledTaskExclusion, ...] = Field(default=(), exclude_if=lambda value: not value)


class ReverificationIndex(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-definition-qualification-index-v1"] = "atlas-definition-qualification-index-v1"
    plan: ArtifactRef
    preparation: ArtifactRef
    controls: ArtifactRef
    corrections: tuple[ArtifactRef, ...]
    qualified: dict[str, DefinitionQualification]
    demotions: dict[str, tuple[ExclusionClaim, ...]]
    unavailable: dict[str, str]
    planned_pending: tuple[str, ...]
    excluded: dict[str, ControlScopeExclusion]
    admission_blocked: str | None
    deferred: dict[str, ReverificationDeferral] = Field(default_factory=dict, exclude_if=lambda value: not value)

    @property
    def blocked(self) -> bool:
        return bool(self.unavailable or self.admission_blocked)


class QualificationSelection(BaseModel):
    """Conclusive source decisions and unresolved checks from one unchanged pass."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-definition-conclusive-selection-v1"] = "atlas-definition-conclusive-selection-v1"
    index: ArtifactRef
    source_ids: tuple[str, ...] = Field(min_length=1)


def conclusive_source_ids(index: ReverificationIndex) -> tuple[str, ...]:
    return tuple(
        sorted(
            set(index.qualified)
            | set(index.demotions)
            | set(index.excluded)
            | set(index.planned_pending)
            | set(index.deferred)
        )
    )


def read_conclusive_selection(selection: QualificationSelection) -> ReverificationIndex:
    """Recheck the complete pass, including every residual and measured failure."""
    index = ReverificationIndex.model_validate(read_ref(selection.index))
    if collect_index(index.plan, index.preparation, index.controls, index.corrections) != index:
        raise ValueError("Conclusive selection differs from its complete paired evidence")
    if index.admission_blocked is not None:
        raise ValueError("Unresolved admission or ownership blocks every source selection")
    if selection.source_ids != conclusive_source_ids(index) or set(selection.source_ids) & index.unavailable.keys():
        raise ValueError("Selection must retain every conclusive decision and no unavailable source")
    return index


def publish_conclusive_selection(index: ReverificationIndex, root: str) -> ArtifactRef:
    """Preserve the whole observation while selecting only its conclusive decisions."""
    document = index.model_dump(mode="json")
    reference = seal(
        str(StoragePath(root) / "qualification-observations" / f"{canonical_sha256(document)}.json"), document
    )
    selection = QualificationSelection(index=reference, source_ids=conclusive_source_ids(index))
    read_conclusive_selection(selection)
    selected = selection.model_dump(mode="json")
    return seal(str(StoragePath(root) / "qualification-selections" / f"{canonical_sha256(selected)}.json"), selected)


@dataclass(frozen=True)
class CheckedSource:
    source_id: str
    reference: ArtifactRef
    comparison: DefinitionComparison
    row_exclusions: tuple[RuledTaskExclusion, ...] = ()


@dataclass(frozen=True)
class UnavailableSource:
    source_id: str
    detail: str


@dataclass(frozen=True)
class RetryProbes:
    old: DefinitionProbe
    old_ref: ArtifactRef
    current: DefinitionProbe
    current_ref: ArtifactRef


def checked_retry_probes(
    plan: ReverificationPlan,
    source: SourceReverification,
    sample_ref: ArtifactRef,
    prior_ref: ArtifactRef,
    reader: Reader = read_ref,
    *,
    ownership_ref: ArtifactRef | None = None,
    replacement_ref: ArtifactRef | None = None,
) -> RetryProbes | None:
    """Reuse graded outcomes only at the identical input, definition and full panel."""
    prior = reader(prior_ref)
    if prior["kind"] != "atlas-definition-physical-controls-v1" or (prior["revision"], prior["tree_sha"]) != (
        plan.current_revision,
        plan.current_tree_sha,
    ):
        raise ValueError("Cached controls belong to another frozen execution tree")
    if prior["admission_blocked"] is not None:
        if ownership_ref is None:
            return None
        require_retry_ownership(prior_ref, ownership_ref)
    rows = [row for row in prior["results"] if row["source_id"] == source.source_id]
    if len(rows) > 1:
        raise ValueError("Cached controls repeat a source")
    if not rows or "comparison" not in rows[0]:
        return None
    reference = ArtifactRef.model_validate(rows[0]["comparison"])
    comparison = checked_comparison(source, reference, reader)
    if comparison.sample != sample_ref:
        if replacement_ref is None:
            raise ValueError("Cached controls differ from the exact sampled panel")
        record = TaskPanelReplacement.model_validate(reader(replacement_ref))
        request = validate_panel_replacement(record, reader)
        validate_failed_build(request, reader)
        if (
            request.prior_controls != prior_ref
            or record.original_sample != comparison.sample
            or record.replacement_sample != sample_ref
        ):
            raise ValueError("Cached controls differ from the ruled original and replacement panels")
    if rows[0]["state"] != comparison.state.value:
        raise ValueError("Cached controls differ from the exact sampled panel or paired result")
    document = reader(reference)
    old_ref = ArtifactRef.model_validate(document["old"])
    current_ref = ArtifactRef.model_validate(document["current"])
    old = DefinitionProbe.model_validate(reader(old_ref))
    current = DefinitionProbe.model_validate(reader(current_ref))
    if current.execution != "executed":
        raise ValueError("Cached CURRENT controls must be executed outcomes")
    return RetryProbes(old, old_ref, current, current_ref)


def require_retry_ownership(controls: ArtifactRef, reconciliation: ArtifactRef) -> None:
    # Keep the provider SDK optional for metadata-only index inspection.
    from experiments.post_training.task_curation.release_stages.reverification_ownership import (  # noqa: PLC0415
        validate_ownership_reconciliation,
    )

    validate_ownership_reconciliation(controls, reconciliation)


def checked_comparison(source: SourceReverification, reference: ArtifactRef, reader: Reader) -> DefinitionComparison:
    """Reconstruct the decision from the complete same-ID probe pair."""
    document = reader(reference)
    comparison = DefinitionComparison.model_validate(document["comparison"])
    if (
        document["current_input"] != source.current_input
        or comparison.source_id != source.source_id
        or comparison.old_definition != source.old_definition
        or comparison.current_definition != source.current_definition
    ):
        raise ValueError(f"Comparison does not bind the frozen source/definition: {source.source_id}")
    sample = DeterministicSample.model_validate(reader(comparison.sample))
    if sample.population != source.current_input["measured_tasks"]:
        raise ValueError("Comparison sample belongs to another population")
    old_key, current_key = ("baseline_probe", "current_probe") if source.mode == "static" else ("old", "current")
    old = DefinitionProbe.model_validate(reader(ArtifactRef.model_validate(document[old_key])))
    current = DefinitionProbe.model_validate(reader(ArtifactRef.model_validate(document[current_key])))
    replacement_ref = document.get("sample_replacement")
    replacement = (
        TaskPanelReplacement.model_validate(reader(ArtifactRef.model_validate(replacement_ref)))
        if replacement_ref
        else None
    )
    if (sample.excluded_task_ids or sample.replacement_candidates) and replacement is None:
        raise ValueError("A changed panel requires its append-only task exclusion and replacement record")
    if replacement is not None:
        request = validate_panel_replacement(replacement, reader)
        validate_failed_build(request, reader)
        if (
            request.source_id != source.source_id
            or replacement.replacement_sample != comparison.sample
            or document["prepared"] != replacement.prepared.model_dump(mode="json")
            or SourceReverification.model_validate(reader(request.prepared)["source"]) != source
            or document["driver"]["execution_job"] != request.job_name
            or document["driver"].get("task_replacement") != replacement.request.model_dump(mode="json")
        ):
            raise ValueError("Replacement comparison does not bind its frozen source and registered execution")
    reused = document.get("reused_current")
    if replacement is not None and reused is None:
        raise ValueError("Replacement must preserve the original conclusive control provenance")
    if reused is not None:
        if source.mode != "controls":
            raise ValueError("Static comparisons cannot borrow physical control probes")
        # A reused task remains bound to its original executed probe and exact
        # source panel; a retry cannot turn an unavailable or failed task into a pass.
        prior_ref = ArtifactRef.model_validate(reused["controls"])
        prior = reader(prior_ref)
        if prior["admission_blocked"] is not None:
            reconciliation = document["driver"].get("ownership_reconciliation")
            if reconciliation is None:
                raise ValueError("Reused controls lack resolved ownership")
            require_retry_ownership(prior_ref, ArtifactRef.model_validate(reconciliation))
        if (
            prior["kind"] != "atlas-definition-physical-controls-v1"
            or (prior["revision"], prior["tree_sha"])
            != (source.current_definition.revision, source.current_definition.tree_sha)
            or document["driver"]["retry_of"] != prior_ref.model_dump(mode="json")
        ):
            raise ValueError("Reused controls lack resolved ownership or exact frozen retry lineage")
        prior_rows = [row for row in prior["results"] if row["source_id"] == source.source_id]
        if len(prior_rows) != 1 or "comparison" not in prior_rows[0]:
            raise ValueError("Reused controls need one original paired comparison")
        prior_comparison = ArtifactRef.model_validate(prior_rows[0]["comparison"])
        original = reader(prior_comparison)
        checked = checked_comparison(source, prior_comparison, reader)
        original_ref = ArtifactRef.model_validate(original["current"])
        original_probe = DefinitionProbe.model_validate(reader(original_ref))
        if (
            (
                checked.sample != comparison.sample
                and (replacement is None or replacement.original_sample != checked.sample)
            )
            or original_ref != ArtifactRef.model_validate(reused["probe"])
            or original_probe.execution != "executed"
        ):
            raise ValueError("Reused controls name another sampled panel or original probe")
        task_ids = reused["task_ids"]
        originals = {task.task_id: task for task in original_probe.tasks}
        actual = {task.task_id: task for task in current.tasks}
        if not task_ids or len(set(task_ids)) != len(task_ids):
            raise ValueError("Reused controls must name distinct original task IDs")
        if replacement is not None and set(task_ids) != set(originals) - {replacement.excluded.task_id}:
            raise ValueError("Replacement must preserve every original conclusive task proof")
        for task_id in task_ids:
            task = originals.get(task_id)
            if task is None or task.state is ProbeState.UNAVAILABLE or actual.get(task_id) != task:
                raise ValueError("Reused control differs from its conclusive original outcome")
    provenance = comparison.baseline_unreplayable
    if provenance is None:
        recomputed = compare_definitions(sample, comparison.sample, old, current)
    else:
        if source.mode != "controls" or provenance.old_probe != ArtifactRef.model_validate(document[old_key]):
            raise ValueError("Fresh CURRENT qualification does not bind the actual old-runtime probe")
        recomputed = qualify_current_definition(sample, comparison.sample, old, provenance.old_probe, current)
    if recomputed != comparison:
        raise ValueError(f"Comparison differs from its actual task probes: {source.source_id}")
    return comparison


@dataclass(frozen=True)
class PassComparisons:
    controls: dict
    excluded: dict[str, ControlScopeExclusion]
    rows: dict[str, dict]


def comparison_evidence(
    plan: ReverificationPlan,
    plan_ref: ArtifactRef,
    preparation_ref: ArtifactRef,
    controls_ref: ArtifactRef,
    corrections: tuple[ArtifactRef, ...],
    reader: Reader,
) -> PassComparisons:
    """Validate pass lineage and resolve each source's authoritative comparison."""
    preparation, controls = reader(preparation_ref), reader(controls_ref)
    if (
        preparation["plan"] != plan_ref.model_dump(mode="json")
        or controls["preparation"] != preparation_ref.model_dump(mode="json")
        or any(
            (row["revision"], row["tree_sha"]) != (plan.current_revision, plan.current_tree_sha)
            for row in (preparation, controls)
        )
    ):
        raise ValueError("Qualification receipts name another frozen plan or preparation")
    sources = {source.source_id: source for source in plan.sources}
    if len(sources) != len(plan.sources):
        raise ValueError("Re-verification plan repeats a source")
    excluded = validate_scope_exclusions(plan, controls["driver"]["scope_exclusions"])
    if controls["out_of_scope"] != {key: value.model_dump(mode="json") for key, value in excluded.items()}:
        raise ValueError("Control scope differs from its exact typed driver exclusions")
    rows = {}
    for report in (preparation, controls):
        seen = set()
        for row in report["results"]:
            source_id = row["source_id"]
            if source_id not in sources or source_id in seen:
                raise ValueError(f"Unexpected or repeated result source: {source_id}")
            seen.add(source_id)
            if source_id in excluded or row["state"] == "CONTROLS_READY":
                continue
            if source_id in rows:
                raise ValueError(f"Multiple authoritative comparisons for {source_id}")
            rows[source_id] = row
    corrected = set()
    for reference in corrections:
        correction = reader(reference)
        request = StaticRouteRequest.model_validate(reader(ArtifactRef.model_validate(correction["request"])))
        if request.plan != plan_ref or request.preparation != preparation_ref or request.source_id in corrected:
            raise ValueError("Static correction names another pass or repeats a source")
        source = sources[request.source_id]
        prior = rows[request.source_id]
        route = qualification_route(source, reader(request.summary))
        if (
            correction["route_proof"] != request.summary.model_dump(mode="json")
            or correction["docker_build_execution"] != route
            or correction["supersedes_comparison"] != prior["comparison"]
        ):
            raise ValueError("Static correction does not supersede the exact original comparison")
        rows[request.source_id] = {"source_id": request.source_id, "comparison": reference.model_dump(mode="json")}
        corrected.add(request.source_id)
    return PassComparisons(controls, excluded, rows)


def collect_index(
    plan_ref: ArtifactRef,
    preparation_ref: ArtifactRef,
    controls_ref: ArtifactRef,
    corrections: tuple[ArtifactRef, ...] = (),
    *,
    reader: Reader = read_ref,
) -> ReverificationIndex:
    """Collect existing evidence only; unavailable sources never receive a seal."""
    plan = ReverificationPlan.model_validate(reader(plan_ref))
    evidence = comparison_evidence(plan, plan_ref, preparation_ref, controls_ref, corrections, reader)
    controls, excluded, rows = evidence.controls, evidence.excluded, evidence.rows
    sources = {source.source_id: source for source in plan.sources}
    unavailable = dict(plan.unavailable)
    qualified, demotions = {}, dict(plan.known_demotions)
    replacement_ref = controls["driver"].get("task_replacement")
    replacement_request = (
        TaskReplacementRequest.model_validate(reader(ArtifactRef.model_validate(replacement_ref)))
        if replacement_ref
        else None
    )
    if replacement_request is not None and replacement_request.source_id not in sources:
        raise ValueError("Task replacement names a source outside the frozen pass")

    def check(source_id):
        row = rows.get(source_id)
        if row is None or "comparison" not in row:
            return UnavailableSource(source_id, (row or {}).get("detail", "Complete paired comparison is unavailable"))
        reference = ArtifactRef.model_validate(row["comparison"])
        comparison = checked_comparison(sources[source_id], reference, reader)
        if "state" in row and row["state"] != comparison.state.value:
            raise ValueError("Summary state differs from its paired comparison")
        row_exclusions = ()
        if replacement_request is not None and source_id == replacement_request.source_id:
            document = reader(reference)
            if "sample_replacement" not in document:
                raise ValueError("Replacement qualification omits its row exclusion decision")
            panel = TaskPanelReplacement.model_validate(
                reader(ArtifactRef.model_validate(document["sample_replacement"]))
            )
            if panel.request.model_dump(mode="json") != replacement_ref:
                raise ValueError("Row exclusion differs from the registered control driver")
            row_exclusions = (replacement_request.exclusion,)
        return CheckedSource(source_id, reference, comparison, row_exclusions)

    with ThreadPoolExecutor(max_workers=8) as workers:
        results = list(workers.map(check, sorted(set(sources) - excluded.keys())))
    for result in results:
        if isinstance(result, UnavailableSource):
            unavailable[result.source_id] = result.detail
            continue
        source_id, reference, comparison = result.source_id, result.reference, result.comparison
        if comparison.state is ComparisonState.UNAVAILABLE:
            unavailable[source_id] = f"{len(comparison.unavailable_tasks)} tasks lack conclusive paired outcomes"
        elif comparison.state is ComparisonState.RECIPE_DRIFT:
            claim = ExclusionClaim(
                reason=ExclusionReason.RECIPE_DRIFT,
                evidence=ExclusionEvidence(
                    kind=ExclusionEvidenceKind.RECEIPT,
                    message=(
                        "Current definition failed or changed graded outcomes on "
                        f"{len(comparison.changed_tasks)} identical sampled tasks"
                    ),
                    uri=reference.uri,
                    sha256=reference.sha256,
                ),
            )
            demotions[source_id] = (claim,)
        else:
            source = sources[source_id]
            qualified[source_id] = DefinitionQualification(
                source_id=source_id,
                current_input=source.current_input,
                definition=source.current_definition,
                sample=comparison.sample,
                comparison=reference,
                state=comparison.state,
                baseline_unreplayable=comparison.baseline_unreplayable,
                row_exclusions=result.row_exclusions,
            )
    return ReverificationIndex(
        plan=plan_ref,
        preparation=preparation_ref,
        controls=controls_ref,
        corrections=corrections,
        qualified=qualified,
        demotions=demotions,
        unavailable=unavailable,
        planned_pending=plan.pending,
        excluded=excluded,
        admission_blocked=controls["admission_blocked"],
        deferred=plan.deferred,
    )


def publish_index(index: ReverificationIndex, root: str) -> ArtifactRef:
    """Publish a complete index append-only; blocked passes remain diagnostic evidence."""
    if index.blocked:
        raise ValueError("UNAVAILABLE re-verification or unresolved admission blocks qualification index publication")
    measured = collect_index(index.plan, index.preparation, index.controls, index.corrections)
    if measured != index:
        raise ValueError("Qualification index differs from its paired receipt evidence")
    document = index.model_dump(mode="json")
    return seal(str(StoragePath(root) / "qualification-seals" / f"{canonical_sha256(document)}.json"), document)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-ref", type=Path, required=True)
    parser.add_argument("--preparation-ref", type=Path, required=True)
    parser.add_argument("--controls-ref", type=Path, required=True)
    parser.add_argument("--correction-ref", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    publication = parser.add_mutually_exclusive_group()
    publication.add_argument("--write", action="store_true")
    publication.add_argument("--write-conclusive-selection", action="store_true")
    args = parser.parse_args()
    configure_coreweave_s3()
    references = [
        ArtifactRef.model_validate_json(path.read_text())
        for path in (args.plan_ref, args.preparation_ref, args.controls_ref)
    ]
    corrections = tuple(ArtifactRef.model_validate_json(path.read_text()) for path in args.correction_ref)
    index = collect_index(*references, corrections)
    args.output.write_text(index.model_dump_json(indent=2) + "\n")
    result = {
        "matched": sum(row.state is ComparisonState.MATCHED for row in index.qualified.values()),
        "current_qualified": sum(row.state is ComparisonState.CURRENT_QUALIFIED for row in index.qualified.values()),
        "demotions": len(index.demotions),
        "unavailable": index.unavailable,
        "excluded": sorted(index.excluded),
        "blocked": index.blocked,
        "production_writes": 0,
    }
    if args.write or args.write_conclusive_selection:
        plan = ReverificationPlan.model_validate(read_ref(references[0]))
        reference = (
            publish_conclusive_selection(index, plan.artifact_root)
            if args.write_conclusive_selection
            else publish_index(index, plan.artifact_root)
        )
        result["reference"] = reference.model_dump(mode="json")
        result["production_writes"] = 1
    print(json.dumps(result, sort_keys=True))
    return int(index.blocked)


if __name__ == "__main__":
    raise SystemExit(main())
