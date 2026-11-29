# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read bounded task proofs from verified regional qualification artifacts."""

import hashlib
import re
import tempfile
from decimal import Decimal
from pathlib import Path
from shutil import copyfileobj
from urllib.parse import unquote, urlsplit

import ijson
from huggingface_hub import hf_hub_download
from ijson.common import ObjectBuilder
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.pipeline.oracle_filter import (
    MechanicalOracleTaskReceipt,
    OracleTaskReceipt,
)
from taskcompendium.pipeline.static_retention import NoOracleSourceContext, StaticRetainedTaskReceipt

from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.release_stages.reverification import (
    DefinitionProbe,
    DeterministicSample,
    FrozenDefinition,
    TaskProbe,
)


def qualification_location(uri: str) -> StoragePath:
    """Use the authenticated Hub reader for immutable dataset resolve URLs."""
    url = urlsplit(uri)
    if url.scheme != "https" or url.hostname != "huggingface.co":
        return StoragePath(uri)
    parts = url.path.lstrip("/").split("/", 5)
    if (
        len(parts) != 6
        or parts[0] != "datasets"
        or parts[3] != "resolve"
        or re.fullmatch(r"[0-9a-f]{40}", parts[4]) is None
        or not parts[5]
        or url.query
        or url.fragment
        or url.username
        or url.password
    ):
        raise ValueError("Qualification Hub artifacts require an immutable dataset resolve URL")
    return StoragePath(
        hf_hub_download(
            repo_id=f"{parts[1]}/{parts[2]}",
            filename=unquote(parts[5]),
            revision=parts[4],
            repo_type="dataset",
        )
    )


def stage_verified(reference: ArtifactRef, destination: Path) -> Path:
    """Stream immutable bytes to the regional worker, checking their digest before use."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=destination.name + ".", delete=False) as output:
            temporary = Path(output.name)
            try:
                with qualification_location(reference.uri).open("rb") as incoming:
                    copyfileobj(incoming, output)
                output.flush()
                with temporary.open("rb") as verified:
                    if hashlib.file_digest(verified, "sha256").hexdigest() != reference.sha256:
                        raise ValueError("Downloaded qualification artifact differs from its frozen digest")
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
    with destination.open("rb") as incoming:
        if hashlib.file_digest(incoming, "sha256").hexdigest() != reference.sha256:
            raise ValueError(f"Qualification artifact differs from its frozen digest: {reference.uri}")
    return destination


def selected_filter_evidence(path: Path, task_ids: set[str]) -> dict:
    """Parse one task proof at a time, keeping only the chosen panel and header."""
    builder = ObjectBuilder()
    current = None
    count = 0
    identifiers = set()
    with path.open("rb") as stream:
        for prefix, event, value in ijson.parse(stream):
            if isinstance(value, Decimal):
                value = float(value)
            if prefix == "tasks" and event == "map_key":
                if value in identifiers:
                    raise ValueError("Qualification artifact repeats a task ID")
                identifiers.add(value)
                current = value
                count += 1
                if current in task_ids:
                    builder.event(event, value)
            elif prefix.startswith("tasks."):
                if current in task_ids:
                    builder.event(event, value)
            else:
                builder.event(event, value)
    result = builder.value
    if count + result.get("conversion_rejections", 0) != result["input_rows"]:
        raise ValueError("Qualification artifact does not conserve its full task population")
    if set(result["tasks"]) != task_ids:
        raise ValueError("The sealed qualification does not cover every sampled task")
    return result


def baseline_from_filter(
    sample: DeterministicSample,
    sample_ref: ArtifactRef,
    definition: FrozenDefinition,
    filter_ref: ArtifactRef,
    path: Path,
    declaration: dict,
    current_input: dict,
) -> DefinitionProbe:
    document = selected_filter_evidence(path, {task.task_id for task in sample.selected})
    qualified = declaration.get("oracle_filtration") or declaration.get("no_oracle_static_retention")
    if qualified is None or ArtifactRef.model_validate(qualified["oracle_filter"]) != filter_ref:
        raise ValueError("The baseline filter is not the source's exact sealed qualification")
    if context := document.get("no_oracle_source"):
        source = NoOracleSourceContext.model_validate(context)
        if source.source_id != sample.source_id or source.current_input.model_dump(mode="json") != current_input:
            raise ValueError("The static qualification belongs to another source or actor input")
        if document["no_oracle_executability_policy"] != source.policy.model_dump(mode="json"):
            raise ValueError("The static qualification changed its source policy")
    elif document["input_cohort_sha256"] != qualified["original_cohort"]["sha256"] or (
        document["input_rows"] != qualified["original_count"]
        or document["version"] != qualified["oracle_filter_version"]
    ):
        raise ValueError("The oracle qualification differs from its declared original population")
    observations = []
    for task in sample.selected:
        raw = document["tasks"][task.task_id]
        if task.task_sha256 not in {raw["task_sha256"], raw.get("source_task_sha256")}:
            raise ValueError(f"The sealed qualification binds another TaskSpec: {task.task_id}")
        if raw["outcome"] == "static_retained":
            entry = StaticRetainedTaskReceipt.model_validate(raw)
            outcome = {"retained": True}
        elif raw["outcome"] == "mechanical":
            entry = MechanicalOracleTaskReceipt.model_validate(raw)
            if entry.has_oracle:
                raise ValueError("A mechanical receipt does not prove the original oracle/noop outcomes")
            outcome = {"retained": entry.passed}
        else:
            entry = OracleTaskReceipt.model_validate(raw)
            if not entry.passed or not entry.has_oracle or entry.negative_control is None:
                raise ValueError("The sampled oracle requires its passed original oracle and physical noop baseline")
            passing = [
                trial
                for trial in entry.trials
                if (
                    entry.native_success_policy.passes(trial, entry.harbor_task_checksum)
                    if entry.native_success_policy
                    else trial.passed(entry.harbor_task_checksum)
                )
            ]
            negative = entry.negative_control
            if not passing or not negative.conclusive or not negative.trial.graded:
                raise ValueError("The baseline requires actual graded oracle and noop outcomes")
            outcome = {
                "oracle": passing[-1].result["verifier_result"]["rewards"],
                "noop": negative.trial.result["verifier_result"]["rewards"],
            }
        observations.append(
            TaskProbe(
                task_id=task.task_id,
                state="passed",
                outcome=outcome,
                observations={"qualification": raw["outcome"], "task_sha256": raw["task_sha256"]},
            )
        )
    return DefinitionProbe(
        source_id=sample.source_id,
        definition=definition,
        sample=sample_ref,
        tasks=tuple(observations),
        elapsed_seconds=0,
        execution="sealed-evidence",
        baseline_evidence=(filter_ref,),
    )


def baseline_from_complete_static_audit(
    sample: DeterministicSample,
    sample_ref: ArtifactRef,
    definition: FrozenDefinition,
    audit_ref: ArtifactRef,
    audit: dict,
    current_input: dict,
) -> DefinitionProbe:
    """A complete zero-blocker census proves the old outcome for every selected ID."""
    if (
        audit["source_id"] != sample.source_id
        or audit["input"] != current_input
        or audit["tasks"] != sample.population
        or audit["oracle_tasks"] != 0
        or audit["unique_static_blocked_tasks"] != 0
    ):
        raise ValueError("Aggregate static evidence cannot supply this task-specific baseline")
    return DefinitionProbe(
        source_id=sample.source_id,
        definition=definition,
        sample=sample_ref,
        tasks=tuple(
            TaskProbe(task_id=task.task_id, state="passed", outcome={"retained": True}) for task in sample.selected
        ),
        elapsed_seconds=0,
        execution="sealed-evidence",
        baseline_evidence=(audit_ref,),
    )
