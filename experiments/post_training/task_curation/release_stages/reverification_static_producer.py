# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Derive an omitted static route from its sealed ingest producer, without rewriting it."""

import ast
import hashlib
import tarfile
import tempfile
from pathlib import Path
from typing import Literal

from finestore.rl.curation import NoOracleStaticRetentionEvidence
from pydantic import BaseModel, ConfigDict, Field
from taskcompendium.models import DockerBuildExecution
from taskcompendium.pipeline.static_retention import NoOracleSourceContext

from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig
from experiments.post_training.task_curation.ingest_stages.receipts import IngestStage, StageReceipt
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification_evidence import stage_verified
from experiments.post_training.task_curation.release_stages.reverification_plan import SourceReverification
from experiments.post_training.task_curation.remediation_binding import StaticRetentionBinding

PRODUCER_MODULE = "experiments/post_training/task_curation/ingest_stages/publication.py"
MAX_PRODUCER_BYTES = 512 * 1024


class DerivedStaticRoute(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-static-route-derived-from-ingest-v1"] = "atlas-static-route-derived-from-ingest-v1"
    stage: ArtifactRef
    admission: ArtifactRef
    producer_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    producer_tree_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    producer_code: ArtifactRef
    producer_module_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    derivation: Literal["sealed declare stage -> admission static binding -> archived explicit producer argument"] = (
        "sealed declare stage -> admission static binding -> archived explicit producer argument"
    )


def declared_producer_mode(text: str) -> DockerBuildExecution:
    """Require one unshadowed collector call with the producer's explicit enum argument."""
    tree = ast.parse(text)
    expected = {
        ("taskcompendium.models", "DockerBuildExecution"),
        ("experiments.post_training.task_curation.static_retention", "collect_static_retention"),
    }
    imports = {
        (node.module, alias.name)
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.asname in (None, alias.name)
    }
    functions = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "static_retention_binding"
    ]
    if not expected <= imports or len(functions) != 1:
        raise ValueError("Producer does not bind the maintained static collector and enum")
    function = functions[0]
    reserved = {"DockerBuildExecution", "collect_static_retention"}
    if any(
        (isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and node.name in reserved)
        or (isinstance(node, ast.arg) and node.arg in reserved)
        for node in ast.walk(tree)
    ):
        raise ValueError("Producer shadows its static route contract")
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(
            (alias.asname or alias.name) in reserved and (node.module, alias.name) not in expected
            for alias in node.names
        ):
            raise ValueError("Producer shadows its static route imports")
    if any(
        isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Store)
        and node.id in {"DockerBuildExecution", "collect_static_retention"}
        for node in ast.walk(tree)
    ):
        raise ValueError("Producer shadows its static route contract")
    calls = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "collect_static_retention"
    ]
    values = [keyword.value for call in calls for keyword in call.keywords if keyword.arg == "docker_build"]
    if len(calls) != 1 or len(values) != 1:
        raise ValueError("Producer has no unique explicit static route")
    value = values[0]
    if (
        not isinstance(value, ast.Attribute)
        or not isinstance(value.value, ast.Name)
        or value.value.id != "DockerBuildExecution"
    ):
        raise ValueError("Producer route is not an explicit DockerBuildExecution member")
    try:
        return DockerBuildExecution[value.attr]
    except KeyError as error:
        raise ValueError("Producer names an unknown static route") from error


def archived_producer(reference: ArtifactRef) -> bytes:
    """Read one bounded producer module from the digest-verified immutable archive."""
    with tempfile.TemporaryDirectory(prefix="static-producer-") as temporary:
        path = stage_verified(reference, Path(temporary) / "producer.tar.gz")
        with tarfile.open(path, "r:*") as archive:
            member = archive.getmember(PRODUCER_MODULE)
            if not member.isfile() or member.size > MAX_PRODUCER_BYTES:
                raise ValueError("Static producer is not a bounded ordinary source file")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError("Archived static producer has no source bytes")
            with stream:
                return stream.read()


def derived_static_summary(source: SourceReverification, proof: DerivedStaticRoute) -> dict:
    """Verify producer attestation and the complete admission binding before deriving its route."""
    old = source.old_definition
    if (proof.producer_revision, proof.producer_tree_sha, proof.producer_code) != (old.revision, old.tree_sha, old.code):
        raise ValueError("Derived route differs from the archived producer definition")
    if source.current_input != source.declaration.get("actor_census_input"):
        raise ValueError("Derived route differs from the source's current census input")
    return admission_static_summary(source.declaration, proof)


def admission_static_summary(declaration: dict, proof: DerivedStaticRoute) -> dict:
    """Verify a sealed admission's explicit producer route for its complete static binding."""
    stage = StageReceipt.model_validate(read_ref(proof.stage))
    if (
        stage.inputs.stage is not IngestStage.DECLARE
        or stage.inputs.source_id != declaration["id"]
        or stage.inputs.source_revision != proof.producer_revision
        or stage.outputs.get("admission") != proof.admission
    ):
        raise ValueError("Derived route belongs to another producer stage or admission")
    admission = read_ref(proof.admission)
    policy = IngestConfig.model_validate(admission["policy"])
    if (
        admission["source_id"] != declaration["id"]
        or policy.source_id != declaration["id"]
        or policy.digest() != stage.inputs.config_sha256
    ):
        raise ValueError("Derived route admission belongs to another source or ingest policy")
    binding = StaticRetentionBinding.model_validate(admission["retained"]["static_retention"])
    current = NoOracleStaticRetentionEvidence.model_validate(declaration.get("no_oracle_static_retention"))
    if binding.evidence != current:
        raise ValueError("Derived route differs from the complete current static binding")
    text = archived_producer(proof.producer_code)
    if hashlib.sha256(text).hexdigest() != proof.producer_module_sha256:
        raise ValueError("Derived route producer module bytes changed")
    mode = declared_producer_mode(text.decode())
    context = NoOracleSourceContext(
        source_id=current.source_id,
        source_release=current.source_release,
        input_cohort_sha256=current.retained_cohort.sha256,
        current_input=current.current_input,
        intended_use=current.intended_use,
        policy=binding.policy,
    )
    return {
        "source": context.model_dump(mode="json"),
        "oracle_filter_sha256": current.oracle_filter.sha256,
        "static_retained_count": current.static_retained_count,
        "docker_build_execution": mode.value,
    }


def derive_static_route(source: SourceReverification, stage_ref: ArtifactRef) -> DerivedStaticRoute:
    """Construct an openly derived record and validate every original binding before sealing."""
    stage = StageReceipt.model_validate(read_ref(stage_ref))
    text = archived_producer(source.old_definition.code)
    proof = DerivedStaticRoute(
        stage=stage_ref,
        admission=stage.outputs["admission"],
        producer_revision=stage.inputs.source_revision,
        producer_tree_sha=source.old_definition.tree_sha,
        producer_code=source.old_definition.code,
        producer_module_sha256=hashlib.sha256(text).hexdigest(),
    )
    derived_static_summary(source, proof)
    return proof
