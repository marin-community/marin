# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""``atlas-release``: the single entry point that builds an Atlas release (R40 gate).

One command drives the whole release graph (DESIGN.md §1):

    atlas-release --version <release-id> --plan <release-plan.json> <mode>

In-region runs (an Iris bundle is a copied workspace, not a git checkout) pass
``--source-revision <landed-sha>``: the entry point validates it against the plan and
against the bundled landing log, and every helper that would read the checkout's HEAD
uses it instead.

Modes:

- ``release``    — derive the release plan from the reviewed config and authoritative
                   state (``--dry-run`` prints the derived summary, the lowered graph
                   and the preflight results; otherwise the derivation seals the plan
                   under the release prefix and submits the in-region root job through
                   the ``submit`` mode's auto-resuming run).
- ``plan``      — resolve the plan, lower the graph and print every node; I/O-free.
- ``preflight`` — per-stage type-check + small-slice run on real inputs; seals a
                  receipt per stage under the release prefix. Stages whose real
                  write-mode upstream receipts do not exist yet are reported as
                  blocked (with the reason) instead of failing.
- ``run``       — the one idempotent verb: the guard refuses anything not landed on
                  ``atlas-env-audit`` or carrying release literals, every stage gates
                  on its fresh preflight receipt, then the lazy graph builds the
                  release (cluster stages through ``marin.execution.remote``).
                  Sealed steps skip by fingerprint, missing steps build, failed
                  steps re-run — a rerun after an interruption is this same
                  command at the same version.
- ``status``    — per-node artifact and preflight state.

Nothing outside the repository is read or executed; the plan document (or the
release config the plan stage derives from) is the only release configuration, and
release-identifying values never appear in stage source (``guard.py`` enforces it).
"""

import argparse
import hashlib
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from huggingface_hub import get_token
from iris.cli.connect import connect_controller
from iris.client.client import IrisClient
from iris.cluster.types import Entrypoint, EnvironmentSpec, ResourceSpec
from iris.rpc import job_pb2
from marin.execution.lazy import StepContext, lower
from marin.execution.lazy import run as run_handles
from marin.execution.step_runner import StepRunner
from rigging.filesystem.cluster_config import marin_prefix
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.step_status import read_step_status
from rigging.filesystem.storage_path import StoragePath
from rigging.timing import Duration
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.atlas_deployment import ATLAS_SERVICE
from experiments.post_training.task_curation.registry import read_registry_document
from experiments.post_training.task_curation.release_stages import (
    alerts as alerts_module,
)
from experiments.post_training.task_curation.release_stages import (
    census_route_correction,
    cpu_embedding,
    embedding_execution,
    exact_identity,
    guard,
    identity_backend_compose,
    identity_overlap_refresh,
    policy_recut,
    preflight_slices,
    publication_census,
    published_release,
)
from experiments.post_training.task_curation.release_stages import preflight as preflight_module
from experiments.post_training.task_curation.release_stages.atlas_drift import (
    DriftDecision,
    DriftReport,
    apply_demotions,
)
from experiments.post_training.task_curation.release_stages.build_gate import (
    BUILD_EVIDENCE_SHA256_ENV,
    BUILD_EVIDENCE_URI_ENV,
    build_gate,
)
from experiments.post_training.task_curation.release_stages.build_route_deferrals import build_route_deferral_decisions
from experiments.post_training.task_curation.release_stages.fingerprint_index import (
    FROZEN_REGISTRY_INDEX_BUNDLE_NAME,
    REGISTRY_INDEX_RELPATH,
)
from experiments.post_training.task_curation.release_stages.frozen_build import BuildExecutionScope
from experiments.post_training.task_curation.release_stages.graph import (
    ADC_SECRET_NAME,
    REPO_ROOT,
    STAGE_CHILD_ENV_KEYS,
    PreflightPolicy,
    ReleaseGraph,
    ReleasePlan,
    graph_nodes,
    load_plan,
    materialize_job_credentials,
    release_graph,
    typed_inputs,
)
from experiments.post_training.task_curation.release_stages.guard import (
    assert_submission_allowed,
    attested_revision,
    repo_head,
)
from experiments.post_training.task_curation.release_stages.lifecycle_inventory import lifecycle_inventory
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref, seal_json
from experiments.post_training.task_curation.release_stages.paced_query import RetryControl, open_paced_query
from experiments.post_training.task_curation.release_stages.plan_derivation import (
    derive_release_plan,
    seal_derivation,
)
from experiments.post_training.task_curation.release_stages.preflight_slices import SliceSelection
from experiments.post_training.task_curation.release_stages.preflight_slices import (
    ensure_preflight as ensure_node_preflight,
)
from experiments.post_training.task_curation.release_stages.refresh_inclusions import standing_refresh_rules
from experiments.post_training.task_curation.release_stages.release_config import load_release_config
from experiments.post_training.task_curation.release_stages.sizing import gpu_embedding_sizing
from experiments.post_training.task_curation.source_status import metadata_rows, pending_rows
from experiments.post_training.task_curation.sources import all_sources


def merged_drift_demotions(checks: DriftReport) -> dict[str, DriftDecision]:
    """The ruled build-route deferrals merged over the measured drift decisions.

    Every demotions consumer in this entry point — derive, run and submit —
    must see one identical set: the plan seals and re-checks the same merged
    decisions, so a site that forgets the merge refuses a plan the others
    accepted. A measured drift decision wins a collision with a ruled
    deferral: the measurement is evidence, the ruling is its absence.
    """
    return {**build_route_deferral_decisions(), **checks.demotions()}


def _plan_document(args) -> ReleasePlan:
    if getattr(args, "plan", None) is None or getattr(args, "version", None) is None:
        raise ValueError("this mode requires --version and --plan")
    plan = load_plan(args.plan)
    if args.version is not None and plan.release_id != args.version:
        raise ValueError(f"the plan binds release {plan.release_id!r}, not {args.version!r}")
    return plan


def _attest_revision(args, plan: ReleasePlan) -> None:
    """Validate and export the submitter-attested revision for the in-region bundle mode.

    The bundle is a copied workspace without git: the containment (the plan tip
    contains the plan's pinned revision) is the submitter's pre-submission
    verification, and the guard verifies the attested revision is landed through the
    bundled landing log. Where git is available (the local orchestration), the
    containment is verified here as well.
    """
    if getattr(args, "source_revision", None) is None:
        return
    revision = args.source_revision
    in_bundle = (
        not subprocess.run(
            ["git", "rev-parse", "--git-dir"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        == 0
    )
    if plan.source_revision != revision and not in_bundle:
        pinned = subprocess.run(
            ["git", "merge-base", "--is-ancestor", plan.source_revision, revision],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if pinned.returncode != 0:
            raise ValueError(
                f"the attested revision {revision} does not contain the plan's pinned revision {plan.source_revision}"
            )
    os.environ[guard.ATTESTED_REVISION_ENV] = revision


def _selected_nodes(graph: ReleaseGraph, stages: list[str] | None) -> list[str]:
    if not stages:
        return sorted(graph.stages)
    unknown = [stage for stage in stages if stage not in graph.stages]
    if unknown:
        raise ValueError(f"unknown graph nodes: {unknown}; known: {sorted(graph.stages)}")
    return stages


def _block_reason(node: str) -> str:
    reason = preflight_slices.BLOCK_REASONS.get(node)
    if reason is None and "[" in node:
        reason = preflight_slices.BLOCK_REASONS.get(node.split("[", 1)[0])
    return reason or "no slice runner"


def mode_plan(args) -> int:
    """Print the lowered graph; I/O-free (the runner lists the full static schedule)."""
    plan = _plan_document(args)
    graph = release_graph(plan)
    nodes = graph_nodes(graph)
    for node in nodes:
        deps = ", ".join(dep.split("atlas-release-", 1)[-1] for dep in node["deps"]) or "-"
        print(f"NODE {node['name']} deps={deps} fp={node['fingerprint'][:12]}")
    StepRunner().run([lower(graph.plan_handle), lower(graph.terminal)], dry_run=True)
    print(f"PLAN {plan.release_id} {len(nodes)} nodes, dry-run schedule listed; nothing executed")
    return 0


def mode_preflight(args) -> int:
    """Type-check and small-slice every requested stage on real inputs."""
    configure_coreweave_s3()
    plan = _plan_document(args)
    return _run_preflight(plan, source=args.source, max_files=args.max_files, stages=args.stage)


def _run_preflight(
    plan: ReleasePlan,
    *,
    source: str | None,
    max_files: int,
    stages: list[str] | None,
    output_root: str | None = None,
) -> int:
    """The preflight sweep over one plan; shared by the preflight and release modes.

    ``output_root`` relocates the receipt seal (the dry run sweeps into a
    throwaway root so the real release prefix stays virgin).
    """
    graph = release_graph(plan)
    selection = SliceSelection(source=source, max_files=max_files)
    nodes = _selected_nodes(graph, stages)
    blocked: list[str] = []
    failed: list[str] = []
    witnessed: list[str] = []
    for node in sorted(nodes):
        if node not in preflight_slices.RUNNABLE_NODES and preflight_slices._upstream_witness(node, plan) is None:
            if node in preflight_slices.WITNESS_NODES:
                try:
                    receipt = preflight_slices.run_prior_witness(node, plan, selection, output_root=output_root)
                except Exception as error:
                    failed.append(node)
                    print(f"FAIL {node}: {str(error)[:400]}")
                    continue
                evidence = json.dumps(receipt.slice_evidence, sort_keys=True)[:300]
                print(f"WITNESS-OK {node}: {evidence}")
                witnessed.append(node)
                continue
            blocked.append(node)
            print(f"BLOCKED {node}: {_block_reason(node)}")
            continue
        try:
            receipt = ensure_node_preflight(node, plan, selection=selection, output_root=output_root)
        except ValueError as error:
            if str(error).startswith("blocked: "):
                # The slice's real inputs are upstream write-mode receipts: the
                # stage reports blocked until its upstream stages run, exactly
                # like the nodes with no slice at all.
                blocked.append(node)
                print(f"BLOCKED {node}: {str(error)[len('blocked: ') :][:380]}")
                continue
            failed.append(node)
            print(f"FAIL {node}: {str(error)[:400]}")
            continue
        except Exception as error:
            failed.append(node)
            print(f"FAIL {node}: {str(error)[:400]}")
            continue
        evidence = json.dumps(receipt.slice_evidence, sort_keys=True)[:300]
        print(f"OK {node}: {evidence}")
    if failed:
        print(f"PREFLIGHT {plan.release_id}: {len(failed)} failed, {len(blocked)} blocked")
        return 1
    print(
        f"PREFLIGHT {plan.release_id}: {len(nodes) - len(blocked) - len(witnessed)} slices ok,"
        f" {len(witnessed)} prior-witnessed, {len(blocked)} blocked until their upstream stages run"
    )
    return 0


def mode_release(args) -> int:
    """Derive the release plan from the reviewed config and authoritative state.

    ``--dry-run`` derives, prints the derived plan summary, the lowered graph and
    the preflight results, and writes nothing. Without it the derivation seals the
    plan and its receipt write-once under the release prefix and composes the P0
    in-region submitter: the sealed plan travels by storage URI, the bundle ships
    the newest landed tip containing the freeze, and the root job runs the graph
    with its auto-resume semantics.
    """
    configure_coreweave_s3()
    config_path = args.config or Path(__file__).parent / "plans" / f"{args.release}.json"
    config = load_release_config(config_path)
    if config.release_id != args.release:
        raise ValueError(f"the config binds release {config.release_id!r}, not {args.release!r}")
    if args.cluster is not None and args.cluster != config.cluster:
        raise ValueError(f"the config pins cluster {config.cluster!r}, not {args.cluster!r}")

    def query(sql: str, parameters: dict):
        return open_paced_query(ATLAS_SERVICE.service_url, ATLAS_SERVICE.applet_id, RetryControl())(sql, parameters)

    checks = build_gate(config.release_id, config.drift_evidence, REPO_ROOT, receipt_root=None)
    demotions = merged_drift_demotions(checks)
    sources = apply_demotions(all_sources(), demotions)
    lifecycle = lifecycle_inventory(
        {source.info.id: source.declaration.model_dump(mode="json") for source in sources.values()},
        pending_rows(),
        metadata_rows(),
    )
    derived = derive_release_plan(
        config,
        repo_root=REPO_ROOT,
        query=query,
        sources_fn=lambda: sources,
        drift_demotions=demotions,
        lifecycle=lifecycle,
        refresh_rules=standing_refresh_rules(),
    )
    measured = derived.receipt["measured"]
    print(
        f"DERIVED {derived.release_id} at freeze {config.freeze_source_revision[:12]}"
        f" artifact_version={derived.receipt['artifact_version']}: sources={measured['declared_source_count']}"
        f" prior_sources={measured['prior_source_count']} targets={len(measured['targets'])}"
        f" population_tasks={measured['expected_population_tasks']} panels={measured['expected_panels']}"
        f" contract_tasks={measured['expected_contract_tasks']}"
    )
    for source_id, count in sorted(measured["population_task_counts"].items()):
        print(f"POPULATION {source_id} tasks={count} evidence={measured['population_evidence_kinds'][source_id]}")
    if not args.dry_run:
        release_root = derived.plan_document["release_root"]
        plan_ref = seal_derivation(release_root, derived)
        print(f"SEALED {plan_ref['uri']} sha256={plan_ref['sha256']}")
        # Compose the P0 submitter: the sealed plan travels by storage URI, the
        # bundle bundles at the newest landed tip containing the freeze, and the
        # root job auto-resumes at the same version.
        submission = SimpleNamespace(
            version=derived.release_id,
            plan=plan_ref["uri"],
            cluster=config.cluster,
            stage=[],
            job_name=args.job_name,
        )
        return _submit_root(submission)
    plan = ReleasePlan.model_validate(derived.plan_document)
    plan.validate_shape()
    for node in graph_nodes(release_graph(plan)):
        deps = ", ".join(dep.split("atlas-release-", 1)[-1] for dep in node["deps"]) or "-"
        print(f"NODE {node['name']} deps={deps} fp={node['fingerprint'][:12]}")
    print(f"RELEASE {plan.release_id}: plan derived from state; {len(plan.populations)} populations pinned")
    # The dry-run sweep seals into a throwaway root: the real release prefix stays
    # virgin so the run's own preflight receipts seal write-once there.
    with tempfile.TemporaryDirectory(prefix="atlas-release-dryrun-") as scratch:
        dry_plan = plan.model_copy(update={"slice_output_root": scratch})
        return _run_preflight(
            dry_plan,
            source=args.source,
            max_files=args.max_files,
            stages=None,
            output_root=scratch,
        )


def mode_run(args) -> int:
    """The one verb: guard, per-stage preflight gate, then the idempotent graph.

    Sealed steps skip by fingerprint, missing steps build, failed steps re-run.
    The regional bundle builds through the prepublication data audit; a landed
    workstation checkout continues the same graph through publication.
    """
    configure_coreweave_s3()
    plan = _plan_document(args)
    _attest_revision(args, plan)
    assert_submission_allowed(REPO_ROOT)
    checks = build_gate(
        plan.release_id,
        plan.drift_evidence,
        REPO_ROOT,
        receipt_root=plan.release_root,
        scope=BuildExecutionScope(
            plan_uri=str(StoragePath(plan.release_root) / "release-plan.json"), data_revision=plan.source_revision
        ),
    )
    if merged_drift_demotions(checks) != plan.drift_demotions:
        raise ValueError("Admission drift decisions changed; derive a fresh plan before building")
    selection = SliceSelection(source=args.source, max_files=args.max_files)
    policy = PreflightPolicy(ensure=lambda node: ensure_node_preflight(node, plan, selection=selection))
    graph = release_graph(plan, preflight=policy)
    stages = _selected_nodes(graph, args.stage)
    handles: list = [graph.plan_handle]
    regional = attested_revision() is not None
    if args.stage:
        handles += [graph.stages[node] for node in stages]
    else:
        # Packaging requires git provenance, Docker and a browser on the
        # workstation. Keep the regional bundle on the data side of that boundary.
        handles.append(graph.stages["strict_audit_before"] if regional else graph.terminal)
        # The main-source sync and grader-drift are plan-gated leaves outside the
        # terminal's edges: a plan that opts in runs them on every build; other
        # plans never touch them.
        if plan.main_source_sync is not None:
            handles.append(graph.stages["main_source_sync"])
        if plan.grader_drift_reference is not None:
            handles.append(graph.stages["main_grader_drift"])
    run_handles(*handles, force_run_failed=True, max_concurrent=args.max_concurrent)
    print(f"RUN {plan.release_id}: {len(handles) - 1} terminal handle(s) built")
    if regional and not args.stage:
        print(
            f"REGIONAL_DATA_READY {plan.release_id}: strict_audit_before completed;"
            " continue with the same plan and artifact prefix from a clean landed"
            " workstation checkout using `atlas-release --version <release-id> --plan <plan> run`"
        )
    return 0


def _prepare_census_route_correction(args) -> int:
    """Freeze correction inputs from the approved plan and sealed qualification receipts."""
    from experiments.post_training.task_curation.release_stages.reverification_jobs import (  # noqa: PLC0415
        require_clean_landed_checkout,
    )

    _plan_document(args)
    require_clean_landed_checkout()
    if not args.source or not args.cluster or not args.output_root or args.output_ref is None:
        raise ValueError("Route correction requires sources, cluster, output root and output reference")
    controls = {
        key: ArtifactRef.model_validate(value)
        for key, value in (json.loads(args.controls.read_text()) if args.controls is not None else {}).items()
    }
    execution = census_route_correction.prepare_correction(
        policy_recut.reference_at(args.plan),
        tuple(args.source),
        controls,
        repo=REPO_ROOT,
        cluster=args.cluster,
        root=args.output_root,
    )
    payload = execution.model_dump(mode="json")
    reference = seal_json(
        str(StoragePath(execution.artifact_root) / "inputs" / f"{canonical_sha256(payload)}.json"), payload
    )
    args.output_ref.write_text(reference.model_dump_json() + "\n")
    print(reference.model_dump_json())
    return 0


def _submit_census_route_correction(args, execution, reference) -> int:
    """Verify route provenance before queuing the registered regional correction."""
    from experiments.post_training.task_curation.release_stages.reverification_jobs import (  # noqa: PLC0415
        WorkerSubmission,
        require_clean_landed_checkout,
        submit_worker,
    )

    if not args.job_name or args.cluster != execution.cluster:
        raise ValueError("Route correction requires the registered name and exact region")
    if require_clean_landed_checkout() != execution.producer_revision:
        raise ValueError("Route correction submitter differs from its frozen producer")
    census_route_correction.verify_submission_routes(execution, REPO_ROOT)
    job = submit_worker(
        execution,
        WorkerSubmission(
            name=args.job_name,
            resources=ResourceSpec(cpu=8, memory="32GiB", disk="200GiB"),
            secrets=(),
            references={"route-correction-inputs.ref.json": reference},
            command=(
                "uv",
                "run",
                "--frozen",
                "atlas-release",
                "--version",
                args.version,
                "--plan",
                execution.plan.uri,
                "census-route-correction",
                "--action",
                "run",
                "--inputs",
                "route-correction-inputs.ref.json",
            ),
        ),
    )
    print("SUBMITTED_ROUTE_CORRECTION " + job)
    return 0


def mode_census_route_correction(args) -> int:
    """Dispatch source-scoped preparation, submission, or regional correction."""
    configure_coreweave_s3()
    if args.action == "prepare":
        return _prepare_census_route_correction(args)
    if args.inputs is None:
        raise ValueError("Route correction submission and execution require sealed inputs")
    reference = ArtifactRef.model_validate_json(args.inputs.read_text())
    execution = census_route_correction.RouteCorrectionInputs.model_validate(read_ref(reference))
    if args.plan != execution.plan.uri or args.version != read_ref(execution.plan)["release_id"]:
        raise ValueError("Route correction CLI differs from its frozen release")
    if args.action == "run":
        if guard.attested_revision() != execution.producer_revision:
            raise ValueError("Route correction worker differs from the frozen producer")
        result = census_route_correction.run_correction(execution, reference)
        print("SEALED_ROUTE_CORRECTION " + result.model_dump_json())
        return 0
    return _submit_census_route_correction(args, execution, reference)


def mode_identity_overlap_refresh(args) -> int:
    """Plan, submit, or execute a registered exact-pair regional measurement."""
    # This module owns the submission environment; the shared worker helper imports
    # it, so defer that import until the CLI dispatch has completed initialization.
    from experiments.post_training.task_curation.release_stages.reverification_jobs import (  # noqa: PLC0415
        WorkerSubmission,
        require_clean_landed_checkout,
        submit_worker,
    )

    configure_coreweave_s3()
    if args.action == "prepare":
        plan = _plan_document(args)
        revision = require_clean_landed_checkout()
        config = preflight_slices.graph_stage_config(plan, "identity_review_binding")
        inputs = typed_inputs(identity_backend_compose.IdentityBackendComposeInputs, config)
        scope = identity_backend_compose.required_overlap_scope(inputs)
        if args.pair_count is None or len(scope.pairs) != args.pair_count or not scope.pairs:
            raise ValueError("Prepared pair scope differs from the registered pair count")
        if not args.cluster or args.output_ref is None:
            raise ValueError("Preparation requires --cluster and --output-ref")
        tree = subprocess.check_output(["git", "rev-parse", f"{revision}^{{tree}}"], cwd=REPO_ROOT, text=True).strip()
        execution = identity_overlap_refresh.IdentityOverlapInputs(
            scope=scope,
            producer_revision=revision,
            producer_tree_sha=tree,
            cluster=args.cluster,
            artifact_root=identity_overlap_refresh.refresh_root(inputs.output_root),
            expected_pairs=args.pair_count,
        )
        digest = hashlib.sha256(
            (json.dumps(execution.model_dump(mode="json"), indent=2, sort_keys=True) + "\n").encode()
        ).hexdigest()
        reference = seal_json(
            str(StoragePath(execution.artifact_root) / "inputs" / f"{digest}.json"), execution.model_dump(mode="json")
        )
        args.output_ref.write_text(reference.model_dump_json() + "\n")
        print(
            json.dumps(
                {
                    "inputs": reference.model_dump(mode="json"),
                    "pairs": len(scope.pairs),
                    "sources": len(scope.fingerprints),
                    "population_tasks": sum(fp.task_count for fp in scope.fingerprints.values()),
                }
            )
        )
        return 0
    if args.inputs is None:
        raise ValueError("Refresh submission and execution require --inputs")
    reference = ArtifactRef.model_validate_json(args.inputs.read_text())
    execution = identity_overlap_refresh.IdentityOverlapInputs.model_validate(read_ref(reference))
    if args.version != execution.scope.release_id or args.plan != execution.scope.plan.uri:
        raise ValueError("Refresh CLI selection differs from its frozen release scope")
    if args.action == "run":
        logging.basicConfig(level=logging.INFO)
        result = identity_overlap_refresh.run_refresh(reference, repo_root=REPO_ROOT)
        print("MEASURED_IDENTITY_PAIRS " + result.model_dump_json())
        return 0
    if not args.job_name or args.cluster != execution.cluster:
        raise ValueError("Submission requires the registered job name and exact cluster")
    if require_clean_landed_checkout() != execution.producer_revision:
        raise ValueError("Submission checkout differs from the sealed refresh producer")
    job = submit_worker(
        execution,
        WorkerSubmission(
            name=args.job_name,
            resources=ResourceSpec(cpu=8, memory="64GiB", disk="200GiB"),
            secrets=(),
            references={"identity-overlap-inputs.ref.json": reference},
            command=(
                "uv",
                "run",
                "--frozen",
                "atlas-release",
                "--version",
                execution.scope.release_id,
                "--plan",
                execution.scope.plan.uri,
                "identity-overlap-refresh",
                "--action",
                "run",
                "--inputs",
                "identity-overlap-inputs.ref.json",
            ),
        ),
    )
    print("SUBMITTED_IDENTITY_PAIRS " + job)
    return 0


def _prepare_exact_identity(args) -> int:
    """Freeze the two population fingerprints from the selected release's registry."""
    from experiments.post_training.task_curation.release_stages.reverification_jobs import (  # noqa: PLC0415
        require_clean_landed_checkout,
    )

    if not args.output_ref or not args.cluster or len(set(args.source)) != 2:
        raise ValueError("Exact identity preparation requires two sources, cluster and output reference")
    plan = _plan_document(args)
    index = identity_backend_compose.read_bundled_registry_index(
        plan.pins.registry_index, source_revision=plan.source_revision
    )
    records = identity_backend_compose.read_target_records(index, tuple(args.source), read_registry_document)
    inputs = exact_identity.ExactIdentityInputs(
        plan=ArtifactRef(uri=args.plan, sha256=hashlib.sha256(StoragePath(args.plan).read_bytes()).hexdigest()),
        release_id=plan.release_id,
        source_revision=plan.source_revision,
        fingerprints=records.fingerprints,
        producer_revision=require_clean_landed_checkout(),
        cluster=args.cluster,
        artifact_root=str(StoragePath(plan.release_root) / "exact-identity"),
    )
    document = inputs.model_dump(mode="json")
    reference = seal_json(
        str(StoragePath(inputs.artifact_root) / "inputs" / f"{canonical_sha256(document)}.json"), document
    )
    args.output_ref.write_text(reference.model_dump_json() + "\n")
    print("PREPARED_EXACT_IDENTITY " + reference.model_dump_json())
    return 0


def _submit_exact_identity(args, inputs: exact_identity.ExactIdentityInputs, reference: ArtifactRef) -> int:
    """Submit only the sealed census and the registered regional worker profile."""
    from experiments.post_training.task_curation.release_stages.reverification_jobs import (  # noqa: PLC0415
        WorkerSubmission,
        require_clean_landed_checkout,
        submit_worker,
    )

    if (
        not args.job_name
        or args.cluster != inputs.cluster
        or require_clean_landed_checkout() != inputs.producer_revision
    ):
        raise ValueError("Exact identity submission requires its registered name, cluster and producer")
    job = submit_worker(
        inputs,
        WorkerSubmission(
            name=args.job_name,
            resources=ResourceSpec(cpu=8, memory="32GiB", disk="200GiB"),
            secrets=(),
            references={"exact-identity-inputs.ref.json": reference},
            command=(
                "uv",
                "run",
                "--frozen",
                "--no-sync",
                "atlas-release",
                "--version",
                inputs.release_id,
                "--plan",
                inputs.plan.uri,
                "identity-exact",
                "--action",
                "run",
                "--inputs",
                "exact-identity-inputs.ref.json",
            ),
        ),
    )
    print("SUBMITTED_EXACT_IDENTITY " + job)
    return 0


def mode_identity_exact(args) -> int:
    """Dispatch the maintained full-population MCQA identity census."""
    configure_coreweave_s3()
    if args.action == "prepare":
        return _prepare_exact_identity(args)
    if args.inputs is None:
        raise ValueError("Exact identity requires its input reference")
    reference = ArtifactRef.model_validate_json(args.inputs.read_text())
    inputs = exact_identity.ExactIdentityInputs.model_validate(read_ref(reference))
    if (args.version, args.plan) != (inputs.release_id, inputs.plan.uri):
        raise ValueError("Exact identity CLI differs from its frozen cut")
    if args.action == "run":
        logging.basicConfig(level=logging.INFO, force=True)
        print("MEASURED_EXACT_IDENTITY " + exact_identity.run_exact(reference, repo_root=REPO_ROOT).model_dump_json())
        return 0
    return _submit_exact_identity(args, inputs, reference)


def mode_metadata_continuation(args) -> int:
    """Derive a new immutable metadata cut from measured source routes and explicit rulings."""
    from experiments.post_training.task_curation.release_stages.metadata_continuation import (  # noqa: PLC0415
        MetadataContinuation,
        verified,
    )
    from experiments.post_training.task_curation.release_stages.plan_derivation import (  # noqa: PLC0415 — avoids pipeline module cycles
        _freeze_artifact_version,
    )
    from experiments.post_training.task_curation.release_stages.reverification_jobs import (  # noqa: PLC0415 — avoids pipeline module cycles
        require_clean_landed_checkout,
    )

    configure_coreweave_s3()
    parent = _plan_document(args)
    revision = require_clean_landed_checkout()
    version = _freeze_artifact_version(REPO_ROOT, revision)
    manifest = MetadataContinuation.model_validate_json(args.inputs.read_text())
    if manifest.base_plan != policy_recut.reference_at(args.plan):
        raise ValueError("Continuation CLI differs from its exact base plan")
    root = str(StoragePath(parent.region_prefix) / "preview-release" / f"{parent.release_id}-{version}")
    reference = seal_json(str(StoragePath(root) / "metadata-continuation.json"), manifest.model_dump(mode="json"))
    verified(reference)
    cut = policy_recut.PolicyRecut.model_validate(read_ref(parent.policy_recut))
    if cut.continuation is not None:
        raise ValueError("Nested metadata continuation is not supported")
    cut = cut.model_copy(update={"artifact_version": version, "continuation": reference})
    policy = seal_json(str(StoragePath(root) / "policy-recut" / "decision.json"), cut.model_dump(mode="json"))
    document = policy_recut.derive_document(policy)
    derived = ReleasePlan.model_validate(document)
    derived.validate_shape()
    result = seal_json(str(StoragePath(root) / "release-plan.json"), document)
    args.output_ref.write_text(result.model_dump_json() + "\n")
    print(
        "DERIVED_METADATA_CONTINUATION "
        + json.dumps(
            {
                "plan": result.model_dump(mode="json"),
                "manifest": reference.model_dump(mode="json"),
                "catalog_load_id": derived.catalog_target_load_id,
                "curriculum_load_id": derived.curriculum_target_load_id,
                "snapshot_id": derived.snapshot_id,
                "tasks": derived.expected_population_tasks,
                "sources": derived.expected_source_count,
                "sql_writes": 0,
                "submitted": False,
            }
        )
    )
    return 0


def mode_policy_recut(args) -> int:
    """Derive and seal a policy-only publication; never submit or select a load."""
    from experiments.post_training.task_curation.release_stages.frozen_build import measure_frozen  # noqa: PLC0415
    from experiments.post_training.task_curation.release_stages.manifest import seal_json  # noqa: PLC0415
    from experiments.post_training.task_curation.release_stages.plan_derivation import (  # noqa: PLC0415
        _freeze_artifact_version,
    )
    from experiments.post_training.task_curation.release_stages.reverification_jobs import (  # noqa: PLC0415
        require_clean_landed_checkout,
    )

    configure_coreweave_s3()
    parent = _plan_document(args)
    revision = require_clean_landed_checkout()
    version = _freeze_artifact_version(REPO_ROOT, revision)
    decision = policy_recut.DuplicateDecision.model_validate_json(args.decision.read_text())
    raw_parent = policy_recut.reference_at(args.plan)
    parent_document = read_ref(raw_parent)
    root = str(StoragePath(parent.region_prefix) / "preview-release" / f"{parent.release_id}-{version}")
    assessment = measure_frozen(
        BuildExecutionScope(plan_uri=args.plan, data_revision=parent.source_revision),
        parent.release_id,
        parent.drift_evidence,
        REPO_ROOT,
    )
    if assessment["blocked"]:
        raise ValueError("Frozen parent admission is blocked; a policy re-cut cannot route around it")
    frozen = seal_json(
        str(StoragePath(root) / "policy-recut" / "frozen-catalog.json"), assessment["frozen_declarations"]
    )
    query = open_paced_query(parent.service.service_url, parent.service.applet_id, RetryControl())
    panels = query(
        "SELECT source_id FROM atlas_review_current WHERE load_id=:load ORDER BY source_id",
        {"load": parent.prior.load_id},
    )["rows"]
    data = {
        node: policy_recut.graph_reference(parent_document, node)
        for node in ("backend_validation", "contract_census", "corpus_assembly")
    }
    census_graph = policy_recut.graph_proof(
        policy_recut.graph_reference(parent_document, "census"), "census", parent.release_id
    )
    cut = policy_recut.PolicyRecut(
        parent=raw_parent,
        decision=decision,
        artifact_version=version,
        parent_declarations=policy_recut.reference_at(
            str(StoragePath(parent.release_root) / "declarations" / "declarations.json")
        ),
        parent_census=ArtifactRef.model_validate(census_graph["receipt"]),
        frozen_catalog=frozen,
        registry_index=policy_recut.stage_registry(parent_document, str(StoragePath(root) / "policy-recut"), REPO_ROOT),
        data_graph=data,
        prior_panel_source_ids=tuple(row["source_id"] for row in panels),
    )
    cut_ref = seal_json(str(StoragePath(root) / "policy-recut" / "decision.json"), cut.model_dump(mode="json"))
    document = policy_recut.derive_document(cut_ref)
    derived = ReleasePlan.model_validate(document)
    derived.validate_shape()
    result = seal_json(str(StoragePath(root) / "release-plan.json"), document)
    args.output_ref.write_text(result.model_dump_json() + "\n")
    print(
        "DERIVED_POLICY_RECUT "
        + json.dumps(
            {
                "plan": result.model_dump(mode="json"),
                "decision": cut_ref.model_dump(mode="json"),
                "tasks": derived.expected_population_tasks,
                "sources": derived.expected_source_count,
                "sql_writes": 0,
                "submitted": False,
            }
        )
    )
    return 0


def _prepare_cpu_embedding(args) -> int:
    from experiments.post_training.task_curation.release_stages.reverification_jobs import (  # noqa: PLC0415 - CLI environment cycle
        require_clean_landed_checkout,
    )

    if args.output_ref is None:
        raise ValueError("CPU preparation requires --output-ref")
    require_clean_landed_checkout()
    original = ArtifactRef.model_validate_json(args.inputs.read_text())
    inputs = embedding_execution.EmbeddingExecutionInputs.model_validate(read_ref(original))
    if (args.version, args.plan) != (inputs.release_id, inputs.plan.uri):
        raise ValueError("CPU preparation differs from the frozen cut")
    result = cpu_embedding.prepare_plan(original, REPO_ROOT)
    args.output_ref.write_text(result.model_dump_json() + "\n")
    print("PREPARED_CPU_EMBEDDING " + result.model_dump_json())
    return 0


def _cpu_worker_spec(
    plan: cpu_embedding.CpuEmbeddingPlan, reference: ArtifactRef, action: str, index: int | None, name: str
):
    from experiments.post_training.task_curation.release_stages.reverification_jobs import (  # noqa: PLC0415 - CLI environment cycle
        WorkerSubmission,
    )

    original = embedding_execution.EmbeddingExecutionInputs.model_validate(read_ref(plan.inputs))
    command = (
        "uv",
        "run",
        "--frozen",
        "--no-sync",
        "atlas-release",
        "--version",
        original.release_id,
        "--plan",
        original.plan.uri,
        "embedding-cpu",
        "--action",
        action,
        "--inputs",
        "cpu-embedding.ref.json",
    )
    if index is not None:
        command += ("--shard-index", str(index))
    return WorkerSubmission(
        name=name,
        resources=ResourceSpec(
            cpu=64 if action == "run-shard" else 8, memory="256GiB" if action == "run-shard" else "32GiB", disk="200GiB"
        ),
        command=command,
        references={"cpu-embedding.ref.json": reference},
        secrets=(),
        extras=("cpu",) if action == "run-shard" else (),
        max_retries_preemption=3 if action == "run-shard" else 0,
    )


def _submit_cpu_embedding(args, plan: cpu_embedding.CpuEmbeddingPlan, reference: ArtifactRef) -> int:
    from experiments.post_training.task_curation.release_stages.reverification_jobs import (  # noqa: PLC0415
        require_clean_landed_checkout,
        submit_workers,
    )

    if require_clean_landed_checkout() != plan.producer_revision or args.cluster != plan.cluster:
        raise ValueError("CPU submission differs from its sealed producer or cluster")
    if args.action == "submit-shards":
        if not args.job_prefix:
            raise ValueError("CPU shard submission requires the registered job prefix")
        indices = range(cpu_embedding.SHARDS) if args.shard_index is None else (args.shard_index,)
        if any(not 0 <= i < cpu_embedding.SHARDS for i in indices):
            raise ValueError("CPU shard selection is outside the registered range")
        specifications = tuple(
            _cpu_worker_spec(plan, reference, "run-shard", i, f"{args.job_prefix}-s{i:02d}") for i in indices
        )
    else:
        if not args.job_name:
            raise ValueError("CPU worker submission requires its registered job name")
        action = "run-prepare" if args.action == "submit-prepare" else "run-complete"
        specifications = (_cpu_worker_spec(plan, reference, action, None, args.job_name),)
    print("SUBMITTED_CPU_EMBEDDING " + json.dumps(submit_workers(plan, specifications)))
    return 0


def mode_embedding_cpu(args) -> int:
    configure_coreweave_s3()
    if args.inputs is None:
        raise ValueError("CPU continuation requires --inputs")
    if args.action == "prepare":
        return _prepare_cpu_embedding(args)
    reference = ArtifactRef.model_validate_json(args.inputs.read_text())
    plan = cpu_embedding.CpuEmbeddingPlan.model_validate(read_ref(reference))
    inputs = embedding_execution.EmbeddingExecutionInputs.model_validate(read_ref(plan.inputs))
    if (args.version, args.plan) != (inputs.release_id, inputs.plan.uri):
        raise ValueError("CPU CLI differs from its frozen cut")
    logging.basicConfig(level=logging.INFO, force=True)
    if args.action == "run-prepare":
        result = cpu_embedding.prepare_partitions(reference, repo_root=REPO_ROOT)
    elif args.action == "run-shard":
        if args.shard_index is None:
            raise ValueError("CPU execution requires its registered shard index")
        result = cpu_embedding.run_shard(reference, args.shard_index, repo_root=REPO_ROOT)
    elif args.action == "run-complete":
        result = cpu_embedding.complete(reference, repo_root=REPO_ROOT)
    else:
        return _submit_cpu_embedding(args, plan, reference)
    print("MEASURED_CPU_EMBEDDING " + result.model_dump_json())
    return 0


def _prepare_embedding_execution(args, revision: str) -> int:
    plan = _plan_document(args)
    if args.prior_plan is None or args.output_ref is None or not args.cluster:
        raise ValueError("Embedding preparation requires --prior-plan, --output-ref and --cluster")
    raw = StoragePath(args.prior_plan).read_bytes()
    prior = ArtifactRef(uri=args.prior_plan, sha256=hashlib.sha256(raw).hexdigest())
    config = preflight_slices.graph_stage_config(plan, "embedding_execution")
    tree = subprocess.check_output(["git", "rev-parse", f"{revision}^{{tree}}"], cwd=REPO_ROOT, text=True).strip()
    inputs = embedding_execution.prepare_inputs(
        typed_inputs(embedding_execution.ExecutionBindingInputs, config),
        prior,
        revision=revision,
        tree_sha=tree,
        cluster=args.cluster,
    )
    document = inputs.model_dump(mode="json")
    digest = hashlib.sha256((json.dumps(document, indent=2, sort_keys=True) + "\n").encode()).hexdigest()
    reference = seal_json(str(StoragePath(inputs.artifact_root) / "inputs" / f"{digest}.json"), document)
    args.output_ref.write_text(reference.model_dump_json() + "\n")
    print("PREPARED_EMBEDDING_EXECUTION " + reference.model_dump_json())
    return 0


def mode_embedding_execution(args) -> int:
    # Submission helpers import this entrypoint's environment builder.
    from experiments.post_training.task_curation.release_stages.reverification_jobs import (  # noqa: PLC0415
        WorkerSubmission,
        require_clean_landed_checkout,
        submit_worker,
    )

    configure_coreweave_s3()
    if args.action == "prepare":
        return _prepare_embedding_execution(args, require_clean_landed_checkout())
    if args.inputs is None:
        raise ValueError("Embedding execution requires --inputs")
    reference = ArtifactRef.model_validate_json(args.inputs.read_text())
    inputs = embedding_execution.EmbeddingExecutionInputs.model_validate(read_ref(reference))
    if args.version != inputs.release_id or args.plan != inputs.plan.uri:
        raise ValueError("Embedding CLI selection differs from its frozen plan")
    if args.action in ("inventory", "parity"):
        logging.basicConfig(level=logging.INFO, force=True)
        if args.action == "inventory":
            result = embedding_execution.run_inventory(reference, repo_root=REPO_ROOT)
        else:
            if args.parity_driver is None:
                raise ValueError("Parity execution requires its separately attested driver")
            driver_ref = ArtifactRef.model_validate_json(args.parity_driver.read_text())
            result = embedding_execution.run_parity(reference, driver_ref, repo_root=REPO_ROOT)
        print("MEASURED_EMBEDDING_EXECUTION " + result.model_dump_json(), flush=True)
        return 0
    revision = require_clean_landed_checkout()
    if args.action != "submit-parity" and revision != inputs.producer_revision:
        raise ValueError("Embedding executable differs from its sealed producer")
    if args.action == "select-cpu":
        print("SELECTED_CPU " + embedding_execution.select_cpu(reference).model_dump_json())
        return 0
    if not args.job_name or args.cluster != inputs.cluster:
        raise ValueError("Embedding submission requires the registered name and exact cluster")
    parity = args.action == "submit-parity"
    references = {"embedding-execution.ref.json": reference}
    driver_args = ()
    if parity:
        driver_ref = embedding_execution.prepare_parity_driver(reference, REPO_ROOT)
        references["embedding-parity-driver.ref.json"] = driver_ref
        driver_args = ("--parity-driver", "embedding-parity-driver.ref.json")
    resources = ResourceSpec(
        cpu=8,
        memory="64GiB" if parity else "32GiB",
        disk="200GiB",
        device=job_pb2.DeviceConfig(gpu=job_pb2.GpuDevice(variant="H100", count=1)) if parity else None,
    )
    specification = WorkerSubmission(
        name=args.job_name,
        resources=resources,
        secrets=(),
        extras=("gpu",) if parity else (),
        references=references,
        command=(
            "uv",
            "run",
            "--frozen",
            "--no-sync",
            "atlas-release",
            "--version",
            inputs.release_id,
            "--plan",
            inputs.plan.uri,
            "embedding-execution",
            "--action",
            "parity" if parity else "inventory",
            "--inputs",
            "embedding-execution.ref.json",
            *driver_args,
        ),
    )
    print("SUBMITTED_EMBEDDING_EXECUTION " + submit_worker(inputs, specification))
    return 0


def mode_stage_prior_census(args) -> int:
    """Adopt an immutable prior census as the re-cut's typed metadata dependency."""
    configure_coreweave_s3()
    plan = _plan_document(args)
    _attest_revision(args, plan)
    assert_submission_allowed(REPO_ROOT)
    artifact = publication_census.stage_prior_census(
        args.census_file, args.sha256, f"{plan.release_root}/prior-census", plan.prior_curriculum_load_id
    )
    print(f"STAGED_PRIOR_CENSUS {artifact.model_dump_json()}")
    return 0


def mode_publication_check(args) -> int:
    """Validate the complete publication cut with read-only SQL and no artifact writes."""
    configure_coreweave_s3()
    plan = _plan_document(args)
    handle = release_graph(plan).stages["published_release"]
    prefix = marin_prefix()
    context = StepContext.for_run(output_path=handle.path(prefix), prefix=prefix, deps=handle.deps)
    inputs = typed_inputs(published_release.PublishedReleaseInputs, handle.build_config(context))
    query = open_paced_query(inputs.service_url, inputs.public.applet_id, RetryControl())
    proof = published_release.run_published_release(inputs, dry_run=True, query=query)
    print(json.dumps(proof, indent=2, sort_keys=True))
    return 0


def mode_status(args) -> int:
    """Per-node artifact and preflight state under the release prefix."""
    configure_coreweave_s3()
    plan = _plan_document(args)
    _attest_revision(args, plan)
    graph = release_graph(plan)
    landed = repo_head(REPO_ROOT)
    selection = SliceSelection(source=args.source)
    rows = []
    for node in sorted(graph.stages):
        preflight_ref = None
        digests: dict[str, str] = {}
        receipt_glob = (
            StoragePath(plan.release_root)
            / "preflight"
            / node
            / preflight_module.PREFLIGHT_RECEIPT_NAME.removesuffix(".json")
            / "*/*.json"
        )
        if receipt_glob.glob():
            if node in preflight_slices.RUNNABLE_NODES:
                digests = preflight_module.input_digests(preflight_slices.slice_inputs(node, plan, selection))
            else:
                witness = preflight_slices._upstream_witness(node, plan)
                digests = witness[0] if witness is not None else {}
            preflight_ref = preflight_module.read_receipt(plan.release_root, node, landed, digests)
        state = "missing"
        if preflight_ref is not None:
            state = "fresh" if preflight_module.receipt_is_fresh(preflight_ref, landed, digests) else "stale"
            if not preflight_ref.ok:
                state = "failed"
        artifact = "absent"
        try:
            record = _artifact_status(graph.stages[node])
            artifact = record
        except Exception:
            artifact = "unknown-prefix"
        rows.append({"node": node, "artifact": artifact, "preflight": state})
    if args.json:
        print(json.dumps({"release_id": plan.release_id, "nodes": rows}, indent=2, sort_keys=True))
    else:
        for row in rows:
            print(f"STATUS {row['node']} artifact={row['artifact']} preflight={row['preflight']}")
    return 0


def _artifact_status(handle) -> str:
    status = read_step_status(handle.path(marin_prefix()))
    return status or "absent"


def mode_submit(args) -> int:
    """Submit the release's root job: the graph runs in-region under the one verb.

    A resubmission after an interruption is this same command: sealed steps skip
    by fingerprint, failed steps re-run, and the retry caps are constants.
    """
    return _submit_root(args)


# ---------------------------------------------------------------------------
# In-region submission (the root job submits itself; no out-of-repo scripts)

_ROOT_JOB_CPU = 8
_ROOT_JOB_MEMORY_GB = 32
_ROOT_JOB_DISK_GB = 512
# Auto-resume caps: interruption retries (preemption, node loss, a killed hung
# root) rerun `resume` at the same version, so sealed steps skip; a deterministic
# code failure burns the cap and the root fails with the node's error.
_ROOT_JOB_MAX_RETRIES_FAILURE = 2
_ROOT_JOB_MAX_RETRIES_PREEMPTION = 8
# The cumulative failed-attempt cap: interruption retries (preemption, node loss, a
# killed hung root) burn it before the root fails with the node's error.
_ROOT_JOB_MAX_TASK_FAILURES = 6


def _plan_argument(plan_path: Path | str) -> str:
    """The plan argument the root job passes: a repo-relative path or a storage URI."""
    source = str(plan_path)
    if "://" in source:
        return source
    return str(Path(plan_path).resolve().relative_to(REPO_ROOT))


def _bundle_revision(plan: ReleasePlan, plan_path: Path | str) -> str:
    """Select the landed producer while preserving the unchanged frozen data plan.

    A fresh cut bundles the newest landed tip. A continuation bundles its actual
    clean landed checkout, which must contain the data freeze and remain on the
    integration history. Unrelated post-cut landings do not change its scope or
    producer. Repository plan files must match the selected producer exactly;
    storage plans retain their original digest-bound document.
    """
    subprocess.run(["git", "fetch", "--quiet", "origin", "atlas-env-audit"], cwd=REPO_ROOT, check=True)
    tip = subprocess.run(
        ["git", "log", "--format=%H", "-1", "origin/atlas-env-audit"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    head = guard.repo_head(REPO_ROOT)
    if head != plan.source_revision:
        if not guard.sha_is_ancestor(head, tip, REPO_ROOT) or not guard.sha_is_ancestor(
            plan.source_revision, head, REPO_ROOT
        ):
            raise ValueError("Continuation producer must be landed and contain the frozen data execution")
        # A continuation attests its actual producer, independent of unrelated
        # post-cut landings that arrive during the frozen-cut admission check.
        tip = head
    if "://" in str(plan_path):
        pinned = subprocess.run(
            ["git", "merge-base", "--is-ancestor", plan.source_revision, tip],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if pinned.returncode != 0:
            raise ValueError(f"the plan's pinned revision {plan.source_revision} is not landed on atlas-env-audit")
        return tip
    relative = str(Path(plan_path).resolve().relative_to(REPO_ROOT))
    document = json.loads(
        subprocess.run(
            ["git", "show", f"{tip}:{relative}"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    if document != json.loads(Path(plan_path).read_text()):
        raise ValueError(
            f"origin's newest tip {tip[:12]} carries a different plan document;"
            " re-pin the plan (version bump + fresh prefix) before submitting"
        )
    pinned = subprocess.run(
        ["git", "merge-base", "--is-ancestor", plan.source_revision, tip],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if pinned.returncode != 0:
        raise ValueError(f"the plan's pinned revision {plan.source_revision} is not landed on atlas-env-audit")
    return tip


def _submit_environment() -> dict[str, str]:
    """The root job's environment: the named allowlist and the credential record."""
    env = {}
    for key in STAGE_CHILD_ENV_KEYS:
        if key in ("MARIN_IAP_CREDENTIAL_JSON", "GOOGLE_APPLICATION_CREDENTIALS"):
            continue  # Credentials are read below; submitter-local file paths never travel.
        value = os.environ.get(key)
        if value:
            env[key] = value
    if "HF_TOKEN" not in env:
        token = get_token()
        if token is None:
            raise ValueError("submit needs a Hugging Face login: the pinned Atlas registry archive is private")
        env["HF_TOKEN"] = token
    record = Path.home() / ".config/marin/credentials/marin.json"
    if record.is_file():
        env["MARIN_IAP_CREDENTIAL_JSON"] = record.read_text()
    elif os.environ.get("MARIN_IAP_CREDENTIAL_JSON"):
        env["MARIN_IAP_CREDENTIAL_JSON"] = os.environ["MARIN_IAP_CREDENTIAL_JSON"]
    return env


def _submit_secrets() -> dict[str, str]:
    """Deliver the submitter's ADC as an inherited Iris file secret."""
    configured = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if configured:
        return {ADC_SECRET_NAME: Path(configured).read_text()}
    cloud_sdk = Path(os.environ.get("CLOUDSDK_CONFIG", Path.home() / ".config/gcloud"))
    adc = cloud_sdk / "application_default_credentials.json"
    return {ADC_SECRET_NAME: adc.read_text()} if adc.is_file() else {}


def _root_command(
    plan: ReleasePlan, plan_relative: str, bundle_revision: str, stages: tuple[str, ...] = ()
) -> list[str]:
    """The root job's entrypoint: one idempotent verb on every attempt.

    There is no run/resume choice and no attempt-aware mapping: every attempt
    runs the same idempotent build — sealed steps skip by fingerprint, missing
    steps build, failed steps re-run — so an interruption retry and a deliberate
    resubmission do exactly the same thing at the same version. The retry and
    failure caps are constants in the submit code, never caller flags; watching
    is the watchdog's release prefix entry, not a worker-side process.
    """
    script = (
        'set -euo pipefail; cd "$IRIS_WORKDIR";'
        " export ATLAS_PUSH_LOG=$IRIS_WORKDIR/atlas-landing-log.jsonl;"
        " export ATLAS_WATCHDOG_FEED=$IRIS_WORKDIR/.atlas-alerts.jsonl;"
        " export UV_CACHE_DIR=$IRIS_WORKDIR/.uv-cache;"
        ' if [ -n "${MARIN_IAP_CREDENTIAL_JSON:-}" ]; then'
        " mkdir -p ~/.config/marin/credentials;"
        " printf '%s' \"$MARIN_IAP_CREDENTIAL_JSON\" > ~/.config/marin/credentials/marin.json; fi;"
        " exec uv run --frozen atlas-release --version "
        + plan.release_id
        + " --plan "
        + plan_relative
        + " --source-revision "
        + bundle_revision
        + " run"
        + "".join(" --stage " + shlex.quote(stage) for stage in stages)
    )
    return ["bash", "-lc", script]


def _bundled_landing_log(landing_log: Path, bundle_revision: str) -> bytes:
    """The landing log the bundle carries: the submitting checkout's log, with the
    bundle revision's git-verified landing entry appended when this machine's log lacks it.

    The atlas-push landing log is per-machine (~/.local/share/atlas-push), and a freeze
    another checkout landed never appears in it. The submitter verifies the bundle
    revision against the landed tip and the freeze's containment with git, then
    records the bundle revision's attestation in the copy.
    """
    entries = landing_log.read_text(encoding="utf-8") if landing_log.is_file() else ""
    if guard.sha_in_landing_log(bundle_revision, landing_log):
        return entries.encode()
    entry = {
        "at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "sha": bundle_revision,
        "who": "atlas-release submit",
        "what": "attested landed: bundle revision is on atlas-env-audit and contains the plan freeze",
    }
    return (entries.rstrip("\n") + "\n" + json.dumps(entry, sort_keys=True) + "\n").encode()


def _bundled_frozen_registry_index(bundle_revision: str) -> bytes | None:
    """The freeze revision's exact registry-index bytes, or None when the bundle
    already carries them as its in-repo file.

    The plan pins the index file's digest at the freeze; a continuation submits
    from a newer checkout whose landing history may have re-pinned the in-repo
    file. The in-region bundle has no git, so the reader's revision fallback
    cannot run there — the staged copy at the bundle root is the only
    digest-verifiable source of the frozen bytes. ``_verify_freeze`` has already
    landed the freeze, so ``git show`` is exact."""
    frozen = subprocess.run(
        ["git", "show", f"{bundle_revision}:{REGISTRY_INDEX_RELPATH.as_posix()}"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    if frozen.returncode != 0:
        return None
    payload = frozen.stdout if isinstance(frozen.stdout, bytes) else str(frozen.stdout).encode()
    current = (REPO_ROOT / REGISTRY_INDEX_RELPATH).read_bytes()
    if current == payload:
        return None
    return payload


def _submit_root(args) -> int:
    """Submit the in-region root job that runs (or resumes) the plan's graph."""
    configure_coreweave_s3()
    if getattr(args, "source_revision", None) and args.source_revision != _plan_document(args).source_revision:
        plan = _plan_document(args)
        raise ValueError(
            f"--source-revision {args.source_revision} disagrees with the plan's pinned revision"
            f" {plan.source_revision}; the pin travels with the plan"
        )
    plan = _plan_document(args)
    plan_path = args.plan
    checks = build_gate(
        plan.release_id,
        plan.drift_evidence,
        REPO_ROOT,
        receipt_root=plan.release_root,
        scope=BuildExecutionScope(
            plan_uri=str(StoragePath(plan.release_root) / "release-plan.json"), data_revision=plan.source_revision
        ),
    )
    if merged_drift_demotions(checks) != plan.drift_demotions:
        raise ValueError("Admission drift decisions changed; derive a fresh plan before submission")
    stages = tuple(_selected_nodes(release_graph(plan), args.stage)) if args.stage else ()
    revision = _bundle_revision(plan, plan_path)
    if revision != guard.repo_head(REPO_ROOT):
        raise ValueError("Submission checkout must match the selected bundle tip for CURRENT drift checks; rebase first")
    if checks.build_receipt is None:
        raise ValueError("Submission requires its sealed CURRENT build assessment")
    relative = _plan_argument(plan_path)

    # The submitting checkout has git: verify the plan's freeze is actually landed
    # before composing the bundle's proof of it.
    if not guard.sha_is_ancestor(plan.source_revision, guard.atlas_landed_tip(REPO_ROOT), REPO_ROOT):
        raise ValueError(
            f"the plan's freeze {plan.source_revision[:12]} is not landed on {guard.ATLAS_ENV_AUDIT_BRANCH};"
            " land it via atlas-push before submitting"
        )

    landing_log = guard.landing_log_path()
    if not landing_log.is_file():
        raise ValueError(f"the atlas-push landing log is missing at {landing_log}; the guard verifies against it")

    snapshot = Path(tempfile.mkdtemp(prefix="atlas-release-bundle-"))
    subprocess.run(["git", "worktree", "add", "--detach", str(snapshot), revision], cwd=REPO_ROOT, check=True)
    try:
        (snapshot / "atlas-landing-log.jsonl").write_bytes(_bundled_landing_log(landing_log, revision))
        bundle_includes = ["atlas-landing-log.jsonl"]
        frozen_index = _bundled_frozen_registry_index(plan.source_revision)
        if frozen_index is not None:
            (snapshot / FROZEN_REGISTRY_INDEX_BUNDLE_NAME).write_bytes(frozen_index)
            bundle_includes.append(FROZEN_REGISTRY_INDEX_BUNDLE_NAME)
        command = _root_command(plan, relative, revision, stages)
        name = args.job_name or f"atlas-release-{plan.release_id}-{plan.artifact_version}-{uuid.uuid4().hex[:8]}"
        with connect_controller(cluster_name=args.cluster) as endpoint:
            with IrisClient.remote(
                endpoint.url,
                credentials=endpoint.credentials,
                workspace=snapshot,
                extra_bundle_includes=bundle_includes,
            ) as client:
                job = client.submit(
                    entrypoint=Entrypoint.from_command(*command),
                    name=name,
                    resources=ResourceSpec(
                        cpu=_ROOT_JOB_CPU,
                        memory=f"{_ROOT_JOB_MEMORY_GB}GB",
                        disk=f"{gpu_embedding_sizing().disk_gb if stages == ('embed',) else _ROOT_JOB_DISK_GB}GB",
                    ),
                    environment=EnvironmentSpec(
                        env_vars={
                            **_submit_environment(),
                            BUILD_EVIDENCE_URI_ENV: checks.build_receipt.uri,
                            BUILD_EVIDENCE_SHA256_ENV: checks.build_receipt.sha256,
                        },
                        secrets=_submit_secrets(),
                    ),
                    priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
                    scheduling_timeout=Duration.from_hours(1),
                    max_retries_failure=_ROOT_JOB_MAX_RETRIES_FAILURE,
                    max_retries_preemption=_ROOT_JOB_MAX_RETRIES_PREEMPTION,
                    max_task_failures=_ROOT_JOB_MAX_TASK_FAILURES,
                )
        job_id = str(job.job_id)
        print(f"SUBMITTED {plan.release_id}@{plan.artifact_version} bundle={revision[:12]} job={job_id}")
        return 0
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(snapshot)], cwd=REPO_ROOT, check=False)
        shutil.rmtree(snapshot, ignore_errors=True)


MODES = (
    "census-route-correction",
    "policy-recut",
    "metadata-continuation",
    "identity-exact",
    "embedding-cpu",
    "embedding-execution",
    "identity-overlap-refresh",
    "plan",
    "release",
    "preflight",
    "run",
    "status",
    "submit",
    "stage-prior-census",
    "publication-check",
)
# Flags that consume the following token (so the selection scan does not read a
# flag's value as the stage selection).
_VALUE_FLAGS = ("--version", "--plan", "--source-revision", "--watchdog-feed", "--landing-log")


def _extract_selection(argv: list[str]) -> list[str]:
    """Translate the brief's bare `<stage|all>` positional into the run dispatch.

    Argparse rejects a first positional that is not one of the subparser choices,
    so a leading selection token is rewritten before parsing: `<stage|all>` becomes
    `run --stage <stage>` (or plain `run` for all). Anything from the first mode
    name onward belongs to that mode's subparser and passes through untouched;
    with neither a mode nor a selection the parse errors out as before.
    """
    translated: list[str] = []
    expecting_value = False
    for index, token in enumerate(argv):
        if expecting_value:
            expecting_value = False
        elif token in _VALUE_FLAGS:
            expecting_value = True
        elif token.startswith("-"):
            pass
        elif token in MODES:
            # Top-level flags stay top-level: hoist any that appear after the
            # mode name in front of it (argparse ends the top level at the mode).
            front: list[str] = []
            rest: list[str] = []
            skipping = False
            for tail_token in argv[index + 1 :]:
                if skipping:
                    skipping = False
                    front.append(tail_token)
                elif tail_token in _VALUE_FLAGS:
                    skipping = True
                    front.append(tail_token)
                else:
                    rest.append(tail_token)
            translated.extend(front)
            translated.append(token)
            translated.extend(rest)
            return translated
        else:
            # The brief's bare `<stage|all>`: the run dispatch at this version.
            if token != "all":
                translated.extend(["run", "--stage", token])
            else:
                translated.append("run")
            translated.extend(argv[index + 1 :])
            return translated
        translated.append(token)
    return translated


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atlas-release",
        description=__doc__.splitlines()[0] if __doc__ else "atlas-release",
    )
    # --plan stays a plain string: the sealed derived plan travels by storage URI, and
    # pathlib collapses an embedded s3:// to s3:/ before load_plan can route it to the
    # storage layer (the first URI-carried submission refused on exactly that).
    parser.add_argument("--version", help="The release id the plan must bind")
    parser.add_argument("--plan", help="The release plan document (JSON), a repo path or a storage URI")
    parser.add_argument(
        "--source-revision",
        help=(
            "The landed revision the run's workspace was bundled at (required for run/resume"
            " from a copied workspace, where the checkout revision cannot be read from git)"
        ),
    )
    parser.add_argument(
        "--watchdog-feed",
        help="The alerts feed the stages write (overrides ATLAS_WATCHDOG_FEED in this process)",
    )
    parser.add_argument(
        "--landing-log",
        help="The atlas-push landing log the guard reads (overrides ATLAS_PUSH_LOG in this process)",
    )
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("plan", help="Print the lowered graph; I/O-free")
    routes_parser = modes.add_parser(
        "census-route-correction", help="Re-measure frozen sources under their sealed build routes"
    )
    routes_parser.add_argument("--action", choices=("prepare", "submit", "run"), default="prepare")
    routes_parser.add_argument("--source", action="append", default=[])
    routes_parser.add_argument("--controls", type=Path)
    routes_parser.add_argument("--cluster")
    routes_parser.add_argument("--job-name")
    routes_parser.add_argument("--output-root")
    routes_parser.add_argument("--output-ref", type=Path)
    routes_parser.add_argument("--inputs", type=Path)
    overlap_parser = modes.add_parser(
        "identity-overlap-refresh", help="Measure registered exact source pairs at frozen inputs"
    )
    overlap_parser.add_argument("--action", choices=("prepare", "submit", "run"), default="prepare")
    overlap_parser.add_argument("--inputs", type=Path, help="Digest-bound input reference file")
    overlap_parser.add_argument("--cluster")
    overlap_parser.add_argument("--job-name")
    overlap_parser.add_argument("--pair-count", type=int)
    overlap_parser.add_argument("--output-ref", type=Path)

    exact_parser = modes.add_parser("identity-exact", help="Census normalized MCQA question and answer identity")
    exact_parser.add_argument("--action", choices=("prepare", "submit", "run"), default="prepare")
    exact_parser.add_argument("--source", action="append", default=[])
    exact_parser.add_argument("--inputs", type=Path)
    exact_parser.add_argument("--cluster")
    exact_parser.add_argument("--job-name")
    exact_parser.add_argument("--output-ref", type=Path)

    recut_parser = modes.add_parser(
        "policy-recut", help="Derive a new immutable publication from a ruled duplicate decision"
    )
    recut_parser.add_argument("--decision", type=Path, required=True)
    recut_parser.add_argument("--output-ref", type=Path, required=True)

    continuation_parser = modes.add_parser(
        "metadata-continuation", help="Continue frozen metadata using measured routes and typed Pending decisions"
    )
    continuation_parser.add_argument("--inputs", type=Path, required=True)
    continuation_parser.add_argument("--output-ref", type=Path, required=True)

    cpu_parser = modes.add_parser("embedding-cpu", help="Fill exact CPU caches with registered partition shards")
    cpu_parser.add_argument(
        "--action",
        choices=(
            "prepare",
            "submit-prepare",
            "run-prepare",
            "submit-shards",
            "run-shard",
            "submit-complete",
            "run-complete",
        ),
        default="prepare",
    )
    cpu_parser.add_argument("--inputs", type=Path)
    cpu_parser.add_argument("--output-ref", type=Path)
    cpu_parser.add_argument("--cluster")
    cpu_parser.add_argument("--job-name")
    cpu_parser.add_argument("--job-prefix")
    cpu_parser.add_argument("--shard-index", type=int)

    embedding_parser = modes.add_parser(
        "embedding-execution", help="Inventory exact caches and select verified embedding runtime"
    )
    embedding_parser.add_argument(
        "--action",
        choices=("prepare", "submit-inventory", "inventory", "submit-parity", "parity", "select-cpu"),
        default="prepare",
    )
    embedding_parser.add_argument("--inputs", type=Path)
    embedding_parser.add_argument("--parity-driver", type=Path)
    embedding_parser.add_argument("--prior-plan")
    embedding_parser.add_argument("--output-ref", type=Path)
    embedding_parser.add_argument("--cluster")
    embedding_parser.add_argument("--job-name")

    modes.add_parser("publication-check", help="Validate the complete published cut; no SQL or artifact writes")
    prior_parser = modes.add_parser("stage-prior-census", help="Stage SHA-pinned prior census metadata for a re-cut")
    prior_parser.add_argument("--census-file", type=Path, required=True)
    prior_parser.add_argument(
        "--sha256", required=True, help="The immutable census digest from the prior package receipt"
    )

    release_parser = modes.add_parser("release", help="Derive the release plan from the reviewed config and dry-run it")
    release_parser.add_argument("--release", required=True, help="The release id the config must bind")
    release_parser.add_argument(
        "--cluster", help="The cluster the config must pin (the config's cluster is the default)"
    )
    release_parser.add_argument(
        "--config",
        type=Path,
        help="The release config document (default: plans/<release>.json in this package)",
    )
    release_parser.add_argument(
        "--job-name", help="Preallocated root job name for registration before the write-mode seal"
    )
    release_parser.add_argument("--dry-run", action="store_true", help="Derive and print; write nothing")
    release_parser.add_argument("--source", help="The census/corpus slice source for the preflight sweep")
    release_parser.add_argument("--max-files", type=int, default=preflight_slices.DEFAULT_MAX_FILES)

    preflight_parser = modes.add_parser("preflight", help="Per-stage type-check + small-slice on real inputs")
    preflight_parser.add_argument("--stage", action="append", help="Restrict to one graph node (repeatable)")
    preflight_parser.add_argument("--source", help="The census/corpus slice source (default: first declared)")
    preflight_parser.add_argument("--max-files", type=int, default=preflight_slices.DEFAULT_MAX_FILES)

    run_parser = modes.add_parser("run", help="The one idempotent verb: guard, preflight gate, then the lazy graph")
    run_parser.add_argument("--stage", action="append", help="Restrict to one graph node's subtree (repeatable)")
    run_parser.add_argument("--source", help="The census/corpus slice source for auto-preflight")
    run_parser.add_argument("--max-files", type=int, default=preflight_slices.DEFAULT_MAX_FILES)
    run_parser.add_argument("--max-concurrent", type=int, default=8)

    status_parser = modes.add_parser("status", help="Per-node artifact and preflight state")
    status_parser.add_argument("--json", action="store_true")
    status_parser.add_argument("--source", help="The census/corpus slice source the receipts were sealed with")

    submit_parser = modes.add_parser("submit", help="Submit the release's root job to an in-region cluster")
    submit_parser.add_argument("--cluster", required=True, help="The cluster to submit to (e.g. cw-us-east-02a)")
    submit_parser.add_argument("--job-name", help="Preallocated root job name for registration before submission")
    submit_parser.add_argument("--stage", action="append", default=[], help="Build only this node and its dependencies")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()

    tokens = _extract_selection(list(sys.argv[1:] if argv is None else argv))
    args = parser.parse_args(tokens)
    if args.watchdog_feed:
        os.environ[guard.ATLAS_WATCHDOG_FEED_ENV] = args.watchdog_feed
        # The stage modules resolve their default feed at stage-entry time, so
        # repointing the module constant (the same seam the test conftest uses)
        # serves every stage this process runs.
        alerts_module.WATCHDOG_FEED = Path(args.watchdog_feed)
    if args.landing_log:
        os.environ[guard.ATLAS_PUSH_LOG_ENV] = args.landing_log
    handlers = {
        "census-route-correction": mode_census_route_correction,
        "embedding-execution": mode_embedding_execution,
        "identity-exact": mode_identity_exact,
        "policy-recut": mode_policy_recut,
        "metadata-continuation": mode_metadata_continuation,
        "embedding-cpu": mode_embedding_cpu,
        "run": mode_run,
        "identity-overlap-refresh": mode_identity_overlap_refresh,
        "plan": mode_plan,
        "preflight": mode_preflight,
        "release": mode_release,
        "status": mode_status,
        "submit": mode_submit,
        "stage-prior-census": mode_stage_prior_census,
        "publication-check": mode_publication_check,
    }
    try:
        materialize_job_credentials()
        return handlers[args.mode](args)
    except Exception as error:
        print(f"ATLAS-RELEASE REFUSED: {str(error)[:600]}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
