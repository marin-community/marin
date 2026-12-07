# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Land immutable source qualifications with pointer checks inside atlas-push's lock."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from huggingface_hub import HfApi
from pydantic import BaseModel, ConfigDict
from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.claim_retirement import (
    CLAIMS_DOCUMENT_RELPATH,
    RECORD_DIRECTORY,
    retire_claim,
)
from experiments.post_training.task_curation.ingest_registration import (
    REGISTRATION_DIRECTORY,
    IngestAdmission,
    qualified_source,
)
from experiments.post_training.task_curation.ingest_stages import resurvey
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution
from experiments.post_training.task_curation.ingest_stages.host_inputs import catalog_snapshot
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestMode
from experiments.post_training.task_curation.ingest_stages.registry_update import (
    DEDUP_POINTER,
    RegistryPointers,
    pointers_at_revision,
    publish_update,
    stage_update,
)
from experiments.post_training.task_curation.ingest_stages.registry_update import check_landing as check_registry_landing
from experiments.post_training.task_curation.ingest_stages.resurvey import ResurveyRequest
from experiments.post_training.task_curation.ingest_stages.submission import (
    run_resurvey,
)
from experiments.post_training.task_curation.license_binding import LICENSE_RECEIPT_INDEX, read_license_receipts
from experiments.post_training.task_curation.record_family_supersession import fold_family_supersession
from experiments.post_training.task_curation.reference_data import commit_reference_documents
from experiments.post_training.task_curation.registry import RegistryReference, archive_registry_documents
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.source_duplicate_ci import FingerprintReference, fingerprint_input
from experiments.post_training.task_curation.source_population_cache import PopulationLocations
from infra.marina.apps.rl_data_catalog.server.source_identity import canonical_source_id

# The canonical CI environment (pyproject.toml documents the marin-lint job syncing
# exactly this shape); ephemeral ingest worktrees sync it themselves at their heads.
# The canonical CI environment shapes: the lint job syncs --all-packages --extra=cpu
# --no-default-groups and the pytest catalog runs add --extra dedup --group test
# (pytest-xdist). The gates run both, so the worktree syncs the pytest shape.
LANDING_ENVIRONMENT_SYNC = (
    "uv",
    "sync",
    "--all-packages",
    "--no-default-groups",
    "--extra",
    "cpu",
    "--extra",
    "dedup",
    "--group",
    "test",
)


def prepare_landing_environment(target: Path) -> None:
    """Build an ephemeral ingest worktree's own uv environment at its head.

    The worktree no longer symlinks the host checkout's .venv: the shared editable
    install resolved imports through the HOST's revision, so any library change
    another lane landed between the host's rebase and this worktree's gates broke
    them (the ExclusionReason.DELIVERY_CONTRACT_MISSING AttributeError). The
    worktree's own environment always matches the code the gates validate.
    """
    subprocess.run(LANDING_ENVIRONMENT_SYNC, cwd=target, check=True)


class LandingProposal(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    registry_proposal: str
    expected_files: dict[str, str | None]


def _git(checkout: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=checkout, text=True).strip()


def git_digest(checkout: Path, revision: str, path: str) -> str | None:
    entries = subprocess.check_output(["git", "ls-tree", "-z", revision, "--", path], cwd=checkout)
    if not entries:
        return None
    payload = subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=checkout)
    return hashlib.sha256(payload).hexdigest()


def check_landing(checkout: Path, base_ref: str, proposal_path: Path) -> None:
    """Refuse lost license/admission updates after atlas-push fetches and rebases."""
    proposal = LandingProposal.model_validate_json((checkout / proposal_path).read_bytes())
    for path, expected in proposal.expected_files.items():
        if git_digest(checkout, base_ref, path) != expected:
            raise ValueError("Atlas qualification pointers moved; rebase and rebuild this proposal")
    check_registry_landing(checkout, base_ref, Path(proposal.registry_proposal))


def rederive_claim_retirement(execution: IngestExecution, revision: str, checkout: Path) -> None:
    """Re-derive the claim retirement against the LANDED tree, after the final rebase.

    The retirement is staged before the push, but other lanes move the claims
    document concurrently and the landing's internal rebase can drop the staged
    retirement or restore the row (the websearch landing lost its retirement
    this way). After a successful push, the landed tree's claims document must
    not carry a manual claim for the admitted source: when it does, the
    retirement is re-derived against the landed document and landed as its own
    corrective commit — one landing at a time.
    """
    if execution.policy.mode is not IngestMode.REPAIR:
        return
    source_id = execution.policy.source_id
    landed_document = json.loads(
        subprocess.check_output(
            ["git", "show", f"{revision}:{CLAIMS_DOCUMENT_RELPATH.as_posix()}"], cwd=checkout, text=True
        )
    )
    if source_id not in landed_document.get("claims", {}):
        return  # the retirement held through the rebase
    # Re-derive against the LANDED document: rewrite the claims document in the
    # landing checkout to the landed tree plus the retirement, commit, and land
    # the reconciliation as its own corrective commit.
    document_path = checkout / CLAIMS_DOCUMENT_RELPATH
    document = json.loads(document_path.read_text())
    del document["claims"][source_id]
    document_path.write_text(json.dumps(document, indent=2) + "\n")
    subprocess.run(["git", "add", "--", CLAIMS_DOCUMENT_RELPATH.as_posix()], cwd=checkout, check=True)
    subprocess.run(
        ["git", "commit", "-m", f"Re-derive {source_id}'s superseded claim retirement after the landing rebase"],
        cwd=checkout,
        check=True,
    )
    result = subprocess.run(
        [
            str(Path.home() / ".local/bin/atlas-push"),
            "--waivers",
            "experiments/post_training/task_curation/declaration-projection-waivers.json",
            "--test",
            "uv run --no-sync pytest -q experiments/post_training/task_curation/tests/test_claim_retirement.py "
            "-m 'not slow and not integration and not data_integration'",
            "--who",
            "atlas-ingest",
            "--what",
            f"Re-derive {source_id}'s superseded claim retirement dropped by the landing rebase",
        ],
        cwd=checkout,
        env={**os.environ, "ATLAS_PUSH_LOG": os.devnull},
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode == PUSH_FREEZE_EXIT:
        # The freeze can descend between the main push and this corrective
        # commit: hold typed the same way — the worktree keeps the corrective
        # commit and the resume re-derives it against the landed tree.
        raise LandingHeld(_freeze_reason(result.stderr))
    if result.returncode != 0:
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
        raise SystemExit(result.returncode)


def _configured_cohort_identity(source_id: str) -> tuple[str, str] | None:
    """The configured source's ``(dataset_revision, version)``, or ``None`` when unconfigured.

    The strict registry binding compares a staged row against the configured
    declaration the landing's own projection serves; a source the catalog serves
    through another module (a pending repair-release cohort) has no configured
    identity here. Imported locally: the landing's import graph ends at the
    catalog's projection, which reads the admissions this module stages.
    """
    from experiments.post_training.task_curation.sources import configured_sources  # noqa: PLC0415

    for source in configured_sources():
        if source.info.id == source_id and source.dataset is not None and source.dataset.revision is not None:
            return source.dataset.revision, source.version
    return None


def registered_dedup_rows(execution: IngestExecution, admission: IngestAdmission) -> dict[str, dict] | None:
    """The execution's fresh dedup receipt, keyed for the landing's registry update.

    The receipt is the execution's own conversion census, sealed in the admission's
    original info (the declare stage's census population never carries dedup
    evidence). Its converter version re-keys to the configured recipe version
    sealed in the execution's starting declarations, because the strict registry
    binding compares against the configured source's version; its converter
    revision stays pinned to the execution that measured it. A later recipe bump
    at the landing tip mismatches the re-keyed row and the strict binding fails
    closed. ``None`` means the execution sealed no dedup census and the landing
    keeps the expected dedup pointer unchanged.

    A repair whose admission pin left the configured declaration's pin stages no
    row either: the strict registry binding runs against the configured identity
    before the admission applies, so a row keyed at the repair's own pin would
    mismatch the still-configured identity and fail the landing's own overlap
    gate (the nl2bash@repaired-20261118 refusals, 0de3aaa16f; the stack-php and
    openswe_oss re-qualifications onto retained releases, 2026-12-01). The
    configured row keeps matching the configured identity, and the post-landing
    served source binds the admission's own sealed evidence instead — the
    pin-moving SWE-Lego shape (74e4630c52).

    A fresh ingest has no starting declaration at all: the source enters the
    execution unknown (``require_starting_state`` accepts an unknown source for
    ingest mode), so there is no configured recipe version to re-key to. The
    post-landing served source binds through the admission's own sealed
    pipeline (``qualified_source`` builds it at
    ``original_pipeline.version``), which is the version the receipt's evidence
    already carries — the row registers at the sealed version unchanged.
    """
    evidence = admission.retained.original_info.within_source_dedup
    if evidence is None:
        return None
    configured = _configured_cohort_identity(admission.source_id)
    if configured is not None and admission.policy.upstream.revision != configured[0]:
        return None
    declarations = read_ref(execution.initial_artifacts["starting-declarations"])
    if admission.source_id in declarations:
        starting = declarations[admission.source_id]
        if starting is None or starting.get("pipeline") is None:
            raise ValueError(f"The execution's starting declaration carries no pipeline: {admission.source_id}")
        versioned = evidence.model_copy(update={"converter_version": starting["pipeline"]["version"]})
        return {canonical_source_id(admission.source_id): versioned.model_dump(mode="json")}
    if admission.policy.mode is not IngestMode.INGEST:
        raise ValueError(
            f"The {admission.policy.mode.value} execution has no starting declaration: {admission.source_id}"
        )
    return {canonical_source_id(admission.source_id): evidence.model_dump(mode="json")}


def stage_qualification(
    execution: IngestExecution,
    report: ArtifactRef,
    checkout: Path,
    *,
    expected: RegistryPointers | None = None,
    overrides: dict[str, ArtifactRef] | None = None,
) -> tuple[Path, Path, list[Path]]:
    """Publish small immutable registry documents and prepare the Git selection.

    The landing race path passes the refreshed pointers (``expected``) and the
    resurveyed survey/locators (``overrides``) after a rebase conflict; the first
    attempt reads both from the execution's frozen stage inputs and sealed report.
    """
    outputs = {name: ArtifactRef.model_validate(ref) for name, ref in read_ref(report)["outputs"].items()}
    outputs.update(overrides or {})
    admission = IngestAdmission.model_validate(read_ref(outputs["admission"]))
    if admission.policy != execution.policy:
        raise ValueError("Worker qualification belongs to another source policy")
    if qualified_source(admission).declaration.model_dump(mode="json") != read_ref(outputs["declaration"]):
        raise ValueError("Host code projects a different declaration than the sealed worker")
    if expected is None:
        expected = RegistryPointers.model_validate(read_ref(execution.initial_artifacts["registry-pointers"]))
    if pointers_at_revision(checkout, "HEAD") != expected:
        raise ValueError("Registry pointers moved; rebase and repeat the overlap survey")
    registration = (
        REGISTRATION_DIRECTORY.relative_to(Path(__file__).resolve().parents[4])
        / f"{canonical_sha256(admission.source_id)}.json"
    )
    license_index = LICENSE_RECEIPT_INDEX.relative_to(Path(__file__).resolve().parents[4])
    expected_files = {
        path.as_posix(): git_digest(checkout, "HEAD", path.as_posix()) for path in (registration, license_index)
    }
    document = {admission.source_id: admission.model_dump(mode="json")}
    payload = (json.dumps(document, sort_keys=True, indent=2) + "\n").encode()
    digest = hashlib.sha256(payload).hexdigest()
    remote_path = Path("experiments/post_training/task_curation/registry-objects") / f"{digest}.json"
    api = HfApi()
    with TemporaryDirectory(prefix="atlas-qualification-") as temporary:
        root = Path(temporary)
        staged, references = root / "staged", root / "references"
        target = staged / remote_path
        target.parent.mkdir(parents=True)
        target.write_bytes(payload)
        head = api.repo_info(expected.fingerprints.repo, repo_type="dataset").sha
        archive_registry_documents(
            staged,
            references,
            repo=expected.fingerprints.repo,
            parent_revision=head,
            commit_message="Record measured Atlas source qualification",
        )
        pointer = RegistryReference.model_validate_json((references / remote_path).read_bytes())
    destination = checkout / registration
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(pointer.model_dump_json(indent=2) + "\n")
    receipt = admission.retained.original_info.license_receipt
    if receipt is None:
        raise ValueError("Source qualification has no ingest license provenance")
    current = read_license_receipts(checkout / license_index).get(admission.source_id)
    if current is not None and current != receipt:
        raise ValueError("Publication attempted to replace the original ingest license record")
    changed = [registration]
    if admission.policy.mode is IngestMode.REPAIR:
        # The typed claim retirement rides the same landing: the checked-in
        # claims document loses the superseded row and a content-addressed
        # decision records the retirement (the workflow replacement for hand
        # edits to the exclusion registry). A source with no manual claim row
        # is a no-op.
        retirement = retire_claim(checkout, admission.source_id, admission.policy, pointer, admission)
        if retirement is not None:
            changed.append(CLAIMS_DOCUMENT_RELPATH)
            changed.append(RECORD_DIRECTORY / (retirement.digest + ".json"))
    if admission.policy.mode in (IngestMode.REPAIR, IngestMode.IMPROVE):
        # The family-supersession record folds in when the retained-receipt
        # family holds an older row: a repair replaces the measured
        # predecessor's release, and an improve replaces the served release the
        # improvement superseded — both leave the old retained-receipt row
        # naming a pin the selection no longer carries.
        supersession = fold_family_supersession(checkout, admission.source_id, pointer)
        if supersession is not None:
            changed.append(supersession.relative_to(checkout))
    if current is None:
        body = (
            json.dumps({admission.source_id: receipt.model_dump(mode="json")}, sort_keys=True, indent=2) + "\n"
        ).encode()
        commit_reference_documents(
            checkout / license_index,
            {f"ingest/{hashlib.sha256(body).hexdigest()}.json": body},
            message="Register source ingest license provenance",
        )
        changed.append(license_index)
    fingerprint = FingerprintReference.model_validate(read_ref(outputs["fingerprint-reference"]))
    locations = PopulationLocations.model_validate(read_ref(outputs["locators"]))
    dedup_rows = registered_dedup_rows(execution, admission)
    update = publish_update(
        expected,
        {admission.source_id: fingerprint},
        locations,
        registry_head=api.repo_info(expected.fingerprints.repo, repo_type="dataset").sha,
        dedup_rows=dedup_rows,
    )
    if update.proposed.dedup is not None:
        # The dedup pointer's worktree write happens inside stage_update, after its
        # pre-staging comparison: writing it here first would hand that check a file
        # already holding the PROPOSED pointer, so every dedup-carrying repair (a
        # fresh receipt changes the merged document) failed its own race gate.
        changed.append(DEDUP_POINTER)
    relative_root = Path("experiments/post_training/task_curation/ingest_stages/landing_proposals")
    registry_proposal = relative_root / f"{execution.policy.digest()}-registry.json"
    stage_update(checkout, update, registry_proposal)
    proposal_path = relative_root / f"{execution.policy.digest()}.json"
    proposal = LandingProposal(registry_proposal=registry_proposal.as_posix(), expected_files=expected_files)
    (checkout / proposal_path).write_text(proposal.model_dump_json(indent=2) + "\n")
    changed.extend(
        [
            Path("experiments/post_training/task_curation/source_fingerprint_index.json"),
            Path("experiments/post_training/task_curation/source_population_locators.json"),
            registry_proposal,
            proposal_path,
        ]
    )
    return proposal_path, registry_proposal, changed


RACE_ATTEMPTS = 3
REBASE_CONFLICT_EXIT = 3
REGISTRY_RACE_EXIT = 10
PUSH_FREEZE_EXIT = 75
"""The coordinator's landing freeze refusal (EX_TEMPFAIL): nothing landed, the
sealed landing commit is kept, and the driver records a typed, resumable hold."""


class LandingHeld(Exception):
    """The coordinator's landing freeze held the push before its lock.

    The freeze sentinel refused the push (exit 75): no bytes reached the
    remote, the landing worktree keeps its complete sealed commit for
    inspection, and the driver records the hold and exits cleanly — a later
    run resumes by discarding the deterministic attempt and rebuilding it
    against the current tip (ruling 2026-11-30).
    """

    def __init__(self, reason: str):
        super().__init__(f"landing held: frozen ({reason})")
        self.reason = reason


def _freeze_reason(stderr: str) -> str:
    """The sentinel's one-line reason from the refusal's stderr."""
    for line in stderr.splitlines():
        if line.startswith("reason: "):
            return line.removeprefix("reason: ")
    return "the landing freeze sentinel exists"


RACE_MARKERS = (
    "rebase onto origin/atlas-env-audit conflicts",
    "Atlas qualification pointers moved; rebase and rebuild this proposal",
    "Registry pointers moved; rebase and repeat the overlap survey",
    "registry selection changed or would lose entries",
    "registry pointers moved; rebase and rebuild the update from the new selection",
)

STAGING_RACE_MARKERS = (
    "Registry pointers moved; rebase and repeat the overlap survey",
    "registry pointers moved; rebase and rebuild the update from the new selection",
    "registry selection changed or would lose entries",
)
RACE_MARKERS = (
    "rebase onto origin/atlas-env-audit conflicts",
    "Atlas qualification pointers moved; rebase and rebuild this proposal",
    "Registry pointers moved; rebase and repeat the overlap survey",
    "registry selection changed or would lose entries",
    "registry pointers moved; rebase and rebuild the update from the new selection",
)


class LandingRaceExceeded(RuntimeError):
    """The registry pointers kept moving through every bounded landing attempt."""


def _resurvey_on_race(execution: IngestExecution, report: ArtifactRef, checkout: Path) -> dict[str, ArtifactRef]:
    """Re-run the overlap survey at the refreshed pointers from the sealed fingerprint.

    Ruling 2026-11-28: the population is never re-measured — the resurvey reads the
    sealed fingerprint and sealed prepared-population locators, surveys them against
    the refreshed registry head in-region, and fails closed exactly as the stage does
    when the fresh survey finds a new unacknowledged overlap.
    """
    subprocess.run(["git", "fetch", "origin", "atlas-env-audit"], cwd=checkout, check=True)
    pointers = pointers_at_revision(checkout, "origin/atlas-env-audit")
    outputs = read_ref(report)["outputs"]
    declaration = read_ref(ArtifactRef.model_validate(outputs["declaration"]))
    # Every resurvey attempt writes under its own root: two races in one execution
    # must not collide on the write-once report seal.
    output_root = prefix_join(execution.artifact_root, f"resurvey/{uuid4().hex}")
    request = ResurveyRequest(
        execution=execution,
        fingerprint_reference=ArtifactRef.model_validate(outputs["fingerprint-reference"]),
        locators=ArtifactRef.model_validate(outputs["locators"]),
        pointers=pointers,
        catalog=catalog_snapshot(checkout)["catalog"],
        output_root=output_root,
    )
    # Bundle the resurvey from the tree that sealed this request: the worktree's
    # HEAD moves only through this landing's own commits, but the request schema
    # and the worker's resurvey code must come from one revision (ruling
    # 2026-11-28: the calibforge lane's schema race bundled the post-rebase tip
    # against a pre-rebase request).
    sealed_head = _git(checkout, "rev-parse", "HEAD")
    bundle = checkout.parent / f".atlas-resurvey-{uuid4().hex[:8]}"
    report_ref = ArtifactRef(uri=prefix_join(output_root, "resurvey-report.json"), sha256="")
    subprocess.run(["git", "worktree", "add", "--detach", str(bundle), sealed_head], cwd=checkout, check=True)
    try:
        prepare_landing_environment(bundle)
        # The resurvey job bundles the worktree with include patterns that sweep
        # Python files; the worktree's own synced .venv would blow the worker
        # bundle limit (the symlink this replaces was never dereferenced by the
        # bundler). Exclude it from the bundle — the worker builds its own env.
        (bundle / ".gitignore").write_text(".venv/\n")
        bundle_request = bundle / resurvey.REQUEST_FILENAME
        bundle_request.write_text(request.model_dump_json(indent=2) + "\n")
        run_resurvey(execution, bundle_request, bundle, report_ref)
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(bundle)], cwd=checkout, check=True)
    report_ref = ArtifactRef(uri=report_ref.uri, sha256=file_sha256(StoragePath(report_ref.uri)))
    resurveyed = read_ref(report_ref)["outputs"]
    fingerprint = FingerprintReference(
        uri=resurveyed["survey"]["uri"],
        sha256=resurveyed["survey"]["sha256"],
        input_sha256=canonical_sha256(fingerprint_input(declaration).model_dump(mode="json")),
    )
    return {
        "fingerprint-reference": seal_manifest(
            fingerprint.model_dump(mode="json"), prefix_join(output_root, "fingerprint-reference.json")
        ),
        "locators": ArtifactRef.model_validate(resurveyed["locators"]),
    }


def _discard_landing_commit(checkout: Path, execution: IngestExecution) -> None:
    """Reset the landing worktree to its base revision and rebase onto the moved tip.

    ``git reset --hard`` leaves UNTRACKED files alone, and a discarded staging
    attempt writes untracked artifacts — the source registration, the license
    receipt, the retirement record, the supersession record, the dedup pointer.
    A later catalog snapshot inside this worktree (the resurvey request) reads
    the registration through ``all_sources`` and projects the QUALIFIED
    declaration, whose fingerprint input differs from the registry map's
    pre-qualification row: the resurvey then fails its own staleness gate
    (``fingerprint task input is stale``). Clean the worktree's untracked files
    so a discarded attempt leaves no trace a later attempt can read.
    """
    subprocess.run(["git", "reset", "--hard", execution.source_revision], cwd=checkout, check=True)
    subprocess.run(["git", "clean", "-fdq"], cwd=checkout, check=True)
    subprocess.run(["git", "rebase", "origin/atlas-env-audit"], cwd=checkout, check=True)


def commit_qualification(execution: IngestExecution, report: ArtifactRef, checkout: Path, landing_log: Path) -> str:
    expected = None
    overrides = None
    for _attempt in range(RACE_ATTEMPTS):
        try:
            proposal, registry_proposal, changed = stage_qualification(
                execution, report, checkout, expected=expected, overrides=overrides
            )
        except ValueError as error:
            if not any(marker in str(error) for marker in STAGING_RACE_MARKERS):
                raise
            # The fingerprint refresh raced the moved pointers during staging:
            # discard the attempt, resurvey against the refreshed head, retry.
            _discard_landing_commit(checkout, execution)
            overrides = _resurvey_on_race(execution, report, checkout)
            expected = pointers_at_revision(checkout, "HEAD")
            continue
        subprocess.run(["./infra/pre-commit.py", "--fix", *map(str, changed)], cwd=checkout, check=True)
        subprocess.run(["git", "add", "--", *map(str, changed)], cwd=checkout, check=True)
        subprocess.run(
            ["git", "commit", "-m", "Register a measured Atlas source qualification"], cwd=checkout, check=True
        )
        check = (
            "uv run --no-sync python -m experiments.post_training.task_curation.ingest_stages.landing "
            f"--check --base-ref origin/atlas-env-audit --proposal {proposal.as_posix()}"
        )
        tests = (
            "uv run --no-sync pytest -q experiments/post_training/task_curation/tests/test_catalog.py "
            "experiments/post_training/task_curation/tests/test_catalog_publication.py"
        )
        result = subprocess.run(
            [
                str(Path.home() / ".local/bin/atlas-push"),
                "--registry-update",
                proposal.as_posix(),
                "--test",
                f"{check} && {tests}",
                "--waivers",
                "experiments/post_training/task_curation/declaration-projection-waivers.json",
                "--registry-update",
                registry_proposal.as_posix(),
                "--who",
                "atlas-ingest",
                "--what",
                "Register measured source qualification",
            ],
            cwd=checkout,
            env={**os.environ, "ATLAS_PUSH_LOG": str(landing_log)},
            check=False,
            capture_output=True,
            text=True,
        )
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
        if result.returncode == 0:
            revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            rederive_claim_retirement(execution, revision, checkout)
            return revision
        if result.returncode == PUSH_FREEZE_EXIT:
            # The coordinator's freeze sentinel refused the push before its lock:
            # nothing landed and the worktree keeps its complete sealed commit.
            # The driver records the typed hold and exits cleanly — retrying is
            # the freeze's owner's decision, never this loop's.
            raise LandingHeld(_freeze_reason(result.stderr))
        raced = result.returncode in (REBASE_CONFLICT_EXIT, REGISTRY_RACE_EXIT) or any(
            marker in (result.stdout + result.stderr) for marker in RACE_MARKERS
        )
        if not raced:
            print(result.stdout, end="")
            print(result.stderr, end="", file=sys.stderr)
            raise SystemExit(result.returncode)
        # The race path: the pointers moved while the gates ran. Discard the commit,
        # re-run the overlap survey against the refreshed head, rebuild the proposal.
        _discard_landing_commit(checkout, execution)
        overrides = _resurvey_on_race(execution, report, checkout)
        expected = pointers_at_revision(checkout, "HEAD")
    raise LandingRaceExceeded(
        f"the registry pointers moved through {RACE_ATTEMPTS} landing attempts; the landing needs a fresh base"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True)
    parser.add_argument("--base-ref", required=True)
    parser.add_argument("--proposal", type=Path, required=True)
    args = parser.parse_args()
    check_landing(Path(__file__).resolve().parents[4], args.base_ref, args.proposal)


if __name__ == "__main__":
    main()
