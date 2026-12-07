# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconcile the retirement ledger with landed repair admissions.

The 2026-12-01 repair landings retired the sources' manual exclusion claims and
registered repair admissions — the rows became Available — but the ledger pointer
(``retired-inventory-only.json``) still names a registry revision that lists
them ``retired_admission_check``. The repair workflow stages the claims document
and the admission registry in one landing, but the ledger is a separate archive
document whose pointer only moves when something re-stages it, so a repair that
does not re-convert the source leaves the ledger stale. Every reader of
``retired_admission_source_ids()`` then refuses the now-qualified source.

This command re-stages the ledger with the repaired rows' entries dropped — the
same rows the repair admission superseded — through the standard registry append
(``archive_registry_documents``), re-pins the in-repo pointer, and lands through
atlas-push. The repair admission's own registry reference authorizes the change:
each named row must carry a landed repair admission (a
``claim_retirements`` record whose receipt anchor names it), and a row without
one is refused — hand edits to the registry are forbidden, and this transition is
the workflow.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

from experiments.post_training.task_curation.claim_retirement import RECORD_DIRECTORY
from experiments.post_training.task_curation.registry import (
    RegistryReference,
    archive_registry_documents,
    read_registry_document,
)

LEDGER_RELPATH = Path("experiments/post_training/task_curation/retired-inventory-only.json")
ATLAS_PUSH = str(Path.home() / ".local/bin/atlas-push")
RECONCILIATION_TEST_COMMAND = (
    "uv run --no-sync pytest -o addopts='' -n 2 "
    "experiments/post_training/task_curation/tests/test_ledger_reconciliation.py "
    "experiments/post_training/task_curation/tests/test_claim_retirement.py"
)
STATUS_EXTRAS_OUTPUT = "infra/marina/apps/rl_data_catalog/dist/measurements/source-status-extras.json"


def repair_admitted_source_ids(checkout: Path) -> dict[str, RegistryReference]:
    """Every source whose landed claim retirement cites a repair admission."""
    admitted: dict[str, RegistryReference] = {}
    for record_path in sorted((checkout / RECORD_DIRECTORY).glob("*.json")):
        document = json.loads(record_path.read_text())
        if document.get("kind") != "atlas-repair-claim-retirement-v1":
            continue
        reference = RegistryReference.model_validate(document["repair_admission"])
        admitted[document["source_id"]] = reference
    return admitted


def reconcile_ledger(
    checkout: Path,
    source_ids: tuple[str, ...],
    *,
    repo: str,
    parent_revision: str,
) -> dict:
    """Re-stage the ledger without the repaired rows; fail closed on a row with no repair admission.

    Returns the staged-update summary (the dropped rows and the remaining
    entries) without landing: the caller archives the updated ledger and lands
    the pointer re-pin through atlas-push.
    """
    pointer = RegistryReference.model_validate_json((checkout / LEDGER_RELPATH).read_bytes())
    ledger = read_registry_document(pointer)
    admitted = repair_admitted_source_ids(checkout)
    entries = ledger["entries"]
    by_id = {entry["id"]: entry for entry in entries}
    unknown = [source_id for source_id in source_ids if source_id not in by_id]
    if unknown:
        raise ValueError(f"The ledger carries no rows for: {unknown}")
    unauthorized = [
        source_id for source_id in source_ids if by_id[source_id].get("disposition") != "retired_admission_check"
    ]
    if unauthorized:
        raise ValueError(f"Only retired_admission_check rows reconcile; these do not: {unauthorized}")
    missing_admission = [source_id for source_id in source_ids if source_id not in admitted]
    if missing_admission:
        raise ValueError(
            "No landed repair admission cites these rows; reconcile them through their "
            f"qualification workflow first: {missing_admission}"
        )
    dropped = {source_id: admitted[source_id] for source_id in source_ids}
    remaining = [entry for entry in entries if entry["id"] not in set(source_ids)]
    staged = {
        "kind": "atlas-retirement-ledger-reconciliation-v1",
        "dropped": dropped,
        "remaining_entries": len(remaining),
    }
    return {
        "staged": staged,
        "remaining": remaining,
        "pointer": pointer,
        "parent_revision": parent_revision,
        "repo": repo,
    }


def land_reconciliation(checkout: Path, who: str) -> None:
    """Regenerate the status extras and land the pointer re-pin through atlas-push."""
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            "-m",
            "experiments.post_training.task_curation.source_status",
            "--output",
            STATUS_EXTRAS_OUTPUT,
        ],
        cwd=checkout,
        check=True,
    )
    subprocess.run(["git", "add", str(LEDGER_RELPATH), STATUS_EXTRAS_OUTPUT], cwd=checkout, check=True)
    subprocess.run(
        [
            "git",
            "commit",
            "-m",
            "Reconcile the retirement ledger with the landed repair admissions",
        ],
        cwd=checkout,
        check=True,
    )
    subprocess.run(
        [
            ATLAS_PUSH,
            "--waivers",
            "experiments/post_training/task_curation/declaration-projection-waivers.json",
            "--test",
            RECONCILIATION_TEST_COMMAND,
            "--who",
            who,
            "--what",
            "Retirement-ledger reconciliation: repair-admitted rows leave the retired set",
        ],
        cwd=checkout,
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-id", action="append", required=True)
    parser.add_argument("--who", required=True, help="The submitting session id for the landing record")
    parser.add_argument("--repo", default="open-athena/marin-rl-data-atlas-registry")
    parser.add_argument(
        "--parent-revision",
        help="The registry head to append under; defaults to the registry's live main head",
    )
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--dry-run", action="store_true", help="Print the reconciliation without landing")
    args = parser.parse_args()
    parent_revision = (
        args.parent_revision or HfApi().repo_info(repo_id=args.repo, repo_type="dataset", revision="main").sha
    )
    result = reconcile_ledger(
        args.checkout,
        tuple(args.source_id),
        repo=args.repo,
        parent_revision=parent_revision,
    )
    if args.dry_run:
        print(json.dumps(result["staged"], indent=2, default=str))
        return
    with tempfile.TemporaryDirectory(prefix="atlas-ledger-reconcile-") as temporary:
        staged_root = Path(temporary) / "staged"
        references_root = Path(temporary) / "references"
        staged_root.mkdir(parents=True)
        ledger_target = staged_root / LEDGER_RELPATH
        ledger_target.parent.mkdir(parents=True)
        ledger_target.write_text(json.dumps({"entries": result["remaining"]}, indent=2, sort_keys=True) + "\n")
        commit = archive_registry_documents(
            staged_root,
            references_root,
            repo=result["repo"],
            parent_revision=result["parent_revision"],
            commit_message="Drop the repair-admitted rows from the retirement ledger",
        )
        reference = json.loads((references_root / LEDGER_RELPATH).read_text())
        target = args.checkout / LEDGER_RELPATH
        target.write_text(json.dumps(reference, indent=2, sort_keys=True) + "\n")
        land_reconciliation(args.checkout, args.who)
        print(json.dumps({"commit": commit, "reference": reference, **result["staged"]}, indent=2))


if __name__ == "__main__":
    main()
