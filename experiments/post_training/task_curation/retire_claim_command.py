# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Retire one superseded claim row beside a landed closure through the workflow.

The offline command for the coordinator-ruled closure-cited retirement (ruling
``ab9398a1``, 2026-11-30): a source whose ``duplicate-of-source`` closure
stands may still carry an older ``execution-requirement-missing`` row from the
diagnosis that preceded the closure. The closure receipt already proves the
population never ships, so the older row retires citing it — the claims
document loses exactly that reason, the closure row stays, and a
content-addressed decision records the retirement. The landing regenerates
the source-status extras (the claims rows drive the projection) and lands
through atlas-push, never a hand edit.
"""

import argparse
import subprocess
from pathlib import Path

from finestore.rl.status_taxonomy import ExclusionReason

from experiments.post_training.task_curation.claim_retirement import retire_claim_against_closure
from experiments.post_training.task_curation.exclusion_registry import manual_exclusion_claims

CLAIMS_DOCUMENT_PATH = "experiments/post_training/task_curation/datasets/exclusion_claims.json"
RETIREMENTS_DIRECTORY = "experiments/post_training/task_curation/datasets/claim_retirements"
STATUS_EXTRAS_OUTPUT = "infra/marina/apps/rl_data_catalog/dist/measurements/source-status-extras.json"
ATLAS_PUSH = str(Path.home() / ".local/bin/atlas-push")

RETIREMENT_TEST_COMMAND = (
    "uv run --no-sync pytest "
    "experiments/post_training/task_curation/tests/test_claim_retirement.py "
    "experiments/post_training/task_curation/tests/test_claim_retirement_cli.py"
)


def land_retirement(checkout: Path, source_id: str, who: str, retired_reason: ExclusionReason) -> None:
    """Regenerate the status extras and land the retirement through atlas-push."""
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
    subprocess.run(
        ["git", "add", CLAIMS_DOCUMENT_PATH, STATUS_EXTRAS_OUTPUT, RETIREMENTS_DIRECTORY],
        cwd=checkout,
        check=True,
    )
    short = source_id.rsplit("/", 1)[-1].rsplit("__", 1)[-1]
    subprocess.run(
        [
            "git",
            "commit",
            "-m",
            f"Retire {short}'s superseded {retired_reason.value} claim beside its landed closure",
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
            RETIREMENT_TEST_COMMAND,
            "--who",
            who,
            "--what",
            f"Closure-cited retirement of {source_id}'s superseded {retired_reason.value} claim",
        ],
        cwd=checkout,
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-id", required=True)
    parser.add_argument(
        "--reason",
        required=True,
        type=lambda value: ExclusionReason(value),
        help="The superseded reason to retire (the closure row stays)",
    )
    parser.add_argument("--who", required=True, help="The submitting session id for the landing record")
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--dry-run", action="store_true", help="Print the retirement without landing")
    args = parser.parse_args()
    if args.dry_run:
        claims = manual_exclusion_claims(args.source_id)
        print(f"{args.source_id} carries:")
        for claim in claims:
            print(f"  {claim.reason.value}")
        return
    record = retire_claim_against_closure(
        args.checkout, args.source_id, args.reason, closure_reason=ExclusionReason.DUPLICATE_OF_SOURCE
    )
    if record is None:
        raise SystemExit(f"{args.source_id} carries no claims row; nothing to retire")
    land_retirement(args.checkout, args.source_id, args.who, args.reason)
    print(record.digest)


if __name__ == "__main__":
    main()
