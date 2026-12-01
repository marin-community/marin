# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Conserve registry entry counts across a release cut.

A referenced registry document is a growing map: acknowledgements keyed by
duplicated-pair identity, license receipts keyed by source. A publish that stages
only its own rows replaces the whole file and silently erases every other
entry — the 2026-11-30 structured_outputs incident replaced a 1,022-entry
acknowledgements document with 3 before the restore. The publish site refuses an
unnamed drop; this release-audit check verifies the same invariant over the whole
cut: every key the baseline cut's pointers carried must still be carried by the
audited cut's pointers, unless the release names the key as a removal. Entries
may be re-keyed (an acknowledgement bound to population content changes its hex
key when the population changes), so a removal may only be declared for keys the
cut no longer carries; this check proves the entry conservation the v11 release
audit needs: every baseline key survives into the cut, and every declared removal
actually removes.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.post_training.task_curation.reference_data import load_referenced_json

REGISTRY_POINTERS = (
    "experiments/post_training/task_curation/datasets/derived/index.json",
    "experiments/post_training/task_curation/datasets/license_receipt_history/index.json",
    "experiments/post_training/task_curation/datasets/license_receipts/index.json",
    "experiments/post_training/task_curation/source_duplicate_acknowledgements.json",
)


def pointer_keys_at(checkout: Path, pointer: str, revision: str) -> set[str] | None:
    """Every entry key the pointer's referenced documents carried at a revision.

    Returns ``None`` when the revision's tree does not carry the pointer: the
    pointer postdates the revision, and its conservation starts at its creation.
    """
    result = subprocess.run(
        ["git", "show", f"{revision}:{pointer}"],
        cwd=checkout,
        capture_output=True,
    )
    if result.returncode != 0:
        return None
    with TemporaryDirectory(prefix="atlas-conservation-") as staging:
        staged = Path(staging) / "pointer.json"
        staged.write_bytes(result.stdout)
        try:
            return entry_keys(load_referenced_json(staged))
        except Exception as error:
            raise ValueError(f"{pointer} at {revision[:12]} did not resolve: {error}") from error


def entry_keys(documents: dict[str, object]) -> set[str]:
    """The merged key set across every referenced document."""
    keys: set[str] = set()
    for document in documents.values():
        if not isinstance(document, dict):
            raise ValueError(f"A referenced document is not a keyed map: {type(document).__name__}")
        keys.update(document)
    return keys


def pointer_keys_from_files(checkout: Path, pointer: str) -> set[str]:
    """Every entry key the checkout's working-tree pointer references."""
    return entry_keys(load_referenced_json(checkout / pointer))


def conservation_findings(
    checkout: Path,
    baseline: str,
    removals: dict[str, set[str]],
) -> list[str]:
    """Every pointer whose cut keys violate count conservation against the baseline.

    For each committed registry pointer: the cut's key set must contain every
    baseline key not named in ``removals`` (baseline - removals ⊆ cut), and the
    conservation identity must hold (baseline + additions - removals = cut).
    """
    findings: list[str] = []
    for pointer in REGISTRY_POINTERS:
        baseline_keys = pointer_keys_at(checkout, pointer, baseline)
        if baseline_keys is None:
            # The pointer postdates the baseline; its conservation starts at its
            # creation commit, so the cut is its first audited state.
            continue
        cut_keys = pointer_keys_from_files(checkout, pointer)
        removed = removals.get(pointer, set())
        missing = (baseline_keys - removed) - cut_keys
        if missing:
            preview = ", ".join(sorted(missing)[:3])
            findings.append(
                f"{pointer}: {len(missing)} baseline key(s) missing from the cut without a declared removal "
                f"(e.g. {preview})"
            )
        foreign = removed - baseline_keys
        if foreign:
            preview = ", ".join(sorted(foreign)[:3])
            findings.append(
                f"{pointer}: removals name {len(foreign)} key(s) the baseline does not carry (e.g. {preview})"
            )
        retained = removed & cut_keys
        if retained:
            preview = ", ".join(sorted(retained)[:3])
            findings.append(
                f"{pointer}: removals name {len(retained)} key(s) the cut still carries (e.g. {preview}); "
                "a declared removal must actually remove"
            )
    return findings


def read_removals_from_text(text: str) -> dict[str, set[str]]:
    """The declared removals manifest from raw JSON text: pointer path -> removed keys."""
    document = json.loads(text)
    removals: dict[str, set[str]] = {}
    for pointer, keys in document.items():
        if not isinstance(keys, list) or not all(isinstance(key, str) for key in keys):
            raise ValueError(f"Removals for {pointer} must be a list of entry keys")
        removals[pointer] = set(keys)
    unknown = set(removals) - set(REGISTRY_POINTERS)
    if unknown:
        raise ValueError(f"Removals name unknown registry pointers: {sorted(unknown)}")
    return removals


def read_removals(path: Path) -> dict[str, set[str]]:
    """The declared removals manifest: pointer path -> removed entry keys."""
    return read_removals_from_text(path.read_text())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path.cwd())
    parser.add_argument("--baseline", required=True, help="The baseline cut's git revision")
    parser.add_argument("--removals", type=Path, help="A JSON manifest of declared entry removals")
    args = parser.parse_args(argv)
    checkout = args.checkout.resolve()
    removals = read_removals(args.removals) if args.removals else {}
    try:
        findings = conservation_findings(checkout, args.baseline, removals)
    except Exception as error:
        print(f"Registry conservation gate failed: {error}", file=sys.stderr)
        return 1
    for finding in findings:
        print(finding, file=sys.stderr)
    if findings:
        print(
            f"Registry conservation gate failed: {len(findings)} finding(s); restore the entries or declare "
            "the removals in the manifest",
            file=sys.stderr,
        )
        return 1
    for pointer in REGISTRY_POINTERS:
        print(f"{pointer}: entries conserve against {args.baseline[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
