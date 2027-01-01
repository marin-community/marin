# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Declare the OpenMDW 1.1 licence on every first-party Datakit SFT export, in region.

A first-party export (Marin, Open Athena, ``marin-community``) is ours to license, so a
card that states no licence is a repair item, never doubt: the repository gains
``license: openmdw-1.1`` in its card's YAML front matter and the canonical OpenMDW 1.1
LICENSE file. The repair is idempotent, keeps a card that already declares the licence
untouched, and refuses to overwrite a licence the card already states.

Leave every repository registered by this run as ``Pending`` in the registry: the pin the
source's download step reads still carries the old card, so the recorded licence is the
card's new commit until that pin moves.

Run beside the Hub on ``cw-us-east-02a`` with the ``hf-write`` secret reference.
"""

import argparse
import hashlib
import json
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from huggingface_hub import CommitInfo, CommitOperationAdd, HfApi
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError, RepositoryNotFoundError
from marin.datakit.sft_sources import all_sft_sources, first_party_sft_repair, primary_source_pin
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import get_secret

DEFAULT_OUT = "s3://marin-us-east-02a/marin/scratch/atlas-manager/sft-251-backfill/20261229/openmdw-card-repair.json"
ROW_PREFIX = "REPAIR-ROW "
SUMMARY_PREFIX = "REPAIR-SUMMARY "

OPENMDW_LICENSE_ID = "openmdw-1.1"
OPENMDW_LICENSE_URL = "https://raw.githubusercontent.com/OpenMDW/OpenMDW/main/1.1/LICENSE.OpenMDW-1.1"
OPENMDW_LICENSE_SHA256 = "2ab44b68365473c112f5092211a38f231cb23e50de68b75a13369adbd76a74df"
"""The canonical OpenMDW 1.1 text's digest, the same instrument the Hero model export publishes."""

CARD_FILENAME = "README.md"
LICENSE_FILENAME = "LICENSE"
FRONT_MATTER_DELIMITER = "---"
LICENSE_KEY = "license:"
COMMIT_MESSAGE = "Declare the first-party OpenMDW 1.1 dataset licence"
WRITE_TOKEN_NAMES = ("HF_RESTRICTED_WRITE_TOKEN", "HF_TOKEN")
COMMIT_ATTEMPTS = 5
COMMIT_RETRY_SECONDS = 60.0


class RepairStatus(StrEnum):
    """What one repository's repair did, as the run's record states it."""

    REPAIRED = "repaired"
    ALREADY_DECLARED = "already_declared"
    MISSING_REPOSITORY = "missing_repository"
    LICENSE_CONFLICT = "license_conflict"
    FAILED = "failed"


@dataclass(frozen=True)
class RepairTarget:
    """One repository a first-party export's own pin names, with the sources that read it."""

    repository: str
    sources: tuple[str, ...]


def repair_targets() -> list[RepairTarget]:
    """Every repository a first-party SFT export pins, grouped so one repository commits once."""
    grouped: dict[str, list[str]] = {}
    for name in sorted(all_sft_sources()):
        if first_party_sft_repair(name) is None:
            continue
        pin = primary_source_pin(name)
        if pin is None:
            raise ValueError(f"A first-party SFT export names no pinned repository: {name}")
        grouped.setdefault(pin[0], []).append(name)
    return [RepairTarget(repository, tuple(sources)) for repository, sources in sorted(grouped.items())]


def licensed_card(text: str | None) -> str:
    """The card with ``license: openmdw-1.1`` in its YAML front matter.

    An empty or missing card becomes one that declares only the licence. A card that
    already declares it is returned unchanged, and a card that declares a different
    licence raises, because a first-party repair never overwrites stated terms.
    """
    licence_line = f"{LICENSE_KEY} {OPENMDW_LICENSE_ID}"
    if text is None or not text.strip():
        return f"{FRONT_MATTER_DELIMITER}\n{licence_line}\n{FRONT_MATTER_DELIMITER}\n"
    lines = text.split("\n")
    if lines[0].strip() != FRONT_MATTER_DELIMITER:
        return f"{FRONT_MATTER_DELIMITER}\n{licence_line}\n{FRONT_MATTER_DELIMITER}\n\n{text}"
    close = next(
        (index for index, line in enumerate(lines[1:], start=1) if line.strip() == FRONT_MATTER_DELIMITER), None
    )
    if close is None:
        raise ValueError("The card's YAML front matter is unterminated")
    for line in lines[1:close]:
        stated = line.strip()
        if not stated.lower().startswith(LICENSE_KEY):
            continue
        declared = stated.partition(":")[2].strip().strip("\"'").lower()
        if declared == OPENMDW_LICENSE_ID:
            return text
        raise ValueError(f"The card declares another licence: {declared}")
    return "\n".join([lines[0], licence_line, *lines[1:]])


def openmdw_license_text() -> str:
    """The canonical OpenMDW 1.1 text, refused unless it hashes to the published instrument."""
    with urllib.request.urlopen(OPENMDW_LICENSE_URL, timeout=60) as response:
        payload = response.read()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != OPENMDW_LICENSE_SHA256:
        raise ValueError(f"The OpenMDW 1.1 text at {OPENMDW_LICENSE_URL} hashes to {digest}")
    return payload.decode("utf-8")


def write_token() -> str:
    """The token the ``hf-write`` secret reference mounts, under either key name."""
    for name in WRITE_TOKEN_NAMES:
        value = get_secret(name)
        if value:
            return value
    raise RuntimeError(f"No Hugging Face write token among {', '.join(WRITE_TOKEN_NAMES)}")


def read_repository_file(api: HfApi, repository: str, filename: str, token: str) -> bytes | None:
    """One file at the repository's default branch, or ``None`` when the repository holds no such file."""
    try:
        path = api.hf_hub_download(repository, filename, repo_type="dataset", token=token)
    except EntryNotFoundError:
        return None
    return Path(path).read_bytes()


def commit_with_retry(api: HfApi, repository: str, operations: list[CommitOperationAdd], token: str) -> CommitInfo:
    """Commit the repair, retrying the Hub's commit quotas with exponential backoff."""
    for attempt in range(COMMIT_ATTEMPTS):
        try:
            return api.create_commit(
                repo_id=repository,
                repo_type="dataset",
                operations=operations,
                commit_message=COMMIT_MESSAGE,
                token=token,
            )
        except HfHubHTTPError:
            if attempt + 1 == COMMIT_ATTEMPTS:
                raise
            time.sleep(COMMIT_RETRY_SECONDS * 2**attempt)
    raise AssertionError("unreachable: the last commit attempt returns or raises")


def repair_repository(api: HfApi, target: RepairTarget, license_text: str, token: str) -> dict[str, Any]:
    """Declare the licence on one repository, recording what the repair found and committed."""
    row: dict[str, Any] = {
        "repository": target.repository,
        "canonical_repository": None,
        "sources": list(target.sources),
        "status": None,
        "files": [],
        "commit": None,
        "error": None,
    }
    try:
        info = api.dataset_info(target.repository, token=token)
    except RepositoryNotFoundError as error:
        row["status"] = RepairStatus.MISSING_REPOSITORY.value
        row["error"] = f"{type(error).__name__}: {error}"
        return row
    except HfHubHTTPError as error:
        row["status"] = RepairStatus.FAILED.value
        row["error"] = f"{type(error).__name__}: {error}"
        return row
    canonical = str(info.id)
    row["canonical_repository"] = canonical
    try:
        card = read_repository_file(api, canonical, CARD_FILENAME, token)
        existing_license = read_repository_file(api, canonical, LICENSE_FILENAME, token)
        operations: list[CommitOperationAdd] = []
        card_text = None if card is None else card.decode("utf-8")
        repaired_card = licensed_card(card_text)
        if repaired_card != card_text:
            operations.append(
                CommitOperationAdd(path_in_repo=CARD_FILENAME, path_or_fileobj=repaired_card.encode("utf-8"))
            )
            row["files"].append(CARD_FILENAME)
        if existing_license is None:
            operations.append(
                CommitOperationAdd(path_in_repo=LICENSE_FILENAME, path_or_fileobj=license_text.encode("utf-8"))
            )
            row["files"].append(LICENSE_FILENAME)
        elif hashlib.sha256(existing_license).hexdigest() != OPENMDW_LICENSE_SHA256:
            row["status"] = RepairStatus.LICENSE_CONFLICT.value
            row["error"] = "The repository's LICENSE file is not the canonical OpenMDW 1.1 text"
            return row
        if not operations:
            row["status"] = RepairStatus.ALREADY_DECLARED.value
            return row
        commit = commit_with_retry(api, canonical, operations, token)
        row["status"] = RepairStatus.REPAIRED.value
        row["commit"] = commit.oid
        return row
    except ValueError as error:
        row["status"] = RepairStatus.LICENSE_CONFLICT.value
        row["error"] = str(error)
        return row
    except (HfHubHTTPError, OSError) as error:
        row["status"] = RepairStatus.FAILED.value
        row["error"] = f"{type(error).__name__}: {error}"
        return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument(
        "--dry-run", action="store_true", help="Print each target and the card it would publish, committing nothing."
    )
    args = parser.parse_args(argv)

    targets = repair_targets()
    if len({target.repository for target in targets}) != len(targets):
        raise ValueError("A repair target is listed twice")
    if args.dry_run:
        for target in targets:
            print(
                ROW_PREFIX
                + json.dumps(
                    {
                        "repository": target.repository,
                        "sources": list(target.sources),
                        "card": licensed_card(None),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        print(SUMMARY_PREFIX + json.dumps({"targets": len(targets)}, sort_keys=True), flush=True)
        return 0

    license_text = openmdw_license_text()
    token = write_token()
    api = HfApi(token=token)
    rows = [repair_repository(api, target, license_text, token) for target in targets]
    for row in rows:
        print(ROW_PREFIX + json.dumps(row, sort_keys=True), flush=True)

    summary = {
        "targets": len(rows),
        "sources": sum(len(row["sources"]) for row in rows),
        "statuses": dict(Counter(row["status"] for row in rows)),
        "failures": {row["repository"]: row["error"] for row in rows if row["status"] == RepairStatus.FAILED.value},
    }
    print(SUMMARY_PREFIX + json.dumps(summary, sort_keys=True), flush=True)

    destination = StoragePath(args.out)
    destination.parent.mkdirs()
    destination.write_text(
        json.dumps(
            {
                "license_id": OPENMDW_LICENSE_ID,
                "license_sha256": OPENMDW_LICENSE_SHA256,
                "canonical_url": OPENMDW_LICENSE_URL,
                "summary": summary,
                "rows": rows,
            },
            indent=1,
            sort_keys=True,
        )
        + "\n"
    )
    print(SUMMARY_PREFIX + args.out, flush=True)
    return 1 if summary["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
