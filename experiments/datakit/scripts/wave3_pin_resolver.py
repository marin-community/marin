# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve the repaired pin each first-party SFT export must move to before it registers.

The 140 `penfever-traces/*` exports and `glm-5.2-kernelgym-rollouts` were pinned before
their cards declared OpenMDW 1.1, so each needs a revision whose card states the license
and ships the canonical LICENSE. For every source this prints the current pin, the default
branch's head, whether that head carries the license, whether the row files changed
between the two commits, and the row file count so a re-download is bounded.
"""

import argparse
import json
from typing import Any

from huggingface_hub import HfApi
from marin.datakit.sft_sources import all_sft_sources, primary_source_pin

LICENSE_TOKEN = "openmdw-1.1"
LICENSE_FILE = "LICENSE"
ROW_SUFFIXES = (".parquet", ".jsonl", ".jsonl.gz", ".jsonl.zst")


def repo_files(api: HfApi, repo: str, revision: str) -> dict[str, int]:
    """The row files a revision holds with their sizes, so two revisions can be compared."""
    info = api.repo_info(repo, repo_type="dataset", revision=revision, files_metadata=True)
    return {
        sibling.rfilename: sibling.size or 0
        for sibling in info.siblings or ()
        if sibling.rfilename.endswith(ROW_SUFFIXES)
    }


def card_license(api: HfApi, repo: str, revision: str) -> dict[str, Any]:
    """What the card at one revision declares about its license."""
    files = {
        sibling.rfilename
        for sibling in api.repo_info(repo, repo_type="dataset", revision=revision, files_metadata=True).siblings or ()
    }
    found: dict[str, Any] = {"license_file": LICENSE_FILE in files}
    if "README.md" not in files:
        found["license_lines"] = []
        return found
    text = api.hf_hub_download(repo, "README.md", repo_type="dataset", revision=revision)
    with open(text, encoding="utf-8", errors="replace") as handle:
        front = handle.read(4000)
    found["license_lines"] = [line.strip() for line in front.splitlines() if line.strip().lower().startswith("license")]
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources", nargs="*", help="Registry sources; defaults to every first-party export awaiting a pin move"
    )
    args = parser.parse_args(argv)
    api = HfApi()
    sources = all_sft_sources()
    names = args.sources or [
        name for name in sorted(sources) if name.startswith("penfever-traces/") or name == "glm-5.2-kernelgym-rollouts"
    ]
    for name in names:
        pin = primary_source_pin(name)
        row: dict[str, Any] = {"registry_source": name, "pin": pin}
        if pin is None:
            row["error"] = "no pinned dataset"
            print("PENFEVER-PIN " + json.dumps(row, sort_keys=True), flush=True)
            continue
        repo, revision = pin
        try:
            head = api.repo_info(repo, repo_type="dataset").sha
            row["head"] = head
            row["moved"] = head != revision
            row["head_card"] = card_license(api, repo, head)
            row["declares_openmdw"] = any(
                LICENSE_TOKEN in line.lower().replace("_", "-") for line in row["head_card"]["license_lines"]
            )
            before = repo_files(api, repo, revision)
            after = repo_files(api, repo, head)
            row["row_files_before"] = before
            row["row_files_changed"] = before != after
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
        print("PENFEVER-PIN " + json.dumps(row, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
