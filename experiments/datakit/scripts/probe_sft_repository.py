# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print whether each pinned SFT repository exists and what its card declares.

An unreadable repository (404, gated, moved revision) is a result row, not a failure,
so one missing repository does not hide the state of its siblings.
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi


def probe(api: HfApi, repository: str, revision: str | None) -> dict:
    row: dict = {"repository": repository, "revision": revision}
    try:
        info = api.dataset_info(repository, revision=revision or None, files_metadata=False)
        names = [sibling.rfilename for sibling in getattr(info, "siblings", None) or []]
        row.update(
            {
                "canonical_repository": str(getattr(info, "id", repository)),
                "sha": getattr(info, "sha", None),
                "gated": bool(getattr(info, "gated", False)),
                "private": bool(getattr(info, "private", False)),
                "card_data": info.card_data,
                "file_count": len(names),
                "parquet_files": [name for name in names if name.endswith(".parquet")][:8],
                "first_files": names[:12],
            }
        )
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {str(error)[:500]}"
    try:
        path = api.hf_hub_download(repository, "README.md", repo_type="dataset", revision=revision or None)
        row["readme_head"] = Path(path).read_text(encoding="utf-8", errors="replace")[:1600]
    except Exception as error:
        row["readme_error"] = f"{type(error).__name__}: {str(error)[:300]}"
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repositories", nargs="+", required=True, help="Pinned repositories as repo or repo@revision")
    args = parser.parse_args(argv)
    api = HfApi()
    for spec in args.repositories:
        repository, _, revision = spec.partition("@")
        print(json.dumps(probe(api, repository, revision or None), default=str, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
