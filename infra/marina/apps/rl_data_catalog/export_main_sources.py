# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Export the source identities declared on origin/main for the candidate diff.

Run this script from a clean ``origin/main`` checkout so the imports resolve to
that checkout's source declarations. The candidate builder matches against the
exported ``source_id``, ``upstream_dataset``, ``upstream_url`` and ``dataset_id``.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from marin.datakit.sft_sources import all_sft_sources

from experiments.post_training.task_curation.sources import all_sources


def _step_dataset_ids(step: Any) -> set[str]:
    repos: set[str] = set()
    pending = [step]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        attrs = getattr(current, "hash_attrs", None) or {}
        repo = attrs.get("hf_dataset_id")
        if isinstance(repo, str) and repo:
            repos.add(repo)
        pending.extend(getattr(current, "deps", ()) or ())
    return repos


def declared_source_records() -> list[dict[str, str | None]]:
    """Return the RL and SFT source identities declared on origin/main."""
    records: list[dict[str, str | None]] = []
    for source in all_sources().values():
        info = source.info
        dataset = source.dataset
        records.append(
            {
                "source_id": info.id,
                "upstream_dataset": info.upstream_dataset,
                "upstream_url": info.upstream_url or (dataset.url if dataset is not None else None),
                "dataset_id": dataset.name if dataset is not None else None,
            }
        )
    for name, source in all_sft_sources().items():
        repos: set[str] = set()
        for step in source.chat_steps:
            repos |= _step_dataset_ids(step)
        if not repos:
            records.append({"source_id": name, "upstream_dataset": name, "upstream_url": None, "dataset_id": None})
            continue
        for repo in sorted(repos):
            records.append(
                {
                    "source_id": name,
                    "upstream_dataset": name,
                    "upstream_url": f"https://huggingface.co/datasets/{repo}",
                    "dataset_id": repo,
                }
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Write the declared source records here")
    args = parser.parse_args()
    records = declared_source_records()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"sources": records}, indent=1) + "\n")
    print(json.dumps({"sources": len(records), "out": str(args.out)}, indent=1))


if __name__ == "__main__":
    main()
