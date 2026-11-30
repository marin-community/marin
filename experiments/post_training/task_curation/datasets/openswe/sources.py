# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The pinned OpenSWE keep-only population the dedicated profile converts.

Ruling 48 (user 2026-11-17) lifted the OpenSWE license ban for one pin: the
permissive-license keep partition, built as a NEW private release from the
base-commit license verification (coordinator rulings 2026-11-26 5:16/5:25 AM).
The keep-only release is the admission boundary: every row carries its license
partition evidence verbatim, and rows outside it never convert.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

LOGGER = logging.getLogger(__name__)

UPSTREAM_DATASET = "GAIR/OpenSWE"
UPSTREAM_REVISION = "a8db93af5335df2c8baac0cd1ff367e4d475d3d7"
KEEP_RELEASE_REPO = "open-athena/openswe-oss-keep-only-20261126a"
KEEP_RELEASE_REVISION = "20a87df9d9baddf70572d7f0d236b31e46e1384e"
KEEP_RELEASE_ROWS = "openswe_oss-keep-only.jsonl"
KEEP_RELEASE_MANIFEST = "manifest.json"
PINNED_POPULATION = 21137


@dataclass(frozen=True)
class OpenSweRow:
    """One keep-only row: the upstream record plus its license partition evidence."""

    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    patch: str
    test_patch: str
    eval_script: str
    dockerfile: str
    image_name: str
    license_partition: dict


def _keep_release_rows_filename(manifest: dict) -> str:
    """The release's rows file: the manifest's own source file, the oss file by default."""
    source_file = manifest.get("source_file")
    if not source_file:
        return KEEP_RELEASE_ROWS
    return f"{str(source_file).removesuffix('.jsonl')}-keep-only.jsonl"


def keep_release_rows(
    release_dir: str | None = None,
    *,
    repo: str = KEEP_RELEASE_REPO,
    revision: str = KEEP_RELEASE_REVISION,
    pinned_population: int = PINNED_POPULATION,
) -> list[OpenSweRow]:
    """Load the keep-only population from the pinned release.

    ``release_dir`` reads a local checkout of the release (the Hub download stays
    the default). ``repo``/``revision``/``pinned_population`` select the release
    pin and the population the licence verification binds — the openswe_oss
    keep-only release by default, the sibling source file's release by explicit
    argument. The manifest's row count must match the pinned population and the
    loaded rows must match it too: the license verification binds this exact
    population, so a changed release fails instead of converting. The rows file
    derives from the manifest's own source file.
    """
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    if release_dir is not None:
        root = Path(release_dir)
        manifest = json.loads((root / KEEP_RELEASE_MANIFEST).read_text())
        rows_path = root / _keep_release_rows_filename(manifest)
    else:
        manifest = json.loads(
            Path(hf_hub_download(repo, KEEP_RELEASE_MANIFEST, repo_type="dataset", revision=revision)).read_text()
        )
        rows_path = Path(
            hf_hub_download(repo, _keep_release_rows_filename(manifest), repo_type="dataset", revision=revision)
        )
    recorded = manifest.get("rows")
    if recorded != pinned_population:
        raise ValueError(
            f"The keep-only release manifest records {recorded} rows; the pinned population is {pinned_population}"
        )
    rows: list[OpenSweRow] = []
    seen: set[str] = set()
    with rows_path.open() as stream:
        for line in stream:
            payload = json.loads(line)
            instance_id = payload["instance_id"]
            if instance_id in seen:
                raise ValueError(f"Duplicate keep-only instance_id: {instance_id}")
            seen.add(instance_id)
            rows.append(
                OpenSweRow(
                    instance_id=instance_id,
                    repo=payload["repo"],
                    base_commit=payload["base_commit"],
                    problem_statement=payload["problem_statement"],
                    # The sibling source file's rows carry no gold or test patch: the
                    # grader classification treats an empty patch as no golden apply.
                    patch=payload.get("patch", ""),
                    test_patch=payload.get("test_patch", ""),
                    eval_script=payload["eval_script"],
                    dockerfile=payload["Dockerfile"],
                    image_name=payload["image_name"],
                    license_partition=payload["license_partition"],
                )
            )
    if len(rows) != pinned_population:
        raise ValueError(f"The keep-only release carries {len(rows)} rows; the pinned population is {pinned_population}")
    LOGGER.info("keep-only population loaded: %d rows", len(rows))
    return rows
