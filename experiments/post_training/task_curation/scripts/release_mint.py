# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project a curation normalize output into a release task envelope.

The curation driver writes converted rows as ``normalize/part-*.parquet`` carrying the
task's JSON bytes and upstream provenance. The RL pool build consumes a release
``tasks.parquet`` whose rows carry ``{id, path, task_spec, task_sha256, runtime}``.
This projection is pure: it copies each converted task's JSON bytes verbatim, and for
every row whose upstream locator exists in the pinned parent release it takes ``path``
and ``runtime`` from that parent row (unchanged fields keep the parent's bytes) and
records the parent-to-released hash lineage. The manifest reports the row-set
difference and which TaskSpec fields changed per matched instance.

``--retained-drops`` re-applies an upstream retained release's TRAIN filter: the
combined-drops parquet of ``{task_id, reasons}`` rows that release recorded. The
retained pipeline's task ids are rebuilt from each upstream locator with
``--retained-importer`` (the importer revision the retained release recorded), so the
join stays on identity rather than text. Dropped locators are excluded from the
release and recorded under ``retained_drops`` with their reasons, beside the
conversion's own rejections. A drop named for a row the conversion already rejected
is kept out of ``retained_drops.dropped`` and listed only under
``already_rejected_by_conversion``; its overlap is reported separately so the
counts reconcile.

No converter runs here and no row is edited; a fix belongs to the conversion recipe.

    uv run python -m experiments.post_training.task_curation.scripts.release_mint \
        --normalize s3://.../normalize \
        --parent-repo open-athena/... --parent-revision <sha> \
        --source-id Nemotron:... --recipe-version 10 --grader-version 2026.12.02.1 \
        --release-name ... --out s3://.../release \
        --retained-drops s3://.../combined-drops.parquet --retained-importer 2026.11.16.1
"""

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import Source
from taskcompendium.pipeline.conversion import task_id

LINEAGE_NAME = "identity-inventory.jsonl"
MANIFEST_NAME = "manifest.json"
TASKS_NAME = "tasks.parquet"
DIFF_DETAIL_LIMIT = 400


def normalize_files(normalize_dir: str) -> list[StoragePath]:
    """The normalize shards: files named ``part-*``; anything else in the directory is ignored."""
    files = [child for child in StoragePath(normalize_dir).ls() if child.name.startswith("part-")]
    if not files:
        raise ValueError(f"The normalize output is empty: {normalize_dir}")
    if any(not child.name.endswith(".parquet") for child in files):
        raise ValueError(f"Unexpected files beside the normalize shards: {sorted(str(f) for f in files)}")
    return sorted(files, key=str)


def normalized_rows(normalize_dir: str) -> Iterator[dict]:
    for path in normalize_files(normalize_dir):
        with path.open("rb") as handle:
            for batch in pq.ParquetFile(handle).iter_batches(batch_size=64):
                yield from batch.to_pylist()


class UpstreamLocator(NamedTuple):
    """A task's upstream provenance: dataset, revision and row locator."""

    dataset: str
    revision: str
    row: str


def locator_of(task: dict) -> UpstreamLocator:
    source = task["source"]
    return UpstreamLocator(source["dataset"], source["revision"], source["row"])


def parent_index(parent_repo: str, parent_revision: str) -> dict[UpstreamLocator, dict]:
    """Read the pinned parent release once and index its rows by upstream locator."""
    path = hf_hub_download(parent_repo, "tasks.parquet", repo_type="dataset", revision=parent_revision)
    index: dict[UpstreamLocator, dict] = {}
    for row in pq.read_table(path, columns=["task_spec", "path", "runtime", "task_sha256"]).to_pylist():
        task = json.loads(row["task_spec"])
        locator = locator_of(task)
        if locator in index:
            raise ValueError(f"The parent release repeats its upstream locator: {locator.row}")
        index[locator] = row
    return index


def retained_drop_locators(
    drops_path: str, recipe_name: str, dataset: str, revision: str, importer: str, locators: set[str]
) -> dict[str, list[str]]:
    """Resolve the retained release's drops to the upstream locators being excluded.

    Only locators present in this conversion resolve; a drop the conversion cannot
    produce stays unresolved and is reported by the caller.
    """
    with StoragePath(drops_path).open("rb") as handle:
        table = pq.read_table(handle).to_pylist()
    wanted = {row["task_id"]: list(row["reasons"] or []) for row in table}
    resolved: dict[str, list[str]] = {}
    for locator in locators:
        source = Source(dataset=dataset, revision=revision, row=locator, importer_revision=importer)
        if (drop_id := task_id(recipe_name, source)) in wanted:
            resolved[locator] = wanted.pop(drop_id)
    if wanted:
        raise ValueError(
            f"The retained drops table names {len(wanted)} task ids this conversion does not produce: "
            f"{sorted(wanted)[:5]}"
        )
    return resolved


def field_diff(parent: dict, converted: dict) -> list[tuple[str, str]]:
    """The TaskSpec fields whose values differ, with one truncated example each."""
    examples = []
    for field in sorted({*parent, *converted}):
        before, after = json.dumps(parent.get(field), sort_keys=True), json.dumps(converted.get(field), sort_keys=True)
        if before != after:
            examples.append((field, f"{before[:DIFF_DETAIL_LIMIT]} -> {after[:DIFF_DETAIL_LIMIT]}"))
    return examples


@dataclass(frozen=True)
class MintInputs:
    """Everything the projection reads before any row is examined."""

    artifact_manifest: dict
    records: list[dict]
    retained_dropped: dict[str, list[str]]
    retained_overlap: list[str]


def load_mint_inputs(args: argparse.Namespace) -> MintInputs:
    """Read the conversion's manifest, normalize shards and retained drops table.

    A drop named for a row the conversion already rejected counts as a conversion
    rejection; only rows the release would otherwise carry are excluded here, and the
    overlap is reported separately so ``rows`` reconciles with both drop lists.
    """
    artifact_manifest = json.loads((StoragePath(args.normalize).parent / MANIFEST_NAME).read_text())
    records = list(normalized_rows(args.normalize))
    retained_dropped: dict[str, list[str]] = {}
    retained_overlap: list[str] = []
    if args.retained_drops:
        converted_locators = {record["source_row"] for record in records if record["task_json"] is not None}
        resolved = retained_drop_locators(
            args.retained_drops,
            artifact_manifest["source"],
            artifact_manifest["source_dataset"],
            artifact_manifest["source_revision"],
            args.retained_importer,
            {record["source_row"] for record in records},
        )
        retained_overlap = sorted(locator for locator in resolved if locator not in converted_locators)
        retained_dropped = {locator: reasons for locator, reasons in resolved.items() if locator in converted_locators}
    return MintInputs(artifact_manifest, records, retained_dropped, retained_overlap)


@dataclass
class MintResult:
    """The projection's outputs: release rows, lineage records and the manifest."""

    rows: list[dict]
    lineage: list[dict]
    manifest: dict


def project_rows(inputs: MintInputs, parent: dict[UpstreamLocator, dict], args: argparse.Namespace) -> MintResult:
    """Project each converted row into the release envelope, taking parent path and runtime."""
    rows, lineage, unmatched, seen = [], [], [], set()
    field_counts: Counter = Counter()
    field_examples: dict[str, str] = {}
    for record in inputs.records:
        if record["task_json"] is None or record["source_row"] in inputs.retained_dropped:
            continue
        converted = json.loads(record["task_json"])
        locator = locator_of(converted)
        seen.add(locator)
        encoded = record["task_json"]
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        entry = parent.get(locator)
        if entry is None:
            unmatched.append(locator.row)
            path, runtime = locator.row, "{}"
        else:
            parent_task = json.loads(entry["task_spec"])
            path, runtime = entry["path"], entry["runtime"]
            runtime = runtime if isinstance(runtime, str) else json.dumps(runtime)
            for field, example in field_diff(parent_task, converted):
                field_counts[field] += 1
                field_examples.setdefault(field, example)
            lineage.append(
                {
                    "source_row": locator.row,
                    "parent_task_id": parent_task["id"],
                    "parent_task_sha256": entry["task_sha256"],
                    "task_sha256": digest,
                }
            )
        rows.append(
            {
                "id": converted["id"],
                "path": path,
                "task_spec": encoded,
                "task_sha256": digest,
                "runtime": runtime,
            }
        )
    manifest = {
        "release": args.release_name,
        "source_id": args.source_id,
        "recipe_version": args.recipe_version,
        "grader_version": args.grader_version,
        "parent": {"repo": args.parent_repo, "revision": args.parent_revision, "rows": len(parent)},
        "rows": len(rows),
        "row_set_diff": {
            "parent_rows": len(parent),
            "released_rows": len(rows),
            "parent_only": sorted(locator.row for locator in parent if locator not in seen),
            "converted_without_parent": sorted(unmatched),
        },
        "changed_fields": dict(field_counts),
        "changed_field_examples": field_examples,
        "conversion": {key: inputs.artifact_manifest[key] for key in ("input_rows", "converted_rows", "rejections")},
    }
    if inputs.retained_dropped or inputs.retained_overlap:
        manifest["retained_drops"] = {
            "count": len(inputs.retained_dropped),
            "reason": "retained-release lexical flag (upstream TRAIN decontamination filter)",
            "reasons": dict(Counter(reason for reasons in inputs.retained_dropped.values() for reason in reasons)),
            "dropped": sorted(inputs.retained_dropped),
            "already_rejected_by_conversion": inputs.retained_overlap,
        }
    return MintResult(rows, lineage, manifest)


def write_release(result: MintResult, out: str) -> None:
    """Write tasks.parquet, the identity inventory and the manifest."""
    destination = StoragePath(out)
    with (destination / TASKS_NAME).open("wb") as handle:
        pq.write_table(pa.Table.from_pylist(result.rows), handle, compression="zstd")
    with (destination / LINEAGE_NAME).open("wb") as handle:
        handle.write("".join(json.dumps(item, sort_keys=True) + "\n" for item in result.lineage).encode())
    with (destination / MANIFEST_NAME).open("wb") as handle:
        handle.write((json.dumps(result.manifest, indent=2) + "\n").encode())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalize", required=True, help="The conversion's normalize/ output directory")
    parser.add_argument("--parent-repo", required=True, help="The pinned parent release's dataset repo")
    parser.add_argument("--parent-revision", required=True, help="The pinned parent release's revision")
    parser.add_argument("--source-id", required=True, help="The Atlas source id the release serves")
    parser.add_argument("--recipe-version", required=True, help="The conversion recipe version")
    parser.add_argument("--grader-version", required=True, help="The grader version shipped in the rows")
    parser.add_argument("--release-name", required=True, help="The release name recorded in the manifest")
    parser.add_argument("--out", required=True, help="Output directory for tasks.parquet and its receipts")
    parser.add_argument(
        "--retained-drops",
        default=None,
        help="A retained release's combined-drops parquet ({task_id, reasons}); re-applies its TRAIN filter "
        "by excluding those upstream locators from the release",
    )
    parser.add_argument(
        "--retained-importer",
        help="The retained release's importer revision, to rebuild its task ids when --retained-drops is set",
    )
    args = parser.parse_args()
    if args.retained_drops and not args.retained_importer:
        raise ValueError("--retained-drops requires --retained-importer to rebuild the retained pipeline's task ids")
    return args


def main() -> None:
    configure_coreweave_s3()
    args = parse_args()
    inputs = load_mint_inputs(args)
    parent = parent_index(args.parent_repo, args.parent_revision)
    result = project_rows(inputs, parent, args)
    write_release(result, args.out)
    print(json.dumps({key: result.manifest[key] for key in ("rows", "changed_fields", "row_set_diff")}, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
