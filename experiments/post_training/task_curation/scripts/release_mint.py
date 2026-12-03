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
counts only here, never twice.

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
import shutil
import tempfile
from collections import Counter
from collections.abc import Iterator

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import Source

LINEAGE_NAME = "identity-inventory.jsonl"
MANIFEST_NAME = "manifest.json"
TASKS_NAME = "tasks.parquet"
DIFF_DETAIL_LIMIT = 400


def normalize_files(normalize_dir: str) -> list[str]:
    fs = fsspec.filesystem("s3")
    files = sorted(fs.find(normalize_dir.rstrip("/")))
    if not files:
        raise ValueError(f"The normalize output is empty: {normalize_dir}")
    if any(not name.endswith(".parquet") for name in files):
        raise ValueError(f"Unexpected files beside the normalize shards: {files}")
    return [f"s3://{name}" if not name.startswith("s3://") else name for name in files]


def normalized_rows(normalize_dir: str) -> Iterator[dict]:
    for name in normalize_files(normalize_dir):
        with fsspec.open(name) as handle:
            for batch in pq.ParquetFile(handle).iter_batches(batch_size=64):
                yield from batch.to_pylist()


def locator_of(task: dict) -> tuple[str, str, str]:
    source = task["source"]
    return (source["dataset"], source["revision"], source["row"])


def parent_index(parent_repo: str, parent_revision: str) -> dict[tuple[str, str, str], dict]:
    """Read the pinned parent release once and index its rows by upstream locator."""
    path = hf_hub_download(parent_repo, "tasks.parquet", repo_type="dataset", revision=parent_revision)
    index: dict[tuple[str, str, str], dict] = {}
    for row in pq.read_table(path, columns=["task_spec", "path", "runtime", "task_sha256"]).to_pylist():
        task = json.loads(row["task_spec"])
        locator = locator_of(task)
        if locator in index:
            raise ValueError(f"The parent release repeats its upstream locator: {locator[2]}")
        index[locator] = row
    return index


def retained_task_id(recipe_name: str, dataset: str, revision: str, locator: str, importer: str) -> str:
    """The retained pipeline's task id for one upstream locator.

    ``row_task_id`` derives the id from the recipe name and the row's full source
    provenance, so rebuilding it with the retained importer revision recovers the id
    the retained release recorded for the same upstream row.
    """
    source = Source(dataset=dataset, revision=revision, row=locator, importer_revision=importer)
    return f"{recipe_name}-{canonical_sha256(source.model_dump())}"


def _local_copy(url: str) -> str:
    """Materialize a small remote table locally, honoring configured bucket routing."""
    with fsspec.open(url) as source, tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as target:
        shutil.copyfileobj(source, target)
        return target.name


def retained_drop_locators(
    drops_path: str, recipe_name: str, dataset: str, revision: str, importer: str, locators: set[str]
) -> dict[str, list[str]]:
    """Resolve the retained release's drops to the upstream locators being excluded.

    Only locators present in this conversion resolve; a drop the conversion cannot
    produce stays unresolved and is reported by the caller.
    """
    table = pq.read_table(_local_copy(drops_path)).to_pylist()
    wanted = {row["task_id"]: list(row["reasons"] or []) for row in table}
    resolved: dict[str, list[str]] = {}
    for locator in locators:
        task_id = retained_task_id(recipe_name, dataset, revision, locator, importer)
        if task_id in wanted:
            resolved[locator] = wanted.pop(task_id)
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


def repin_image(task: dict, image: str) -> dict:
    """Move the row to the parent release's sandbox-image shape.

    The conversion advertises the agent capability and keeps the tool in
    ``final_tools``; the published parent instead pins the sandbox image,
    declares ``required_backend: local``, and keeps the tool only as an
    interaction tool. This is the same field set the parent release carries,
    so a consumer binds the row exactly as it bound the parent.
    """
    task = json.loads(json.dumps(task))
    requirements = task["environment_requirements"]
    requirements["docker_image"] = image
    requirements["required_backend"] = "local"
    requirements["capabilities"] = []
    requirements["command_semantics"] = "linux_process"
    requirements["working_directory"] = "/workspace"
    final_tools = task.get("final_tools") or []
    interaction = list(task.get("interaction_tools") or [])
    task["interaction_tools"] = interaction + [t for t in final_tools if t not in interaction]
    task["final_tools"] = []
    return task


def main() -> None:
    configure_coreweave_s3()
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
    parser.add_argument(
        "--repin-image",
        default=None,
        help="Stamp this docker image (plus required_backend=local) into each row's environment, "
        "matching the release shape the pinned parent carries (final_tools moves to interaction_tools)",
    )
    args = parser.parse_args()

    if args.retained_drops and not args.retained_importer:
        raise ValueError("--retained-drops requires --retained-importer to rebuild the retained pipeline's task ids")

    artifact_manifest = json.loads(StoragePath(args.normalize.rsplit("/normalize", 1)[0] + "/manifest.json").read_text())
    records = list(normalized_rows(args.normalize))
    converted_records = [record for record in records if record["task_json"] is not None]
    retained_dropped = (
        retained_drop_locators(
            args.retained_drops,
            artifact_manifest["source"],
            artifact_manifest["source_dataset"],
            artifact_manifest["source_revision"],
            args.retained_importer,
            {record["source_row"] for record in records},
        )
        if args.retained_drops
        else {}
    )

    parent = parent_index(args.parent_repo, args.parent_revision)
    rows, lineage, unmatched, seen = [], [], [], set()
    field_counts, field_examples = Counter(), {}
    for record in converted_records:
        converted = json.loads(record["task_json"])
        if record["source_row"] in retained_dropped:
            continue
        if args.repin_image:
            converted = repin_image(converted, args.repin_image)
        locator = locator_of(converted)
        encoded = json.dumps(converted, sort_keys=True) if args.repin_image else record["task_json"]
        seen.add(locator)
        entry = parent.get(locator)
        parent_task, parent_row = (None, None) if entry is None else (json.loads(entry["task_spec"]), entry)
        if parent_task is None:
            unmatched.append(locator[2])
            path, runtime = locator[2], "{}"
        else:
            path, runtime = parent_row["path"], parent_row["runtime"]
            runtime = runtime if isinstance(runtime, str) else json.dumps(runtime)
            for field, example in field_diff(parent_task, converted):
                field_counts[field] += 1
                field_examples.setdefault(field, example)
            lineage.append(
                {
                    "source_row": locator[2],
                    "parent_task_id": parent_task["id"],
                    "parent_task_sha256": parent_row["task_sha256"],
                    "task_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
                }
            )
        rows.append(
            {
                "id": converted["id"],
                "path": path,
                "task_spec": encoded,
                "task_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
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
            "parent_only": sorted(locator[2] for locator in parent if locator not in seen),
            "converted_without_parent": sorted(unmatched),
        },
        "changed_fields": dict(field_counts),
        "changed_field_examples": field_examples,
        "conversion": {key: artifact_manifest[key] for key in ("input_rows", "converted_rows", "rejections")},
    }
    if retained_dropped:
        manifest["retained_drops"] = {
            "count": len(retained_dropped),
            "reason": "retained-release lexical flag (upstream TRAIN decontamination filter)",
            "reasons": dict(Counter(reason for reasons in retained_dropped.values() for reason in reasons)),
            "dropped": sorted(retained_dropped),
        }
    if args.repin_image:
        manifest["image_repin"] = {
            "image": args.repin_image,
            "shape": "docker_image + required_backend=local + capabilities=[] + final_tools->interaction_tools",
            "reason": (
                "Match the pinned parent's sandbox-image release shape (boot-probe verified); the conversion itself declares the agent capability"
            ),
        }

    fs, _, (destination,) = fsspec.get_fs_token_paths(args.out)
    with fs.open(f"{destination}/{TASKS_NAME}", "wb") as handle:
        pq.write_table(pa.Table.from_pylist(rows), handle, compression="zstd")
    with fs.open(f"{destination}/{LINEAGE_NAME}", "wb") as handle:
        handle.write("".join(json.dumps(item, sort_keys=True) + "\n" for item in lineage).encode())
    with fs.open(f"{destination}/{MANIFEST_NAME}", "wb") as handle:
        handle.write((json.dumps(manifest, indent=2) + "\n").encode())

    print(json.dumps({key: manifest[key] for key in ("rows", "changed_fields", "row_set_diff")}, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
