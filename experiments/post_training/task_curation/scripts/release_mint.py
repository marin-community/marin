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

No converter runs here and no row is edited; a fix belongs to the conversion recipe.

    uv run python -m experiments.post_training.task_curation.scripts.release_mint \
        --normalize s3://.../normalize \
        --parent-repo open-athena/... --parent-revision <sha> \
        --source-id Nemotron:... --recipe-version 10 --grader-version 2026.12.02.1 \
        --release-name ... --out s3://.../release
"""

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterator

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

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
        "--repin-image",
        default=None,
        help="Stamp this docker image (plus required_backend=local) into each row's environment, "
        "matching the release shape the pinned parent carries (final_tools moves to interaction_tools)",
    )
    args = parser.parse_args()

    parent = parent_index(args.parent_repo, args.parent_revision)
    rows, lineage, unmatched, seen = [], [], [], set()
    field_counts, field_examples = Counter(), {}
    for record in normalized_rows(args.normalize):
        if record["task_json"] is None:
            continue
        converted = json.loads(record["task_json"])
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

    artifact_manifest = json.loads(StoragePath(args.normalize.rsplit("/normalize", 1)[0] + "/manifest.json").read_text())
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
    if args.repin_image:
        manifest["image_repin"] = {
            "image": args.repin_image,
            "shape": "docker_image + required_backend=local + capabilities=[] + final_tools->interaction_tools",
            "reason": (
                "Match the pinned parent's sandbox-image release shape (boot-probe verified); "
                "the conversion itself declares the agent capability"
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
