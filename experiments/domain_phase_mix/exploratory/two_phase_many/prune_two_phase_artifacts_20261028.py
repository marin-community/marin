# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Remove explicitly categorized, CPU-reproducible October two-phase payloads."""

import argparse
import errno
import gzip
import hashlib
import json
import os
import shutil
import stat
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent / "reference_outputs"
ROOT_NAMES = ("tpp40_acquisition_retention_20261015", "tpp40_acquisition_retention_20261028")
OUTPUT = BASE / ROOT_NAMES[1] / "storage_cleanup"
PROTECTED_SUFFIXES = {
    ".py",
    ".md",
    ".rst",
    ".txt",
    ".tex",
    ".sh",
    ".toml",
    ".yaml",
    ".yml",
    ".pdf",
    ".svg",
    ".png",
    ".html",
}
CAPACITY_DIRECTORIES = {
    "additive_readout_ordering",
    "donor_clock_ordering",
    "equilibrated_feature_ordering",
    "feature_ordering_capacity",
    "minimal_retention_modes",
    "phase_only_ordering",
    "shared_memory_mix",
}
SYNTHETIC_TABLES = {
    "prefix_auxiliary_pair_diagnostic/prefix_rows.csv",
    "prefix_auxiliary_pair_diagnostic/functionals.csv",
    "gaussian_pair_diagnostic/training_rows.csv",
    "gaussian_pair_diagnostic/endpoints.csv",
    "gaussian_pair_diagnostic/gains.csv",
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path: Path, value: object) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def reason(root_name: str, relative: Path) -> str | None:
    parts, name = relative.parts, relative.name
    if relative.suffix in PROTECTED_SUFFIXES or "source_recovery" in parts or "storage_cleanup" in parts:
        return None
    if "__pycache__" in parts and relative.suffix == ".pyc":
        return "python_bytecode_cache"
    if "conditional" in parts:
        return "conditional_fit_search_cache"
    if "profile" in parts or name == "profiles.json":
        return "candidate_search_profiles"
    if root_name == ROOT_NAMES[1] and len(parts) > 2 and parts[0] in CAPACITY_DIRECTORIES:
        if parts[1] in {"cells", "states"}:
            return "computed_capacity_grid_cells_and_states"
    if name in {"features.sqlite", "raw_features.sqlite", "features.sqlite-wal", "features.sqlite-shm"}:
        return "computed_feature_database"
    if relative.suffix in {".npz", ".npy"} and (name in {"features.npz", "features.npy"} or "states" in parts):
        return "computed_feature_array"
    if name == "optimization.json":
        return "synthetic_optimizer_search_trace"
    if root_name == ROOT_NAMES[0] and relative.as_posix() in SYNTHETIC_TABLES:
        return "expanded_synthetic_diagnostic_rows"
    return None


def inventory() -> None:
    OUTPUT.mkdir(exist_ok=True)
    groups = defaultdict(lambda: {"files": 0, "logical_bytes": 0, "allocated_bytes": 0})
    root_identity, kept_count, kept_bytes = {}, 0, 0
    with gzip.open(OUTPUT / "delete_plan_v1.jsonl.gz", "xt") as deleted:
        with gzip.open(OUTPUT / "preserved_files_v1.jsonl.gz", "xt") as kept:
            for root_name in ROOT_NAMES:
                root = BASE / root_name
                root_stat = root.lstat()
                assert root.resolve() == root and stat.S_ISDIR(root_stat.st_mode)
                root_identity[root_name] = {"device": root_stat.st_dev, "inode": root_stat.st_ino}
                for directory, directories, filenames in os.walk(root, followlinks=False):
                    directories[:] = sorted(name for name in directories if not (Path(directory) / name).is_symlink())
                    if Path(directory) == OUTPUT:
                        directories.clear()
                        continue
                    for name in sorted(filenames):
                        path = Path(directory) / name
                        info = path.lstat()
                        if not stat.S_ISREG(info.st_mode):
                            continue
                        relative = path.relative_to(root)
                        category = reason(root_name, relative)
                        record = {
                            "root": root_name,
                            "path": relative.as_posix(),
                            "bytes": info.st_size,
                            "allocated_bytes": info.st_blocks * 512,
                            "device": info.st_dev,
                            "inode": info.st_ino,
                            "mtime_ns": info.st_mtime_ns,
                        }
                        if category:
                            record["reason"] = category
                            deleted.write(json.dumps(record, separators=(",", ":")) + "\n")
                            group = groups[root_name + "/" + category]
                            group["files"] += 1
                            group["logical_bytes"] += info.st_size
                            group["allocated_bytes"] += info.st_blocks * 512
                        else:
                            record["sha256"] = digest(path)
                            kept.write(json.dumps(record, separators=(",", ":")) + "\n")
                            kept_count += 1
                            kept_bytes += info.st_size
                print(json.dumps({"inventoried": root_name}), flush=True)
    summary = {
        "created_utc": datetime.now(UTC).isoformat(),
        "authorization": (
            "User requested deletion of large reproducible artifacts while preserving code and results documentation."
        ),
        "script_sha256": digest(Path(__file__)),
        "root_identity": root_identity,
        "delete_plan_sha256": digest(OUTPUT / "delete_plan_v1.jsonl.gz"),
        "preserved_inventory_sha256": digest(OUTPUT / "preserved_files_v1.jsonl.gz"),
        "groups": dict(groups),
        "delete_files": sum(group["files"] for group in groups.values()),
        "delete_logical_bytes": sum(group["logical_bytes"] for group in groups.values()),
        "delete_allocated_bytes": sum(group["allocated_bytes"] for group in groups.values()),
        "preserved_files": kept_count,
        "preserved_logical_bytes": kept_bytes,
        "free_bytes_at_plan": shutil.disk_usage(BASE).free,
        "scope": (
            "Only the two named research roots. Original benchmark/measurement directories, "
            "global caches and sessions excluded."
        ),
    }
    save(OUTPUT / "plan_summary_v1.json", summary)
    print(json.dumps(summary), flush=True)


def apply() -> None:
    summary = json.loads((OUTPUT / "plan_summary_v1.json").read_text())
    assert digest(Path(__file__)) == summary["script_sha256"]
    assert digest(OUTPUT / "delete_plan_v1.jsonl.gz") == summary["delete_plan_sha256"]
    assert digest(OUTPUT / "preserved_files_v1.jsonl.gz") == summary["preserved_inventory_sha256"]
    for root_name, expected in summary["root_identity"].items():
        actual = (BASE / root_name).lstat()
        assert actual.st_dev == expected["device"] and actual.st_ino == expected["inode"]
    free_before = shutil.disk_usage(BASE).free
    removed = already_absent = logical = allocated = 0
    with (OUTPUT / "deletion_progress_v1.jsonl").open("a") as progress:
        with gzip.open(OUTPUT / "delete_plan_v1.jsonl.gz", "rt") as source:
            for line in source:
                item = json.loads(line)
                assert item["root"] in ROOT_NAMES
                relative = Path(item["path"])
                assert not relative.is_absolute() and ".." not in relative.parts
                assert reason(item["root"], relative) == item["reason"]
                path = BASE / item["root"] / relative
                try:
                    actual = path.lstat()
                except FileNotFoundError:
                    already_absent += 1
                    continue
                assert stat.S_ISREG(actual.st_mode)
                assert (actual.st_dev, actual.st_ino, actual.st_size, actual.st_mtime_ns) == (
                    item["device"],
                    item["inode"],
                    item["bytes"],
                    item["mtime_ns"],
                ), str(path)
                path.unlink()
                removed += 1
                logical += item["bytes"]
                allocated += item["allocated_bytes"]
                if removed % 25000 == 0:
                    record = {"removed": removed, "logical_bytes": logical, "last_path": str(path)}
                    progress.write(json.dumps(record) + "\n")
                    progress.flush()
                    print(json.dumps(record), flush=True)
    checked = 0
    with gzip.open(OUTPUT / "preserved_files_v1.jsonl.gz", "rt") as source:
        for line in source:
            item = json.loads(line)
            path = BASE / item["root"] / item["path"]
            assert path.is_file() and digest(path) == item["sha256"], str(path)
            checked += 1
    with gzip.open(OUTPUT / "delete_plan_v1.jsonl.gz", "rt") as source:
        for line in source:
            item = json.loads(line)
            assert not (BASE / item["root"] / item["path"]).exists()
    empty_directories = 0
    for root_name in ROOT_NAMES:
        root = BASE / root_name
        for directory, _, _ in os.walk(root, topdown=False, followlinks=False):
            path = Path(directory)
            if path == root or path == OUTPUT or path.is_symlink():
                continue
            try:
                path.rmdir()
            except OSError as error:
                if error.errno != errno.ENOTEMPTY:
                    raise
            else:
                empty_directories += 1
    receipt = {
        "finished_utc": datetime.now(UTC).isoformat(),
        "removed_files": removed,
        "already_absent": already_absent,
        "removed_logical_bytes": logical,
        "removed_reported_allocation_bytes": allocated,
        "verified_preserved_files": checked,
        "empty_directories_removed": empty_directories,
        "free_bytes_before": free_before,
        "free_bytes_after": shutil.disk_usage(BASE).free,
        "all_planned_payloads_absent": True,
        "all_preserved_hashes_match": True,
        "historical_manifests": (
            "Retained unchanged; payload presence is intentionally incomplete after user-authorized cleanup."
        ),
    }
    save(OUTPUT / "deletion_receipt_v1.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inventory", "apply"))
    args = parser.parse_args()
    {"inventory": inventory, "apply": apply}[args.stage]()
