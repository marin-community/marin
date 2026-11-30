# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare and publish the native AgentX workload on CPU before GPU submission."""

import argparse
import hashlib
import json
import logging
import shutil
from pathlib import Path

from marin.profiling.trace_summary import sha256_for_path
from rigging.filesystem.cluster_config import marin_temp_bucket
from rigging.filesystem.storage_path import prefix_join
from rigging.filesystem.transfer import copy_atomic

from experiments.evaluation.knotmeter.artifacts import (
    MANIFEST_DIRECTORY,
    WORKLOAD_RECEIPT,
    read_record,
    retain_artifacts,
    unpack,
    write_manifest,
)
from experiments.evaluation.knotmeter.processes import run_logged
from experiments.evaluation.knotmeter.recipe import (
    PREPARATION_VERSION,
    REQUIREMENTS_PATH,
    load_series,
    preparation_command,
    workload_environment,
)

logger = logging.getLogger(__name__)
WORKLOAD_TTL_DAYS = 30
PREPARATION_INPUTS = (
    "model",
    "model_revision",
    "harness_version",
    "harness_source",
    "dataset",
    "dataset_loader",
    "dataset_revision",
    "dataset_sha256",
    "sessions",
    "max_context",
    "random_seed",
    "trace_idle_gap_cap_seconds",
)


def preparation_recipe(series: dict) -> dict:
    """Exclude serving releases and measurement knobs from derived-data identity."""
    directory = Path(__file__).parent
    return {
        "version": PREPARATION_VERSION,
        "inputs": (
            {key: series[key] for key in PREPARATION_INPUTS}
            | {
                "tokenizer": series["tokenizer"],
                "tokenizer_revision": series["tokenizer_revision"],
            }
        ),
        "code_sha256": {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in ("prepare.py", "recipe.py")
        },
        "harness_requirements_sha256": hashlib.sha256(REQUIREMENTS_PATH.read_bytes()).hexdigest(),
    }


def check_native_cache(bundle: Path, series_path: Path, log: Path) -> None:
    series = load_series(series_path)
    run_logged(
        [*preparation_command(series_path, bundle), "--check"],
        workload_environment(bundle, series),
        log,
        timeout=300,
    )


def restore_workload(receipt: dict, bundle: Path, *, series: dict) -> None:
    """Verify the requested workload inputs before restoring the archived data."""
    expected_inputs = preparation_recipe(series)["inputs"]
    if any(receipt["recipe"]["inputs"].get(key) != expected for key, expected in expected_inputs.items()):
        raise ValueError("Prepared workload inputs differ from the profiling recipe")
    if not series.get("unsafe_override") and receipt["lineage"]["filtered_sessions"]:
        raise ValueError("Strict workload restore cannot reuse a corpus with filtered sessions")
    bundle.mkdir(parents=True, exist_ok=False)
    archive = bundle.parent / "workload.tar.zst"
    copy_atomic(receipt["archive_uri"], str(archive))
    digest = sha256_for_path(archive)
    if digest != receipt["archive_sha256"]:
        raise ValueError("Prepared workload bundle differs from its retained digest")
    unpack(archive, bundle)


def prepare_workload(work: Path, *, series_path: Path, cache_root: str | None = None) -> dict:
    """Restore a TTL hit or build a missing native workload in an isolated CPU process."""
    work.mkdir(parents=True, exist_ok=False)
    series = load_series(series_path)
    recipe = preparation_recipe(series)
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    root = cache_root or marin_temp_bucket(WORKLOAD_TTL_DAYS, "agentx-workload")
    recipe_prefix = prefix_join(root, key)
    pointer = prefix_join(recipe_prefix, MANIFEST_DIRECTORY)
    bundle = work / "bundle"
    try:
        try:
            receipt = read_record(pointer)
        except FileNotFoundError:
            receipt = read_record(prefix_join(recipe_prefix, WORKLOAD_RECEIPT))
        if receipt["recipe"] != recipe:
            raise ValueError("Prepared workload pointer differs from its recipe")
        logger.info("AgentX workload cache HIT: %s", pointer)
        restore_workload(receipt, bundle, series=series)
    except FileNotFoundError:
        # TTL may remove either the pointer or its data first. Rebuild only here,
        # on CPU; children receive a frozen archive URI and never reconstruct.
        if bundle.exists():
            shutil.rmtree(bundle)
    else:
        check_native_cache(bundle, series_path, work / "native-cache-check.log")
        # Renew the 30-day lifetime before a child can spend 48 hours queued.
        # The URI remains content-addressed and these are the verified same bytes.
        copy_atomic(str(work / "workload.tar.zst"), receipt["archive_uri"])
        write_manifest(pointer, receipt)
        return receipt | {"manifest_uri": pointer, "cache_status": "hit"}
    logger.info("AgentX workload cache MISS: preparing all %s sessions on CPU", series["sessions"])
    bundle.mkdir()
    environment = workload_environment(bundle, series) | {
        "HF_HOME": str(work / "sources"),
        "AIPERF_DATASET_MMAP_BASE_PATH": str(work / "mmap"),
        "AIPERF_DATASET_WEKA_PARALLEL_WORKERS": "1",
    }
    # AgentX treats any nonempty offline value, including "0", as true.
    for variable in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        environment.pop(variable, None)
    run_logged(
        preparation_command(series_path, bundle),
        environment,
        work / "preparation.log",
        timeout=series["prepare_timeout"],
    )
    check_native_cache(bundle, series_path, work / "native-cache-check.log")
    archive = work / "workload.tar.zst"
    uri, digest = retain_artifacts(bundle, archive, recipe_prefix, name="workload")
    receipt = {
        "key": key,
        "recipe": recipe,
        "archive_uri": uri,
        "archive_sha256": digest,
        "archive_bytes": archive.stat().st_size,
        "lineage": json.loads((bundle / "lineage.json").read_text()),
    }
    write_manifest(pointer, receipt)
    logger.info("Published AgentX workload manifest: %s", pointer)
    return receipt | {"manifest_uri": pointer, "cache_status": "built"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-root")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    receipt = prepare_workload(args.output, series_path=args.series, cache_root=args.cache_root)
    local_receipt = args.output / WORKLOAD_RECEIPT
    local_receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    logger.info("Exported AgentX workload receipt to %s", local_receipt)


if __name__ == "__main__":
    main()
