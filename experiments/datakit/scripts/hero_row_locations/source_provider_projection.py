# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project original provider coordinates once for reuse across frozen clusters."""

import argparse
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem import cluster_config
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations import original_rows, partitioned_projection
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.provider_locators import RANGE_OVERHEAD_BYTES
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    GIB,
    MIB,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    sha256,
    stable_json,
)

TASK_SCHEMA = "hero-source-provider-projection-task-v1"
SEAL_SCHEMA = "hero-source-provider-projection-seal-v1"
CARRIER_SCHEMA = "hero-compact-original-provider-carrier-v1"
MAX_CARRIER_BYTES = 32 * MIB
MAX_PART_BYTES = 512 * MIB
MAX_ARCHIVE_TASK_BYTES = 4 * GIB
MAX_JSONL_TASK_BYTES = 20 * GIB
PARTITIONS = 256
LOG = logging.getLogger(__name__)
ORIGINAL_HF = re.compile(r"^hf://datasets/[^@]+@[a-f0-9]{40}/")
R2_ARCHIVE = "s3://marin-na/marin/raw/"
ARCHIVE_ROOTS = ("s3://marin-us-east-02a/marin/raw/", R2_ARCHIVE)
HPLT_ELIGIBILITY_POLICY = "hplt-v3-wide-survey-quality-v1"
SEC_EDGAR_SOURCE = "sec-edgar"
SEC_EDGAR_READ_MODE = "verified-hub-duckdb-parquet"
COMMON_CORPUS_SOURCE = "common_corpus/english"
COMMON_CORPUS_READ_MODE = "pinned-common-corpus-signed-parquet"


def provider_eligibility(plan: dict) -> dict | None:
    """Validate the named original-row eligibility scope of an HPLT projection."""
    eligibility = plan.get("provider_eligibility")
    if eligibility is None:
        return None
    require(
        plan["source"] == "hplt_v3"
        and plan["kind"] == "native-uuid"
        and set(eligibility) == {"policy", "implementation_sha256", "projected_rows"}
        and eligibility["policy"] == HPLT_ELIGIBILITY_POLICY
        and re.fullmatch(r"[a-f0-9]{64}", eligibility["implementation_sha256"]) is not None
        and type(eligibility["projected_rows"]) is int
        and eligibility["projected_rows"] > 0,
        "Unknown or incomplete original provider eligibility proof",
    )
    return eligibility


def validate_common_corpus_carrier(carrier: dict) -> None:
    """Bind the complete signed Parquet inventory before its footer counts are all available."""
    scope = carrier["hub_provider"]
    files = carrier["provider_files"]
    revision = scope["provider_revision"]
    require(
        carrier["kind"] == "canonical-content"
        and scope["dataset"] == "PleIAs/common_corpus"
        and re.fullmatch(r"[a-f0-9]{40}", revision) is not None
        and re.fullmatch(r"[a-f0-9]{64}", carrier["common_corpus_plan_sha256"]) is not None
        and type(carrier["expected_provider_rows"]) is int
        and carrier["expected_provider_rows"] > 0
        and all(
            file["read_mode"] == COMMON_CORPUS_READ_MODE
            and file["uri"] == f"hf://datasets/{scope['dataset']}@{revision}/{file['repository_path']}"
            and re.fullmatch(r"common_corpus_\d+/subset_\d+_\d+\.parquet", file["repository_path"]) is not None
            and re.fullmatch(r"[a-f0-9]{40}", file["provider_git_blob"]) is not None
            and re.fullmatch(r"[a-f0-9]{64}", file["provider_sha256"]) is not None
            and 0 < file["provider_size"] <= file["payload_read_cap"]
            and file["retry_read_cap"] >= 0
            and file["max_bytes"] == file["payload_read_cap"] + file["retry_read_cap"]
            and (file["rows"] is None or (type(file["rows"]) is int and file["rows"] > 0))
            for file in files
        ),
        "Common Corpus compact keys require the complete immutable signed original inventory",
    )


def load_carrier(path: str, digest: str, legacy_config: Path | None) -> dict:
    """Load a pinned legacy plan or a standalone original provider inventory."""
    if legacy_config is not None:
        return original_rows.load_plan(path, digest, legacy_config)
    carrier = pinned_json(path, digest, MAX_CARRIER_BYTES)
    files = carrier["provider_files"]
    require(
        carrier["schema"] == CARRIER_SCHEMA
        and carrier["normalized_main_output_dir"]
        and files
        and [file["index"] for file in files] == list(range(len(files)))
        and len({file["uri"] for file in files}) == len(files),
        "Expected a complete pinned compact provider carrier",
    )
    eligibility = provider_eligibility(carrier)
    if carrier["source"] == COMMON_CORPUS_SOURCE:
        validate_common_corpus_carrier(carrier)
        return carrier
    if carrier["source"] == "nsf_awards":
        from experiments.datakit.scripts.hero_row_locations import nsf_awards_projection  # noqa: PLC0415

        nsf_awards_projection.validate_inventory(carrier)
        return carrier
    if eligibility is None and carrier["kind"] == "native-uuid":
        require(
            carrier["normalized_duplicate_output_dir"]
            and carrier["normalized_field"]
            and carrier["provider_field"]
            and all(
                type(file["rows"]) is int
                and file["rows"] > 0
                and file["read_mode"] == "verified-local-parquet"
                and file["uri"].startswith(ARCHIVE_ROOTS)
                and file["uri"].endswith(".parquet")
                and ORIGINAL_HF.match(file["origin"]) is not None
                and re.fullmatch(r"[a-f0-9]{40}", file["original_git_blob"]) is not None
                and re.fullmatch(r"[a-f0-9]{64}", file["original_pin"]["sha256"]) is not None
                and file["original_pin"]["size"] == file["pin"]["size"] == file["max_bytes"]
                and 0 < file["max_bytes"] <= original_rows.MAX_VERIFIED_PARQUET_BYTES
                for file in files
            )
            and (
                not any(file["uri"].startswith(R2_ARCHIVE) for file in files)
                or re.fullmatch(r"[a-f0-9]{64}", carrier.get("legacy_config_sha256", "")) is not None
            )
            and sum(file["rows"] for file in files) == carrier["expected_provider_rows"],
            "Native Parquet archives require complete source counts and full immutable original verification",
        )
        return carrier
    if eligibility is None:
        expected_rows = carrier.get("expected_provider_rows")
        expected_projected = carrier.get("expected_projected_rows")
        has_physical_count = type(expected_rows) is int and expected_rows >= 0
        has_projected_count = type(expected_projected) is int and expected_projected > 0
        exact_counts = all(type(file["rows"]) is int and file["rows"] >= 0 for file in files)
        count_from_verified_stream = all(
            file["rows"] is None and file.get("read_mode") in {"verified-compressed", "verified-jsonl"} for file in files
        )
        if carrier["source"] == SEC_EDGAR_SOURCE:
            count_from_verified_stream = all(
                file["rows"] is None and file.get("read_mode") == SEC_EDGAR_READ_MODE for file in files
            )
            require(
                carrier["sec_edgar_reader_sha256"] == sha256(Path(__file__).with_name("sec_edgar.py").read_bytes()),
                "SEC EDGAR original reader differs from the pinned carrier",
            )
        require(
            carrier["kind"] == "canonical-content"
            and ("expected_projected_rows" not in carrier or has_projected_count)
            and (has_physical_count or ("expected_provider_rows" not in carrier and has_projected_count))
            and (count_from_verified_stream or (exact_counts and sum(file["rows"] for file in files) == expected_rows)),
            "Expected complete physical row totals for the compact canonical carrier",
        )
        return carrier
    require(
        carrier["normalized_duplicate_output_dir"]
        and carrier["normalized_field"]
        and all(
            (file["rows"] is None or (type(file["rows"]) is int and file["rows"] >= 0))
            and type(file["original_pin"]["size"]) is int
            and file["original_pin"]["size"] > 0
            and re.fullmatch(r"[a-f0-9]{32}", file["original_pin"]["md5"]) is not None
            for file in files
        ),
        "Expected a complete pinned original HPLT inventory and retained identity field",
    )
    return carrier


def _archive_matches(plan: dict, file: dict) -> tuple[pa.Table, int, int]:
    policy = file["read_mode"]
    if policy == SEC_EDGAR_READ_MODE:
        from experiments.datakit.scripts.hero_row_locations import sec_edgar  # noqa: PLC0415 - optional archive reader

        require(
            plan["source"] == SEC_EDGAR_SOURCE
            and file["uri"].startswith("hf://datasets/TeraflopAI/SEC-EDGAR@")
            and ORIGINAL_HF.match(file["uri"]) is not None
            and file["uri"].endswith(".parquet")
            and re.fullmatch(r"[a-f0-9]{64}", file["original_pin"]["sha256"]) is not None
            and 0 < file["original_pin"]["size"] == file["max_bytes"] <= original_rows.MAX_VERIFIED_PARQUET_BYTES,
            "SEC EDGAR coordinates require original revision, file size, and full content digest",
        )
        return sec_edgar.project_original(plan, file)
    pinned_hub_file = policy == "verified-local-parquet" and file["uri"] == file["origin"]
    byte_limit = archive_task_byte_limit([file])
    require(
        "hub_provider" not in plan
        and (file["uri"].startswith(ARCHIVE_ROOTS) or pinned_hub_file)
        and ORIGINAL_HF.match(file["origin"]) is not None
        and re.fullmatch(r"[a-f0-9]{64}", file["original_pin"]["sha256"]) is not None
        and 0 < file["pin"]["size"] == file["original_pin"]["size"] <= file["max_bytes"] <= byte_limit,
        "Canonical sources require immutable original revision, file size, and full content digest",
    )
    if policy == "verified-jsonl":
        require(file["uri"].endswith(".jsonl"), "Expected an original JSONL file")
        return original_rows.provider_matches(plan, file, None)
    if policy == "verified-compressed":
        require(file["uri"].endswith((".json.gz", ".jsonl.gz", ".jsonl.zst")), "Expected compressed original file")
        return original_rows.provider_matches(plan, {**file, "rows": None}, None)
    require(
        policy == "verified-local-parquet" and file["uri"].endswith(".parquet") and "ctx_reader_audit" not in file,
        "Archive requires a source-specific reader",
    )
    return original_rows.provider_matches(plan, file, None)


def archive_task_byte_limit(files: list[dict]) -> int:
    """Permit higher per-task bounds only for sequential, digest-verified JSONL archives."""
    if files and all(file.get("read_mode") == "verified-jsonl" for file in files):
        return MAX_JSONL_TASK_BYTES
    return MAX_ARCHIVE_TASK_BYTES


def uses_r2_archive(plan: dict) -> bool:
    """Find a provider file or NSF historical witness stored in the legacy archive."""
    return any(
        file["uri"].startswith(R2_ARCHIVE) or file.get("archive", {}).get("path", "").startswith(R2_ARCHIVE)
        for file in plan["provider_files"]
    )


def bind_archive_route(carrier: dict, route: Path) -> None:
    """Resolve R2 original archives through the storage config pinned by their inventory."""
    require(
        carrier["kind"] in {"canonical-content", "native-uuid"}
        and sha256(route.read_bytes()) == carrier["legacy_config_sha256"],
        "Archive route does not match the immutable carrier",
    )
    route_dir = str(route.parent.resolve())
    if route_dir not in cluster_config.MARIN_CLUSTER_CONFIG_DIRS:
        cluster_config.MARIN_CLUSTER_CONFIG_DIRS += (route_dir,)
        cluster_config.reset_data_config_cache()
    buckets = cluster_config.data_buckets()
    require(
        buckets["marin-na"].store == cluster_config.StoreType.R2
        and buckets["marin-us-east-02a"].store == cluster_config.StoreType.COREWEAVE,
        "Archive route resolved to unexpected storage backends",
    )


def provider_identity(plan: dict) -> str:
    """Bind original files and projection rules independently of cluster keys."""
    fields = (
        "source",
        "kind",
        "provider_files",
        "provider_field",
        "hub_provider",
        "recipe",
        "legacy_config_sha256",
        "provider_eligibility",
        "sec_edgar_reader_sha256",
        "expected_projected_rows",
        "nsf_reader_sha256",
        "common_corpus_plan_sha256",
    )
    return sha256(stable_json({key: plan[key] for key in fields if key in plan}))


def _all_offsets(values: pa.ChunkedArray) -> pa.Array:
    return pa.array(np.arange(len(values), dtype=np.int64))


def _validate_task(receipt: dict, plan: dict, binding: dict, rank: int, root: str, *, verify_payload: bool) -> None:
    files = plan["provider_files"]
    expected = range(rank, len(files), binding["scan_tasks"])
    require(
        receipt["schema"] == TASK_SCHEMA
        and receipt["binding"] == binding
        and receipt["rank"] == rank
        and [item["index"] for item in receipt["files"]] == list(expected),
        "Provider projection checkpoint differs from its pinned assignment",
    )
    overhead = RANGE_OVERHEAD_BYTES if "hub_provider" in plan else 0
    native = plan["kind"] == "native-uuid"
    for item in receipt["files"]:
        file = files[item["index"]]
        require(
            type(item["raw_rows"]) is int
            and item["raw_rows"] >= 0
            and (item["raw_rows"] == file["rows"] or (not native and file["rows"] is None))
            and 0 <= item.get("projected_rows", item["raw_rows"]) <= item["raw_rows"]
            and (not native or item.get("projected_rows", item["raw_rows"]) == item["raw_rows"])
            and 0 < item["read_bytes"] <= file["max_bytes"] + overhead
            and (
                (native and file.get("read_mode") != "verified-local-parquet")
                or item["read_bytes"] == file["pin"]["size"]
            ),
            "Provider projection row count or read range changed",
        )
        if plan["source"] == "nsf_awards":
            from experiments.datakit.scripts.hero_row_locations import nsf_awards_projection  # noqa: PLC0415

            nsf_awards_projection.validate_report(file, item)
    require(
        sum(part["rows"] for part in receipt["parts"].values())
        == sum(item.get("projected_rows", item["raw_rows"]) for item in receipt["files"]),
        "Projection did not account for every emitted original document",
    )
    for index, part in receipt["parts"].items():
        bucket = int(index)
        require(
            0 <= bucket < PARTITIONS
            and str(bucket) == index
            and part["path"]
            == f"{root}/task={rank:05d}/partition={bucket:03d}/sha256={part['sha256']}/part-{bucket:03d}.parquet"
            and 0 < part["size"] <= MAX_PART_BYTES
            and part["rows"] > 0,
            "Invalid provider projection part",
        )
        if verify_payload:
            original_rows.read_table(part, original_rows.PROVIDER_SCHEMA, MAX_PART_BYTES)


def project_task(plan: dict, binding: dict, rank: int, root: str, work: Path) -> dict:
    """Read each assigned original once and retain every emitted coordinate."""
    files = plan["provider_files"]
    require(
        plan["kind"] in {"native-uuid", "canonical-content"}
        and 0 <= rank < binding["scan_tasks"] <= len(files)
        and provider_identity(plan) == binding["provider_inventory_sha256"],
        "Expected a complete pinned original provider inventory",
    )
    indices = range(rank, len(files), binding["scan_tasks"])
    native = plan["kind"] == "native-uuid"
    archive = not native or any(files[index].get("read_mode") == "verified-local-parquet" for index in indices)
    require(
        not archive or sum(files[index]["max_bytes"] for index in indices) <= archive_task_byte_limit(files),
        "Original archive rank exceeds its read allowance",
    )
    prefix = f"{root}/task={rank:05d}"
    marker = prefix + "/_complete.json"
    fs, key = filesystem_for(marker)
    if fs.exists(key):
        receipt = json.loads(read_bytes(marker, 2 * MIB))
        _validate_task(receipt, plan, binding, rank, root, verify_payload=True)
        return receipt
    if "hub_provider" in plan:
        original_rows.verify_provider_pins({**plan["hub_provider"], "files": files}, list(indices), verify_xet=False)
    reports = []

    def projections():
        for index in indices:
            file = files[index]
            nsf_proof = None
            if native:
                table, read_bytes_count, rows = original_rows.provider_matches(plan, file, _all_offsets)
            elif plan["source"] == "nsf_awards":
                from experiments.datakit.scripts.hero_row_locations import nsf_awards_projection  # noqa: PLC0415

                table, read_bytes_count, rows, nsf_proof = nsf_awards_projection.project_original(plan, file)
            else:
                table, read_bytes_count, rows = _archive_matches(plan, file)
            require(
                (rows == file["rows"] or (not native and file["rows"] is None)) and (not native or rows == len(table)),
                "Original projection omitted rows",
            )
            report = {"index": index, "raw_rows": rows, "read_bytes": read_bytes_count}
            if not native:
                report["projected_rows"] = len(table)
            if nsf_proof is not None:
                report["nsf_original"] = nsf_proof
            reports.append(report)
            LOG.info("Projected %s file %d, %d original rows", plan["source"], index, rows)
            yield table

    parts = partitioned_projection.write_partitioned_tables(
        projections(),
        work,
        prefix,
        schema=original_rows.PROVIDER_SCHEMA,
        key_column="provider_uuid",
        partitions=PARTITIONS,
        max_part_bytes=MAX_PART_BYTES,
    )
    receipt = {
        "schema": TASK_SCHEMA,
        "binding": binding,
        "rank": rank,
        "files": reports,
        "parts": parts,
    }
    _validate_task(receipt, plan, binding, rank, root, verify_payload=False)
    publish_marker(marker, receipt)
    return receipt


def seal_projection(plan: dict, binding: dict, root: str) -> dict:
    """Reconcile every scanner receipt against the pinned provider inventory."""
    ranks = range(binding["scan_tasks"])
    reports = []

    def verify(rank):
        path = f"{root}/task={rank:05d}/_complete.json"
        raw = read_bytes(path, 2 * MIB)
        receipt = json.loads(raw)
        _validate_task(receipt, plan, binding, rank, root, verify_payload=False)
        return {"path": path, "sha256": sha256(raw), "size": len(raw)}, receipt["files"]

    with ThreadPoolExecutor(max_workers=12) as pool:
        reports.extend(pool.map(verify, ranks))
    observed = sorted((item for _, files in reports for item in files), key=lambda item: item["index"])
    expected = plan["provider_files"]
    physical_rows = sum(item["raw_rows"] for item in observed)
    projected_rows = sum(item.get("projected_rows", item["raw_rows"]) for item in observed)
    require(
        len(observed) == len(expected)
        and physical_rows == plan.get("expected_provider_rows", physical_rows)
        and projected_rows == plan.get("expected_projected_rows", projected_rows),
        "Original projection does not exhaust the pinned file and physical-row scope",
    )
    receipt = {
        "schema": SEAL_SCHEMA,
        "binding": binding,
        "files": len(expected),
        "provider_rows": physical_rows,
        "projected_rows": projected_rows,
        "provider_bytes_read": sum(item["read_bytes"] for item in observed),
        "file_rows": [item["raw_rows"] for item in observed],
        "partitions": PARTITIONS,
        "tasks": [pin for pin, _ in reports],
    }
    publish_marker(root + "/_complete.json", receipt)
    return receipt


def main() -> None:
    """Run a source-wide scanner task or seal its complete projection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("scan", "seal"))
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--legacy-config", type=Path)
    parser.add_argument("--archive-config", type=Path)
    parser.add_argument("--scan-tasks", type=int, required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    plan = load_carrier(args.plan, args.plan_sha256, args.legacy_config)
    require(provider_eligibility(plan) is None, "Use the dedicated HPLT original provider projection worker")
    reads_r2_archive = uses_r2_archive(plan)
    if reads_r2_archive and (plan["kind"] == "canonical-content" or args.legacy_config is None):
        if args.archive_config is None:
            parser.error("An R2 original carrier requires its pinned --archive-config")
        bind_archive_route(plan, args.archive_config)
    require(
        args.output_root.startswith(original_rows.PRIVATE) and 0 < args.scan_tasks <= len(plan["provider_files"]),
        "Expected a private projection target and a valid source assignment",
    )
    binding = {
        "source": plan["source"],
        "scan_tasks": args.scan_tasks,
        "partitions": PARTITIONS,
        "provider_inventory_sha256": provider_identity(plan),
        "worker_sha256": sha256(Path(__file__).read_bytes()),
        "partition_writer_sha256": sha256(Path(partitioned_projection.__file__).read_bytes()),
        "provider_worker_sha256": sha256(Path(original_rows.__file__).read_bytes()),
    }
    root = f"{args.output_root.rstrip('/')}/binding={sha256(stable_json(binding))}"
    if args.stage == "seal":
        receipt = seal_projection(plan, binding, root)
        print(json.dumps({"path": root + "/_complete.json", "sha256": sha256(stable_json(receipt))}))
        return
    rank = args.rank
    if rank is None:
        job = get_job_info()
        require(job is not None and job.num_tasks == args.scan_tasks, "Iris tasks differ from the provider assignment")
        assert job is not None
        rank = job.task_index
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with TemporaryDirectory(prefix="hero-source-provider-projection-") as temp:
        project_task(plan, binding, rank, root, Path(temp))


if __name__ == "__main__":
    main()
