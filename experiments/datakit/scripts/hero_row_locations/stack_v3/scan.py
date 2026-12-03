# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay pinned Stack v3 files through a verified, task-local download."""

import argparse
import hashlib
import io
import json
import logging
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import httpx
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_url
from huggingface_hub.utils import build_hf_headers, http_stream_backoff
from iris.cluster.client.job_info import get_job_info
from marin.datakit.download.stack_v3 import HF_DATASET_ID
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import prefix_join

from experiments.datakit.scripts.hero_row_locations.stack_v3.reduce import read_requests
from experiments.datakit.store.provider_reconstruction import (
    ProviderTransform,
    ReconstructionRecipe,
    provider_normalizer,
)
from experiments.datakit.store.reconstruct_selected_source import PROVIDER_COLUMNS
from experiments.datakit.store.stack_v3_recovery import (
    IDENTITY_BATCH_SIZE,
    IDENTITY_COLUMNS,
    ParquetPin,
    Snapshot,
)

logger = logging.getLogger(__name__)
MIB = 1024**2
CONFIG_LIMIT = 8 * MIB
RECEIPT_LIMIT = 32 * MIB
DOWNLOAD_CHUNK_SIZE = 4 * MIB
DOWNLOAD_TIMEOUT = httpx.Timeout(90.0, connect=15.0)
DOWNLOAD_RETRIES = 4
BODY_ATTEMPTS = 3
HUB_ENDPOINT = "https://huggingface.co"
PAYLOAD_COLUMNS = PROVIDER_COLUMNS[ProviderTransform.STACK_V3]
HERO_ID = re.compile("[0-9a-f]{32}")
SIGNED_QUERY = re.compile(r"""(https?://[^\s?'"]+)\?[^\s'"]+""")


class RedactSignedUrls(logging.Filter):
    """Keep Hub retry telemetry without replaying signed redirect queries."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = SIGNED_QUERY.sub(r"\1?<redacted>", record.getMessage())
        record.args = ()
        return True


class IncompleteDownload(ValueError):
    """A network error interrupted the body of a pinned file transfer."""


def _download_attempt(uri: str, pin: ParquetPin, output: Path) -> None:
    digest = hashlib.sha256()
    size = 0
    headers = build_hf_headers(token=True) | {"Accept-Encoding": "identity"}
    try:
        with http_stream_backoff(
            "GET", uri, headers=headers, follow_redirects=True, timeout=DOWNLOAD_TIMEOUT, max_retries=DOWNLOAD_RETRIES
        ) as response:
            if response.status_code != 200:
                raise ValueError(f"Pinned Stack v3 download returned HTTP {response.status_code}: {pin.path}")
            declared_size = response.headers.get("Content-Length")
            if declared_size is not None and int(declared_size) != pin.size:
                raise ValueError(f"Pinned Stack v3 download declared a different size: {pin.path}")
            try:
                with output.open("xb") as stream:
                    for chunk in response.iter_raw(chunk_size=DOWNLOAD_CHUNK_SIZE):
                        size += len(chunk)
                        if size > pin.size:
                            raise ValueError(f"Pinned Stack v3 download exceeded its byte limit: {pin.path}")
                        digest.update(chunk)
                        stream.write(chunk)
            except httpx.HTTPError as exc:
                raise IncompleteDownload(
                    f"Pinned Stack v3 body transfer failed ({type(exc).__name__}): {pin.path}"
                ) from None
    except httpx.HTTPError as exc:
        raise ValueError(f"Pinned Stack v3 download failed ({type(exc).__name__}): {pin.path}") from None
    if size != pin.size or digest.hexdigest() != pin.sha256:
        raise ValueError(f"Pinned Stack v3 download failed size or LFS SHA-256 verification: {pin.path}")


def download_pinned_file(snapshot: Snapshot, pin: ParquetPin, output: Path) -> None:
    """Verify the full LFS digest after bounded restarts of interrupted bodies."""
    uri = hf_hub_url(HF_DATASET_ID, pin.path, repo_type="dataset", revision=snapshot.revision, endpoint=HUB_ENDPOINT)
    for attempt in range(BODY_ATTEMPTS):
        try:
            _download_attempt(uri, pin, output)
            return
        except IncompleteDownload:
            # A resumed body must begin at byte zero with a fresh hash and file.
            output.unlink(missing_ok=True)
            if attempt == BODY_ATTEMPTS - 1:
                raise
            logger.warning("Retrying interrupted transfer of %s (attempt %d/%d)", pin.path, attempt + 2, BODY_ATTEMPTS)
            sleep(2**attempt)


@contextmanager
def open_parquet(snapshot: Snapshot, pin: ParquetPin) -> Iterator[pq.ParquetFile]:
    """Keep only the current verified provider file on task-local disk."""
    started = monotonic()
    with TemporaryDirectory(prefix="stack-v3-replay-") as directory:
        path = Path(directory) / "provider.parquet"
        download_pinned_file(snapshot, pin, path)
        logger.info("Staged %s: %d verified download bytes in %.1fs", pin.path, pin.size, monotonic() - started)
        with pq.ParquetFile(path, pre_buffer=False) as parquet:
            yield parquet


@dataclass(frozen=True)
class RequestIdentities:
    exact: set[tuple[int, str]]
    repo_only: set[int]

    def matches(self, repo_id: int, commit_id: str | None) -> bool:
        return repo_id in self.repo_only or (commit_id is not None and (repo_id, commit_id) in self.exact)


def read_bounded(uri: str, limit: int) -> bytes:
    fs, key = filesystem_for(uri)
    if fs.info(key)["size"] > limit:
        raise ValueError(f"Object exceeds read limit: {uri}")
    with fs.open(key, "rb", block_size=64 * 1024, cache_type="none") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Object exceeded read limit: {uri}")
    return data


def load_identities(binding: dict) -> RequestIdentities:
    raw = read_requests(binding)
    requests = pq.read_table(io.BytesIO(raw), columns=["id", *IDENTITY_COLUMNS])
    if requests.num_rows != binding["count"] or not requests.num_rows:
        raise ValueError("Frozen request count differs from its binding")
    columns = requests.to_pydict()
    exact = set()
    repo_only = set()
    for canonical_id, repo_id, commit_id in zip(columns["id"], columns["repo_id"], columns["commit_id"], strict=True):
        if (
            not isinstance(canonical_id, str)
            or not HERO_ID.fullmatch(canonical_id)
            or type(repo_id) is not int
            or (commit_id is not None and (not isinstance(commit_id, str) or not commit_id))
        ):
            raise ValueError("Frozen request lacks a valid Hero hash or repository identity")
        if commit_id is None:
            repo_only.add(repo_id)
        else:
            exact.add((repo_id, commit_id))
    return RequestIdentities(exact, repo_only)


def projected_bytes(metadata: pq.RowGroupMetaData, columns: Sequence[str]) -> int:
    projected = 0
    for index in range(metadata.num_columns):
        column = metadata.column(index)
        if column.path_in_schema.split(".", 1)[0] in columns:
            projected += column.total_compressed_size
    return projected


def find_targets(parquet: pq.ParquetFile, group: int, requests: RequestIdentities) -> list[tuple[int, int, str | None]]:
    targets = []
    group_row = 0
    for batch in parquet.iter_batches(
        row_groups=[group], columns=IDENTITY_COLUMNS, batch_size=IDENTITY_BATCH_SIZE, use_threads=False
    ):
        repo_ids = batch.column("repo_id").to_pylist()
        commit_ids = batch.column("commit_id").to_pylist()
        for repo_id, commit_id in zip(repo_ids, commit_ids, strict=True):
            if requests.matches(repo_id, commit_id):
                targets.append((group_row, repo_id, commit_id))
            group_row += 1
    if group_row != parquet.metadata.row_group(group).num_rows:
        raise ValueError(f"Incomplete identity scan in row group {group}")
    return targets


def replay_candidates(
    parquet: pq.ParquetFile,
    group: int,
    first_file_row: int,
    targets: list[tuple[int, int, str | None]],
    normalize: Callable[[list[dict]], Iterator[dict]],
) -> Iterator[dict]:
    remaining = iter(targets)
    target_row, repo_id, commit_id = next(remaining)
    for group_row, batch in enumerate(
        parquet.iter_batches(row_groups=[group], columns=PAYLOAD_COLUMNS, batch_size=1, use_threads=False)
    ):
        if group_row != target_row:
            continue
        (row,) = batch.to_pylist()
        if (row["repo_id"], row["commit_id"]) != (repo_id, commit_id):
            raise ValueError(f"Replayed row identity changed at row group {group}, row {group_row}")
        document = next(normalize([row]), None)
        yield {
            "repo_id": repo_id,
            "commit_id": commit_id,
            "file_row": first_file_row + group_row,
            "id": None if document is None else document["id"],
        }
        target = next(remaining, None)
        if target is None:
            return
        target_row, repo_id, commit_id = target
    raise ValueError(f"Replay ended before candidate {target_row} in row group {group}")


def scan_file(
    snapshot: Snapshot,
    pin: ParquetPin,
    requests: RequestIdentities,
    normalize: Callable[[list[dict]], Iterator[dict]],
) -> dict:
    """Read identity columns for all physical rows and replay the candidate groups."""
    started = monotonic()
    first_file_row = 0
    groups = []
    candidates = []
    with open_parquet(snapshot, pin) as parquet:
        if not set(PAYLOAD_COLUMNS) <= set(parquet.schema_arrow.names):
            raise ValueError(f"Provider file lacks Stack v3 replay columns: {pin.path}")
        identity_total = replay_total = 0
        for group in range(parquet.num_row_groups):
            metadata = parquet.metadata.row_group(group)
            identity_size = projected_bytes(metadata, IDENTITY_COLUMNS)
            identity_total += identity_size
            if identity_total + replay_total > 2 * pin.size:
                raise ValueError(f"Identity projection exceeds the read envelope for {pin.path}")
            targets = find_targets(parquet, group, requests)
            payload_size = projected_bytes(metadata, PAYLOAD_COLUMNS) if targets else 0
            replay_total += payload_size
            if identity_total + replay_total > 2 * pin.size:
                raise ValueError(f"Replay projection exceeds the read envelope for {pin.path}")
            if targets:
                candidates.extend(replay_candidates(parquet, group, first_file_row, targets, normalize))
            groups.append(
                {
                    "index": group,
                    "first_file_row": first_file_row,
                    "rows": metadata.num_rows,
                    "identity_projected_bytes": identity_size,
                    "replay_projected_bytes": payload_size,
                }
            )
            first_file_row += metadata.num_rows
        if first_file_row != parquet.metadata.num_rows:
            raise ValueError(f"Provider row-group totals differ from the footer: {pin.path}")
    return {
        "rows_read": first_file_row,
        "identity_projected_bytes": identity_total,
        "replay_projected_bytes": replay_total,
        "row_groups": groups,
        "candidates": candidates,
        "elapsed_seconds": monotonic() - started,
    }


def validate_receipt(receipt: dict, expected: dict, requests: RequestIdentities) -> None:
    """Reject mismatched bindings, non-contiguous coverage, and invalid candidates."""
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Receipt is bound to different inputs: {expected['file_index']}")
    rows = identity_bytes = replay_bytes = 0
    for index, group in enumerate(receipt["row_groups"]):
        if group["index"] != index or group["first_file_row"] != rows:
            raise ValueError(f"Non-contiguous row groups: {expected['file_index']}")
        for field in ("rows", "identity_projected_bytes", "replay_projected_bytes"):
            if type(group[field]) is not int or group[field] < 0:
                raise ValueError(f"Invalid row-group {field}: {expected['file_index']}")
        rows += group["rows"]
        identity_bytes += group["identity_projected_bytes"]
        replay_bytes += group["replay_projected_bytes"]
    if (
        rows != receipt["rows_read"]
        or identity_bytes != receipt["identity_projected_bytes"]
        or replay_bytes != receipt["replay_projected_bytes"]
        or identity_bytes + replay_bytes > 2 * expected["pin"]["size"]
    ):
        raise ValueError(f"Receipt row or byte totals disagree: {expected['file_index']}")
    previous = -1
    for candidate in receipt["candidates"]:
        file_row, repo_id, commit_id, doc_id = (candidate[key] for key in ("file_row", "repo_id", "commit_id", "id"))
        if (
            type(file_row) is not int
            or not previous < file_row < rows
            or type(repo_id) is not int
            or (commit_id is not None and (not isinstance(commit_id, str) or not commit_id))
            or not requests.matches(repo_id, commit_id)
            or (doc_id is not None and (not isinstance(doc_id, str) or not HERO_ID.fullmatch(doc_id)))
        ):
            raise ValueError(f"Invalid candidate at file {expected['file_index']}, row {file_row}")
        previous = file_row


def run(
    config_uri: str,
    config_sha256: str,
    output_prefix: str,
    *,
    file_indexes: Sequence[int] = (),
    partition_offset: int | None = None,
    partitions: int | None = None,
) -> None:
    """Write one independently reusable receipt for each assigned provider file."""
    config_raw = read_bounded(config_uri, CONFIG_LIMIT)
    if hashlib.sha256(config_raw).hexdigest() != config_sha256:
        raise ValueError("Stack v3 recovery configuration failed its SHA-256 check")
    config = json.loads(config_raw)
    snapshot = Snapshot(config["revision"], tuple(ParquetPin(**pin) for pin in config["files"]))
    if not file_indexes:
        job = get_job_info()
        if job is None or partition_offset is None or partitions is None:
            raise ValueError("Partition scans require an Iris task, partition offset and partition count")
        if not 0 <= partition_offset < partition_offset + job.num_tasks <= partitions <= len(snapshot.files):
            raise ValueError("Iris replicas exceed the configured partition range")
        file_indexes = range(partition_offset + job.task_index, len(snapshot.files), partitions)
    elif partition_offset is not None or partitions is not None:
        raise ValueError("Use explicit file indexes or Iris partitions")
    if len(set(file_indexes)) != len(file_indexes) or any(not 0 <= i < len(snapshot.files) for i in file_indexes):
        raise ValueError("File indexes must be unique and in the pinned inventory")

    recipe_data = config["recipe"]
    recipe = ReconstructionRecipe(
        **(
            recipe_data
            | {
                "transform": ProviderTransform(recipe_data["transform"]),
                "drop_fields": tuple(recipe_data.get("drop_fields", ())),
            }
        )
    )
    if recipe.transform != ProviderTransform.STACK_V3:
        raise ValueError("Stack v3 recovery requires its frozen transform")
    normalize = provider_normalizer(recipe)
    requests = load_identities(config["requests"])
    for file_index in file_indexes:
        pin = snapshot.files[file_index]
        expected = {
            "file_index": file_index,
            "pin": asdict(pin),
            "config_sha256": config_sha256,
            "revision": snapshot.revision,
            "requests_sha256": config["requests"]["sha256"],
            "complete": True,
        }
        uri = prefix_join(output_prefix, f"files/{file_index:05d}.json")
        fs, key = filesystem_for(uri)
        if fs.exists(key):
            validate_receipt(json.loads(read_bounded(uri, RECEIPT_LIMIT)), expected, requests)
            logger.info("Reused verified receipt %s", uri)
            continue

        report = expected | scan_file(snapshot, pin, requests, normalize)
        validate_receipt(report, expected, requests)
        data = (json.dumps(report, separators=(",", ":"), sort_keys=True) + "\n").encode()
        if len(data) > RECEIPT_LIMIT:
            raise ValueError(f"Receipt exceeds its metadata budget: {pin.path}")
        fs.makedirs(str(Path(key).parent), exist_ok=True)
        fs.pipe_file(key, data, mode="create")
        if read_bounded(uri, RECEIPT_LIMIT) != data:
            raise ValueError(f"Provider receipt failed readback: {uri}")
        logger.info(
            "Completed %s: %d rows, %d candidates, %d identity bytes, %d replay bytes, %.1fs",
            uri,
            report["rows_read"],
            len(report["candidates"]),
            report["identity_projected_bytes"],
            report["replay_projected_bytes"],
            report["elapsed_seconds"],
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--file-index", action="append", type=int, default=[])
    parser.add_argument("--partition-offset", type=int)
    parser.add_argument("--partitions", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("huggingface_hub.utils._http").addFilter(RedactSignedUrls())
    run(
        args.config,
        args.config_sha256,
        args.output_prefix,
        file_indexes=args.file_index,
        partition_offset=args.partition_offset,
        partitions=args.partitions,
    )


if __name__ == "__main__":
    main()
