# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run and audit a bounded HPLT capacity wave without changing source checkpoints."""

import argparse
import hashlib
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import pyarrow as pa
import requests
from iris.cluster.client.job_info import get_job_info

from experiments.datakit.scripts.hero_row_locations import hplt_projection, original_rows, source_provider_projection
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    MIB,
    pinned_json,
    publish_marker,
    read_bytes,
    require,
    sha256,
    stable_json,
)

WAVE_SCHEMA = "hero-hplt-v3-bounded-wave-v1"
WAVE_RECEIPT_SCHEMA = "hero-hplt-v3-bounded-wave-receipt-v1"
LOG = logging.getLogger(__name__)
BODY_PROGRESS_INTERVAL = 1024 * MIB


class BodyProgress:
    """Measure original transfer progress without changing the checked transport bytes."""

    def __init__(self, raw, index: int, size: int):
        self.raw = raw
        self.index = index
        self.size = size
        self.completed = 0
        self.digest = hashlib.md5(usedforsecurity=False)
        self.next_report = BODY_PROGRESS_INTERVAL
        self.started = monotonic()

    def read(self, size):
        data = self.raw.read(size)
        self.completed += len(data)
        self.digest.update(data)
        if self.completed >= self.next_report:
            LOG.info(
                "HPLT original body progress file=%d bytes=%d expected=%d elapsed=%.2f",
                self.index,
                self.completed,
                self.size,
                monotonic() - self.started,
            )
            self.next_report += BODY_PROGRESS_INTERVAL
        return data

    def tell(self):
        return self.raw.tell()

    def close(self):
        self.raw.close()

    def release_conn(self):
        self.raw.release_conn()


class WaveSession(requests.Session):
    """Report decodable original-body progress for one pinned file and GET."""

    def __init__(self, file: dict):
        super().__init__()
        self.file = file
        self.started_body = False
        self.body: BodyProgress | None = None

    def get(self, url, **kwargs):
        require(not self.started_body and url == self.file["uri"], "HPLT wave attempted an unplanned original body read")
        self.started_body = True
        response = super().get(url, **kwargs)
        self.body = BodyProgress(response.raw, self.file["index"], self.file["max_bytes"])
        response.raw = self.body
        return response


def file_binding(plan: dict, digest: str) -> str:
    """Compute the original provider file binding shared with its source worker."""
    return sha256(
        stable_json(
            {
                "source": plan["source"],
                "provider_eligibility": plan["provider_eligibility"],
                "provider_inventory_sha256": source_provider_projection.provider_identity(plan),
                "worker_sha256": sha256(Path(hplt_projection.__file__).read_bytes()),
                "plan_sha256": digest,
            }
        )
    )


def load_wave(
    plan: dict, plan_digest: str, wave_path: str, wave_digest: str, output: str, cap: int
) -> tuple[dict, str, str]:
    """Verify a disjoint bounded wave and its independently checked pilot evidence."""
    wave = pinned_json(wave_path, wave_digest, MIB)
    binding = file_binding(plan, plan_digest)
    root = f"{output.rstrip('/')}/binding={binding}/files"
    indices = wave["provider_file_indices"]
    files = plan["provider_files"]
    canary_index = plan["canary_file_index"]
    require(
        wave["schema"] == WAVE_SCHEMA
        and wave["source_plan_sha256"] == plan_digest
        and indices
        and indices == sorted(set(indices))
        and all(0 <= index < len(files) for index in indices)
        and canary_index not in indices
        and sum(files[i]["original_pin"]["size"] for i in indices) == wave["maximum_provider_body_bytes"] == cap,
        "HPLT wave differs from the authorized original file or byte assignment",
    )
    ref = wave["prior_canary"]
    prefix = f"{root}/file={canary_index:06d}"
    require(ref["path"] == prefix + "/_complete.json", "HPLT wave pilot used another checkpoint root")
    pilot = pinned_json(ref["path"], ref["sha256"], MIB)
    hplt_projection.validate_file_report(pilot, files[canary_index], binding, prefix)
    require(len(pilot["anchor_matches"]) == 2, "HPLT wave lacks both audited original pilot witnesses")
    return wave, root, binding


def audit_wave(plan: dict, wave: dict, digest: str, root: str, binding: str) -> dict:
    """Verify all checkpoints, original MD5s, bytes and measured transport rates."""
    reports: list[dict] = []
    for index in wave["provider_file_indices"]:
        path = f"{root}/file={index:06d}"
        marker = path + "/_complete.json"
        raw = read_bytes(marker, MIB)
        receipt = json.loads(raw)
        evidence = hplt_projection.validate_file_report(receipt, plan["provider_files"][index], binding, path)
        require(raw == stable_json(receipt), "HPLT capacity checkpoint is noncanonical")
        original_rows.read_table(receipt["payload"], original_rows.PROVIDER_SCHEMA, hplt_projection.MAX_FILE_PAYLOAD)
        reports.append(
            {
                "index": index,
                "receipt": {"path": marker, "sha256": sha256(raw)},
                **evidence,
                **{
                    field: receipt[field]
                    for field in ("elapsed_seconds", "network_seconds", "HTTP_body_requests", "HTTP_HEAD_requests")
                },
            }
        )
    read = sum(item["read_bytes"] for item in reports)
    require(
        read == wave["maximum_provider_body_bytes"], "Lower-level HPLT byte counts differ from the exact capacity plan"
    )
    return {
        "schema": WAVE_RECEIPT_SCHEMA,
        "wave_plan_sha256": digest,
        "original_file_binding_sha256": binding,
        "original_coordinate_payloads_verified": True,
        "files": reports,
        "provider_body_bytes": read,
        "raw_rows": sum(item["raw_rows"] for item in reports),
        "projected_rows": sum(item["projected_rows"] for item in reports),
        "longest_task_seconds": max(item["elapsed_seconds"] for item in reports),
    }


def main() -> None:
    """Run one original file per Iris replica or verify all six completed receipts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("scan", "seal"))
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--wave-plan", required=True)
    parser.add_argument("--wave-plan-sha256", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--maximum-provider-body-bytes", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    plan = hplt_projection.load_plan(args.plan, args.plan_sha256)
    require(args.output_root.startswith(original_rows.PRIVATE), "HPLT wave must stay in private east-region storage")
    wave, root, binding = load_wave(
        plan, args.plan_sha256, args.wave_plan, args.wave_plan_sha256, args.output_root, args.maximum_provider_body_bytes
    )
    if args.stage == "seal":
        sealed = audit_wave(plan, wave, args.wave_plan_sha256, root, binding)
        path = f"{args.output_root.rstrip('/')}/binding={binding}/wave={args.wave_plan_sha256}/_complete.json"
        publish_marker(path, sealed)
        print(json.dumps({"path": path, "sha256": sha256(stable_json(sealed))}, sort_keys=True))
        return
    job = get_job_info()
    require(job is not None and job.num_tasks == len(wave["provider_file_indices"]), "HPLT wave task count changed")
    assert job is not None
    index = wave["provider_file_indices"][job.task_index]
    file = plan["provider_files"][index]
    with TemporaryDirectory(prefix="hero-hplt-wave-") as temp, WaveSession(file) as session:
        try:
            _, evidence = hplt_projection.checkpoint_file(
                plan, binding, root, index, Path(temp), canary=False, session=session
            )
        except Exception:
            if (body := session.body) is not None:
                pin = file["original_pin"]
                LOG.error(
                    "HPLT failed original file=%d observed_bytes=%d expected_bytes=%d observed_md5=%s expected_md5=%s",
                    index,
                    body.completed,
                    pin["size"],
                    body.digest.hexdigest(),
                    pin["md5"],
                )
            raise
    LOG.info(
        "Verified original HPLT file %d: %d native coordinates, %d compressed body bytes",
        index,
        evidence["projected_rows"],
        evidence["read_bytes"],
    )


if __name__ == "__main__":
    main()
