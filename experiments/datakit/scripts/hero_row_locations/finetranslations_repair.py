# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resume a digest-pinned FineTranslations wave with staggered pre-body Hub lookups."""

import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import pyarrow as pa
from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.scripts.hero_row_locations import (
    finetranslations_projection as projection,
)
from experiments.datakit.scripts.hero_row_locations import (
    original_rows,
)
from experiments.datakit.scripts.hero_row_locations.finetranslations_resolver import ScheduledResolver
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.provider_locators import verify_provider_pins
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import (
    pinned_json,
    publish_marker,
    require,
    sha256,
    stable_json,
)
from experiments.datakit.scripts.metadata_cluster_reconstruction import _recipe
from experiments.datakit.store.provider_reconstruction import provider_normalizer

LOG = logging.getLogger(__name__)


def project_file(scope: dict, file: dict, expected: dict, replay, resolver: ScheduledResolver) -> tuple[pa.Table, dict]:
    """Resolve the exact pinned original independently from the body budget."""
    read_cap = expected["projected_bytes"] + expected["footer_bytes"]
    location = resolver.resolve(lambda: projection.verified_cdn_location(scope, file), file["index"])
    with projection.open_original(scope, file, read_cap=read_cap, signed_location=location) as (reader, transport):
        footer, layout = projection.footer_proof(reader)
        require(layout == expected, "FineTranslations original footer differs from the frozen plan")
        table, _ = projection.project_rows(reader, footer, replay, file["index"], ())
        require(reader.bytes_read == read_cap, "FineTranslations exact projected original bytes differ from the footer")
    return table, {
        "read_bytes": transport["provider_range_response_body_bytes"],
        "range_requests": transport["provider_range_requests"],
        "range_throttles": transport["provider_range_throttles"],
        "range_transient_errors": transport["provider_range_transient_errors"],
    }


def repair_task(
    inventory: dict, footer: dict, binding: dict, root: str, wave: dict, digest: str, task: int, work: Path
) -> None:
    """Reuse existing immutable file proofs and bound the work to the disjoint repair assignment."""
    assignment = wave["ranks"][task]
    rank = assignment["rank"]
    indices = assignment["file_indices"]
    target = f"{root}/wave={digest}/rank={rank:05d}.json"
    fs, key = filesystem_for(target)
    require(not fs.exists(key), "FineTranslations repair rank already finished")
    scope = projection.provider_scope(inventory)
    verify_provider_pins(scope, indices, verify_xet=False)
    replay = provider_normalizer(_recipe(inventory["frozen_recipe"]))
    resolver = ScheduledResolver(task, len(wave["ranks"]))
    start = monotonic()
    reports = []

    def project(file, expected):
        return project_file(scope, file, expected, replay, resolver)

    for index in indices:
        fs, key = filesystem_for(f"{root}/file={index:06d}/_complete.json")
        reused = fs.exists(key)
        started = monotonic()
        table, proof = projection.projection_report(
            index, root, binding, scope["files"][index], footer["files"][index], work=work, replay=project
        )
        reports.append({**proof, "reused": reused, "seconds": monotonic() - started})
        LOG.info("Verified FineTranslations file %d (%d projected rows, cached=%s)", index, len(table), reused)
    verify_provider_pins(scope, indices, verify_xet=False)
    publish_marker(
        target,
        {
            "schema": projection.WAVE_RECEIPT_SCHEMA,
            "wave_plan_sha256": digest,
            "binding": binding,
            "production_rank": rank,
            "seconds": monotonic() - start,
            "resolver_requests": resolver.requests,
            "resolver_throttles": resolver.throttles,
            "resolver_wait_seconds": resolver.wait_seconds,
            "files": reports,
        },
    )


def main() -> None:
    """Run the paced repair worker against the exact existing production file binding."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "inventory",
        "inventory-sha256",
        "footer-plan",
        "footer-plan-sha256",
        "output-root",
        "wave-plan",
        "wave-plan-sha256",
        "expected-production-root",
    ):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--production-tasks", type=int, required=True)
    parser.add_argument("--maximum-provider-body-bytes", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    require(args.output_root.startswith(original_rows.PRIVATE), "FineTranslations repair must stay private and regional")
    inventory = projection.load_inventory(args.inventory, args.inventory_sha256)
    footer = pinned_json(args.footer_plan, args.footer_plan_sha256, projection.MAX_PLAN)
    binding = projection.projection_binding(
        inventory, args.inventory_sha256, footer, args.footer_plan_sha256, args.production_tasks
    )
    root = args.output_root.rstrip("/") + f"/projection/binding={sha256(stable_json(binding))}"
    require(
        root == args.expected_production_root, "FineTranslations repair must reuse the exact frozen file checkpoints"
    )
    wave = projection.load_wave(args.wave_plan, args.wave_plan_sha256, binding, footer, args.maximum_provider_body_bytes)
    require(
        wave["maximum_provider_body_bytes"] == args.maximum_provider_body_bytes,
        "FineTranslations repair original body cap must equal the exact reviewed file assignment",
    )
    task = projection.rank_for_job(None, len(wave["ranks"]))
    with TemporaryDirectory(prefix="hero-finetranslations-repair-") as work:
        repair_task(inventory, footer, binding, root, wave, args.wave_plan_sha256, task, Path(work))


if __name__ == "__main__":
    main()
