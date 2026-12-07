# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bake one task's grader environment in-region to verify the sized build jobs.

The mix_h8 repair's environment builds failed three times on build-job sizing; this
driver rebuilds exactly one retained row's grader context through the landed bake and
publishes it through the maintained Iris image builder, so a sizing fix is verified by
a single small build before any full repair run resubmits (ruling 2026-11-29). The row
is read from the repair config's pinned retained release; nothing else of the
population is touched.
"""

import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from iris.cluster.client.job_info import get_job_info
from rigging.secrets import get_secret, require_secret
from taskcompendium.models import Source
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskforge.sandbox.image_builder import RegistryCredential

from experiments.post_training.task_curation.ingest_stages.converter_binding import load_converter
from experiments.post_training.task_curation.ingest_stages.environment_build import (
    REGISTRY_CREDENTIAL_ENV,
    bake_environment,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import load_ingest_config


def first_row(config_path: str) -> RawRow:
    """The retained release's first carrier row, read at the config's pinned revision."""
    policy = load_ingest_config(Path(config_path))
    parquet = hf_hub_download(
        repo_id=policy.upstream.repository,
        repo_type="dataset",
        revision=policy.upstream.revision,
        filename=policy.upstream.path,
    )
    row = pq.ParquetFile(parquet).read_row_group(0).to_pylist()[0]
    source = Source(
        dataset=policy.upstream.repository,
        revision=policy.upstream.revision,
        row=row.get("path", row["id"]),
        importer_revision=policy.upstream.revision,
    )
    return RawRow(id=row["id"], source=source, data=row)


def bake_first_grader(config_path: str) -> dict:
    """Convert the first retained row and bake its grader environment with sized jobs."""
    policy = load_ingest_config(Path(config_path))
    binding = load_converter(policy.converter_module)
    row = first_row(config_path)
    converted = binding.convert(row, ConversionContext({}, None))
    if isinstance(converted, ImportRejection):
        raise ValueError(f"the first retained row does not convert: {converted.reason}: {converted.detail}")
    task_spec = converted.task
    started = time.monotonic()
    task, entry = bake_environment(
        task_spec,
        grader=True,
        controller_url=get_job_info().controller_address,
        credential=RegistryCredential.from_json(require_secret(REGISTRY_CREDENTIAL_ENV)),
        pull_config=get_secret("GHCR_READ_PULL_DOCKER_CONFIG"),
    )
    return {
        "source_id": policy.source_id,
        "task_id": task_spec.id,
        "role": entry["role"],
        "image": entry["image"],
        "identity": entry["identity"],
        "seconds_to_bake": round(time.monotonic() - started, 1),
        "baked_setup_commands": len(task.grader.environment.setup_commands or ()),
        "mirrored_bases": entry.get("mirrored_bases", {}),
    }


def main(argv: list[str] | None = None) -> int:
    config_path = (argv or sys.argv[1:])[0]
    print(json.dumps(bake_first_grader(config_path), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
