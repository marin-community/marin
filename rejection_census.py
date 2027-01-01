# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Report why ProgramGym packages are deferred by the converter, by detail, over a sample of archives."""

import json
import os
import sys
from collections import Counter

sys.path.insert(0, ".")

import fsspec

from experiments.post_training.atlas_v2.adapters.s3_store import open_object_store
from experiments.post_training.task_curation.sources import all_sources
from taskcompendium.models import Source
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

BASE = "s3://marin-us-east-02a/marin/scratch/atlas-manager/repair-programgym-155"
STORAGE = f"{BASE}/storage4"
SOURCE_ID = "ProgramGym:programgym-1648"
REVISION = "f5316a06083461745124f8e12b290b4733356402"
STRIDE = int(os.environ.get("STRIDE", "20"))


def main() -> None:
    store = open_object_store(STORAGE)
    manifest_uri = (
        f"{STORAGE}/raw/programgym-programgym-1648/{REVISION}/manifest-868b8e7a7aab.json"
    )
    fs, path = fsspec.core.url_to_fs(manifest_uri, skip_instance_cache=True)
    with fs.open(path, "rb") as handle:
        manifest = json.load(handle)
    files = sorted(manifest["files"], key=lambda entry: entry["relpath"])[::STRIDE]
    print(f"SAMPLE {len(files)} of {len(manifest['files'])}", flush=True)

    raw = all_sources()[SOURCE_ID]
    recipe = raw.config
    context = ConversionContext({}, None)
    details: Counter[str] = Counter()
    converted = 0
    for index, entry in enumerate(files, start=1):
        name = entry["relpath"].split("/")[-1].removesuffix(".tar.gz")
        archive = store.read_bytes_verified(entry["s3_uri"], expected_sha256=entry["sha256"])
        row = RawRow(
            id=name,
            source=Source(dataset=SOURCE_ID, revision=REVISION, row=name, importer_revision="probe"),
            data={"name": name, "archive": archive},
        )
        result = recipe.convert(row, context)
        if isinstance(result, ImportRejection):
            details[f"{result.reason}: {result.detail}"[:160]] += 1
        else:
            converted += 1
        if index % 10 == 0:
            print(f"PROGRESS {index}/{len(files)}", flush=True)

    print(f"CONVERTED {converted} DEFERRED {sum(details.values())}", flush=True)
    for detail, count in details.most_common(15):
        print(f"DETAIL {count} {detail}", flush=True)


if __name__ == "__main__":
    main()
