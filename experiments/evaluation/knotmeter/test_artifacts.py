# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import shutil

from experiments.evaluation.knotmeter.artifacts import publish_manifest, read_cached_manifest, read_record


def test_renewed_manifest_survives_expiry_of_original_store(tmp_path):
    prefix = str(tmp_path)
    receipt = {"archive_uri": "workload-example.tar.zst"}
    original = publish_manifest(prefix, receipt)
    current = publish_manifest(prefix, receipt)

    assert read_record(original) == receipt
    shutil.rmtree(original)
    assert read_cached_manifest(prefix) == receipt
    assert read_record(current) == receipt
