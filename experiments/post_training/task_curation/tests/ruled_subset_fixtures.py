# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stored task/runtime rows for byte-preserving subset tests."""

import hashlib
import json
from collections.abc import Iterable

from experiments.post_training.task_curation.tests.prebuilt_fixtures import prebuilt_task


def stored_task_rows(task_ids: Iterable[str]) -> list[dict]:
    result = []
    for task_id in task_ids:
        packet = json.loads(prebuilt_task(task_id)["lowered_task_spec"])
        encoded = json.dumps(packet["task"], separators=(",", ":"))
        result.append(
            {
                "task_spec": encoded,
                "task_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
                "runtime": json.dumps(packet["runtime"]),
                "original_column": task_id,
            }
        )
    return result
