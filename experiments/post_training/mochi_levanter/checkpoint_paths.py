# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from urllib.parse import quote

from vendor.skyrl.marinskyrl.resource_locator import join_resource_path


def learner_attempt_root(policy_dir: str, attempt_id: str) -> str:
    """Locate the native policy written by one attempt."""
    if not attempt_id:
        raise ValueError("Native checkpoints require a SkyRL attempt ID")
    return join_resource_path(policy_dir, f"attempt-{quote(attempt_id, safe='')}")
