# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.mochi_assets import MOCHI_EXPORT_ID
from experiments.post_training.mochi_levanter.check_throughput import ARCHIVE_SHA256, TOKENS_SHA256, warm_throughput


def _capture() -> dict:
    return {
        "workload": "capture",
        "objective": "ppo",
        "gpu_count": 64,
        "gpu_variant": "GB200",
        "export_id": MOCHI_EXPORT_ID,
        "bank_sha256": ARCHIVE_SHA256,
        "microbatch_rows": 16,
        "profile_last_update": True,
        "updates": [
            {
                "step": step,
                "input_step": step,
                "token_sha256": TOKENS_SHA256,
                "packed_shape": [1, 16, 262144],
                "longest_document": 262144,
                "nonpadding": 4194304,
                "targets": 262144,
                "dropped": 0,
                "compile_seconds": 5.0,
                "update_seconds": seconds,
            }
            for step, seconds in enumerate((60.0, 20.0, 40.0, 50.0), start=1)
        ],
    }


def test_aggregate_uses_warm_tokens_and_time_and_excludes_only_the_profiled_tail():
    result = _capture()
    assert warm_throughput(result) == (2, 8388608 / 60)
    result["profile_last_update"] = False
    assert warm_throughput(result) == (3, 12582912 / 110)


@pytest.mark.parametrize("change", [{"token_sha256": "0" * 64}, {"dropped": 1}, {"longest_document": 21840}])
def test_even_excluded_steps_must_match_the_capture(change):
    result = _capture()
    result["updates"][0].update(change)
    with pytest.raises(ValueError, match="Invalid full-context update 1"):
        warm_throughput(result)
