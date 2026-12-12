# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Charge a synthetic malformed reasoning span under a supplied shaping config.

The Mochi loop-judge binding tests (``experiments/post_training/rl_tests/
test_mochi_loop_judge.py``) write one arm's compiled
``trajectory_reward_shaping`` config to a file and run this probe inside the
checkout that Iris will actually launch: it runs the real
``shape_trajectory_rewards`` path over a fixed batch with one recorded marker
violation, then prints the resulting loop advantages, per-row reward
components, and logged metrics as JSON. This exercises the marker-charge path
(``loop_advantages`` at the violation token) and the marker-hit-rate logging in
the runtime that will train, not a re-implementation.
"""

import json
import sys
from pathlib import Path

from cloud.iris import launch_config
from cloud.iris.config_cli import verify_checkout
from skyrl_train.trajectory_runners.trajectory_reward_shaping import shape_trajectory_rewards

verify_checkout(Path(sys.argv[1]), launch_config)

shaping = json.loads(Path(sys.argv[2]).read_text())

count = 2
evidence = [
    [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "turn one"},
        {"role": "user", "content": "out"},
        {"role": "assistant", "content": "turn two"},
        {"role": "user", "content": "out"},
        {"role": "assistant", "content": "turn three"},
        {"role": "user", "content": "out"},
        {"role": "assistant", "content": "turn four"},
    ]
] * count
batch = {
    "prompt_token_ids": [[1] for _ in range(count)],
    "response_ids": [[10, 11, 12] for _ in range(count)],
    "rewards": [-1.0, 1.0],
    "loss_masks": [[1, 1, 1] for _ in range(count)],
    "verification_results": [None] * count,
    "evidence_messages": evidence,
    "stop_reasons": ["stop"] * count,
    "error_treatments": [None] * count,
    "exception_types": [None] * count,
    "server_errors": [None] * count,
    "rollout_metrics": {},
    "reward_shaping_components": None,
    "reward_shaping_loop_spans": None,
    "loop_advantages": None,
    "reward_shaping_versions": None,
    "unshaped_rewards": None,
    # One violated row whose single malformed span is located at response token 1.
    "reasoning_span_violations": [1, 0],
    "reasoning_span_violation_tokens": [[1], []],
    "reasoning_span_token_penalties": [0.0] * count,
}
shape_trajectory_rewards(batch, shaping)
print(
    json.dumps(
        {
            "loop_advantages": batch["loop_advantages"],
            "rewards": batch["rewards"],
            "components": batch["reward_shaping_components"],
            "metrics": batch["rollout_metrics"],
        }
    )
)
