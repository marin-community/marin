# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The qualified max-length layout for future Mochi campaign and LR rounds."""

import copy
import dataclasses

from skyrlrecipe import ContextBudget

from experiments.post_training.long_loop.round_runner import AdoptedRlRound

ROUTER_STRESS_MANIFEST = (
    "s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/"
    "lr-step-results/20261129-oom-shapes-r2/router-stress-manifest.json"
)
ROUTER_STRESS_SHA256 = "aa6b902f8b5ae11749a630d69120ab4ed4bd2d3f1d4d8896a13e6f8249cbd76a"


def qualified_mochi_round(spec: AdoptedRlRound) -> AdoptedRlRound:
    """Apply the tested layout and mandatory capacity guard without changing the control record."""
    recipe = copy.deepcopy(spec.rl.recipe)
    budget = ContextBudget.model_validate(recipe["context_budget"])
    if budget.request_window_tokens > 131072 or budget.response_budget_tokens > 98304:
        raise ValueError("The qualified Mochi layout covers at most 131072 context and 98304 response tokens")
    megatron = recipe["trainer"]["policy"]["megatron_config"]
    megatron.update(
        output_projection_chunk_size=None,
        memory_profile={
            "enabled": True,
            "max_sequence_length": 131072,
            "max_response_length": 98304,
            "valid_token_counts": [85557],
            "minimum_headroom_fraction": 0.1,
            "replay_manifest_uri": ROUTER_STRESS_MANIFEST,
            "replay_manifest_sha256": ROUTER_STRESS_SHA256,
        },
    )
    megatron.setdefault("transformer_config_kwargs", {})["grug_checkpoint_cpu_offload"] = True
    return dataclasses.replace(
        spec,
        rl=dataclasses.replace(
            spec.rl,
            recipe=recipe,
            role_plan={**spec.rl.role_plan, "policy_num_nodes": 24, "policy_num_gpus_per_node": 4},
            megatron={
                **spec.rl.megatron,
                "tensor_model_parallel_size": 1,
                "pipeline_model_parallel_size": 24,
                "context_parallel_size": 4,
                "expert_model_parallel_size": 4,
                "expert_tensor_parallel_size": 1,
            },
            execution={**spec.rl.execution, "memory": "813GiB", "disk": "2TB", "role_topology": "nvlink.domain.sliced"},
        ),
    )
