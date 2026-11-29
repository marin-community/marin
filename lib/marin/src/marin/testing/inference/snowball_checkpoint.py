# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint loading for the vendored Snowball training model."""

import json
from typing import Any

import draccus
import jax
from rigging.filesystem.storage_path import StoragePath

# The vendored experiment path is the immutable training source for Snowball.
from experiments.june_tpu_67b_a2b.moe.export_hf_bf16 import (
    apply_pending_qb_betas as apply_pending_qb_betas,
)
from experiments.june_tpu_67b_a2b.moe.export_hf_bf16 import load_june_checkpoint
from experiments.june_tpu_67b_a2b.moe.model import GrugModelConfig as VendoredGrugModelConfig
from experiments.june_tpu_67b_a2b.moe.model import Transformer as VendoredTransformer
from marin.testing.inference.snowball import SNOWBALL


def read_executor_info() -> dict[str, Any]:
    return json.loads(StoragePath(SNOWBALL.executor_info_path).read_text())


def decode_vendored_config(executor_info: dict[str, Any]) -> VendoredGrugModelConfig:
    return draccus.decode(VendoredGrugModelConfig, executor_info["config"]["model"])


def load_checkpoint(
    config: VendoredGrugModelConfig,
    mesh: jax.sharding.Mesh,
) -> tuple[VendoredTransformer, jax.Array]:
    return load_june_checkpoint(config, SNOWBALL.checkpoint_path, mesh)
