# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify an export in the isolated SkyRL CPU test environment."""

import json
import sys
from pathlib import Path

from cloud.iris.hf_model_cache import stage_artifact_model
from skyrl_train.hf_model_io import verify_completed_hf_model_export
from skyrl_train.models.grug_moe import GRUG_SPLIT_EXPERT_SCHEMA_VERSION, GrugMoeConfig, select_routed_expert_schema
from skyrl_train.tokenizer import create_tokenizer, validate_checkpoint_vocabulary


def verify_hero_sft_export(export_path: str, root: Path) -> None:
    stage_artifact_model(export_path, "mochi-sft-test@dev", str(root))
    tokenizer = create_tokenizer(str(root), disable_fast_tokenizer=False)
    validate_checkpoint_vocabulary(
        tokenizer,
        checkpoint_path=str(root),
        checkpoint_revision=None,
        checkpoint_identity="mochi-sft-test@dev",
        tokenizer_identity=str(root),
        disable_fast_tokenizer=False,
    )
    generation = json.loads((root / "generation_config.json").read_text())
    assert generation["eos_token_id"] == [2, 3]
    config = GrugMoeConfig.from_pretrained(root)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    assert config.grugmoe_artifact_schema_version == 3
    assert str(config.dtype) == "torch.bfloat16"
    layout = select_routed_expert_schema(config.grugmoe_artifact_schema_version, set(index["weight_map"]))
    assert layout == GRUG_SPLIT_EXPERT_SCHEMA_VERSION


def main(export_path: str, staging_path: str | None = None) -> None:
    if staging_path is not None:
        verify_hero_sft_export(export_path, Path(staging_path))
    else:
        verify_completed_hf_model_export(export_path)


if __name__ == "__main__":
    main(*sys.argv[1:])
