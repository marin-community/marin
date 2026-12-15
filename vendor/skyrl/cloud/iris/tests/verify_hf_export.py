# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify an export in the isolated SkyRL CPU test environment."""

import json
import argparse
from pathlib import Path

from cloud.iris.hf_model_cache import stage_artifact_model
from skyrl_train.hf_model_io import verify_completed_hf_model_export
from skyrl_train.models.grug_moe import GRUG_SPLIT_EXPERT_SCHEMA_VERSION, GrugMoeConfig, select_routed_expert_schema
from skyrl_train.tokenizer import create_tokenizer, validate_checkpoint_vocabulary


def _verify_grug_weights(root: Path) -> None:
    config = GrugMoeConfig.from_pretrained(root)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    assert config.grugmoe_artifact_schema_version == 3
    assert str(config.dtype) == "torch.bfloat16"
    layout = select_routed_expert_schema(config.grugmoe_artifact_schema_version, set(index["weight_map"]))
    assert layout == GRUG_SPLIT_EXPERT_SCHEMA_VERSION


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
    _verify_grug_weights(root)


def verify_levanter_export(export_path: str) -> None:
    verify_completed_hf_model_export(export_path)
    _verify_grug_weights(Path(export_path))


def main() -> None:
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("levanter").add_argument("export_path")
    hero = modes.add_parser("hero-sft")
    hero.add_argument("export_path")
    hero.add_argument("staging_path", type=Path)
    args = parser.parse_args()
    if args.mode == "hero-sft":
        verify_hero_sft_export(args.export_path, args.staging_path)
    else:
        verify_levanter_export(args.export_path)


if __name__ == "__main__":
    main()
