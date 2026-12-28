# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the programmatic Grug training path in a minimal Marin installation."""

import json
import math
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import jax.numpy as jnp
from fray.cluster import ResourceConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.datasets import DirectDatasetComponent, LmDataConfig
from levanter.data.text.examples import LmExample
from levanter.distributed import DistributedConfig
from levanter.optim.grugmuon import GrugMuonConfig
from levanter.tracker.json_file import JsonFileTrackerConfig
from levanter.trainer import TrainerConfig

from experiments.grug.base.model import GrugModelConfig
from experiments.grug.base.train import BackwardFlowConfig, GrugEvalConfig, GrugRunConfig, GrugTrainerConfig, run_grug


def check_training(directory: Path):
    assert find_spec("haliax") is None
    dataset = ListAsyncDataset([LmExample.causal(jnp.arange(8, dtype=jnp.int32) + i) for i in range(8)])
    data = LmDataConfig(
        components={"direct": DirectDatasetComponent(datasets={"train": dataset, "validation": dataset})},
        vocab_size=64,
        tokenizer="passthrough",
    )
    model = GrugModelConfig(
        vocab_size=64, hidden_dim=32, intermediate_dim=64, num_layers=1, num_heads=2, num_kv_heads=2, max_seq_len=8
    )
    for steps in (1, 2):
        trainer = TrainerConfig(
            id="array-training",
            num_train_steps=steps,
            train_batch_size=2,
            load_checkpoint=steps > 1,
            tracker=JsonFileTrackerConfig(output_path=str(directory)),
            require_accelerator=False,
            use_explicit_mesh_axes=True,
            distributed=DistributedConfig(initialize_jax_distributed=False),
            log_dir=directory / "logs",
            checkpointer=CheckpointerConfig(base_path=str(directory / "checkpoints")),
        )
        config = GrugRunConfig(
            model=model,
            data=data,
            resources=ResourceConfig.with_cpu(),
            optimizer=GrugMuonConfig(),
            trainer=GrugTrainerConfig(trainer=trainer, log_every=1, backward_flow=BackwardFlowConfig(interval=0)),
            eval=GrugEvalConfig(
                eval_batch_size=2,
                steps_per_eval=1,
                max_eval_batches=1,
                compute_bpb=False,
                eval_current=True,
                eval_ema=False,
            ),
        )
        run_grug(config)
        metrics = json.loads((directory / "eval_results.json").read_text())
        assert math.isfinite(metrics["train/loss"])
        assert math.isfinite(metrics["eval/loss"])
        assert metrics["global_step"] == steps - 1, metrics["global_step"]


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        check_training(Path(tmp))
