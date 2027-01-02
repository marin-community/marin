# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the Marin train_lm recipe with local token caches and no Haliax."""

import json
import math
import os
import sys
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from fray.types import ResourceConfig
from levanter.checkpoint import resolve_checkpoint
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.models.llama_native import NativeLlamaConfig
from levanter.optim.config import AdamConfig
from levanter.store.cache import CacheMetadata, SerialCacheWriter
from levanter.tokenizers import load_tokenizer
from levanter.tracker.json_file import JsonFileTrackerConfig
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from marin.execution.artifact import ArtifactRecord, write_record
from marin.execution.lazy import materialized_config
from marin.experiment.data import tokenized
from marin.experiment.train import train_lm
from marin.processing.tokenize.tokenize import TokenizedCache
from marin.training.levanter import run_levanter_train_lm


def check_training(root: Path):
    tokenizer_path = str(root / "tokenizer")
    vocab = {str(i): i for i in range(128)}
    PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="1")), eos_token="0").save_pretrained(
        tokenizer_path
    )
    processor = TextLmDatasetFormat().build_preprocessor(load_tokenizer(tokenizer_path))
    metadata = CacheMetadata(preprocessor_metadata=processor.metadata)
    version = "2026.06.28"
    corpus = tokenized("corpus", source="corpus.jsonl", tokenizer=tokenizer_path, version=version)
    cache = corpus.path(str(root))
    rng = np.random.default_rng(42)
    for split, count in (("train", 64), ("validation", 8)):
        rows = [{"input_ids": rng.integers(1, 128, size=16, dtype=np.int32)} for _ in range(count)]
        with SerialCacheWriter(str(Path(cache) / split), rows[0], metadata=metadata) as writer:
            writer.write_batch(rows)
    write_record(
        ArtifactRecord(
            name=corpus.name,
            version=version,
            output_path=cache,
            result_type=f"{TokenizedCache.__module__}.{TokenizedCache.__qualname__}",
            config={"tokenizer": tokenizer_path, "format": {"text_key": "text"}},
        )
    )
    model = NativeLlamaConfig(
        vocab_size=128, hidden_dim=32, intermediate_dim=64, num_layers=1, num_heads=4, num_kv_heads=2, max_seq_len=16
    )
    recipe = train_lm(
        name="native",
        version=version,
        model=model,
        optimizer=AdamConfig(learning_rate=1e-3, warmup=0, lr_schedule="constant"),
        datasets={corpus: 1.0},
        batch_size=2,
        seq_len=16,
        num_train_steps=2,
        z_loss_weight=1e-4,
        evals=None,
        steps_per_eval=1,
        resources=ResourceConfig.with_cpu(),
        run_id="native",
    )
    pod = materialized_config(recipe, str(root))
    config = pod.train_config

    def run(steps: int, output: str, *, resume: bool) -> tuple[float, float]:
        trainer = replace(
            config.trainer,
            num_train_steps=steps,
            load_checkpoint=resume,
            tracker=JsonFileTrackerConfig(output_path=str(root)),
            log_dir=root,
            log_jaxprs=False,
            log_xla_hlo=False,
        )
        run_levanter_train_lm(replace(pod, output_path=output, train_config=replace(config, trainer=trainer)))
        metrics = json.loads((root / "eval_results.json").read_text())
        assert metrics["global_step"] == steps - 1 and math.isfinite(metrics["train/loss"])
        assert math.isfinite(metrics["eval/loss"])
        checkpoint = resolve_checkpoint(str(Path(output) / "checkpoints"))
        assert checkpoint.metadata["step"] == steps - 1
        assert checkpoint.metadata["levanter_model"] == model.checkpoint_metadata()["levanter_model"]
        return metrics["train/loss"], metrics["eval/loss"]

    assert pod.output_path is not None
    run(1, pod.output_path, resume=False)
    eval_log = Path(pod.output_path) / "checkpoints" / "eval_metrics.jsonl"
    previous = eval_log.read_text().splitlines()
    resumed = run(2, pod.output_path, resume=True)
    # A deterministic restart would match the final losses but also evaluate step 0 again.
    appended = eval_log.read_text().splitlines()[len(previous) :]
    assert {json.loads(line)["step"] for line in appended} == {1}
    continuous = run(2, str(root / "continuous"), resume=False)
    np.testing.assert_allclose(resumed, continuous, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    assert find_spec("haliax") is None
    with TemporaryDirectory() as directory:
        os.environ["MARIN_PREFIX"] = directory
        os.environ["MARIN_TEMP_PREFIX"] = directory
        check_training(Path(directory))
    assert "haliax" not in sys.modules
