# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The snowball phases hand checkpoints on to each other, and the per-source mixture weights its sources by size.

The phase test runs phases A, B and C of ``snowball.py`` with June's optimizers, shrunk to a few steps, on four CPU
devices (two "nodes" of two), with a tiny model and in-memory data: B starts from A's last checkpoint at twice the
batch, C from B's at twice the sequence length, and a stopped B resumes from its own checkpoint, not A's.
"""

import dataclasses
import json
import logging
import math
from pathlib import Path

import jax
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from haliax import Axis
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.datasets import ConcatDatasetComponent, DatasetComponent, DirectDatasetComponent, LmDataConfig
from levanter.testing.devices import use_test_devices
from levanter.tracker.json_logger import JsonLoggerConfig
from marin.datakit.sources import all_sources
from marin.processing.tokenize.attributes import TokenizedAttrData
from marin.processing.tokenize.store_builder import BuildLevanterStoreConfig, build_levanter_store

from experiments.amd.june_67b_a2b.snowball import (
    PHASES,
    cooldown_optimizer,
    doubled_optimizer,
    microbatches,
    phase_run_config,
)
from experiments.amd.june_67b_a2b.snowball_data import TAIL, VALIDATION_SETS, snowball_data_config
from experiments.amd.june_67b_a2b.test_train_resume import MODEL, LossesByStep
from experiments.amd.june_67b_a2b.train import _run_grug_local
from experiments.june_tpu_67b_a2b.moe.synthetic_benchmark import synthetic_examples

NODES = 2
GPUS_PER_NODE = 2
EXAMPLES = 128
# June's phases at a few steps each: A 0-4 at batch 8, B 4-8 at batch 16, C 8-10 at batch 8 and twice the length.
TINY_PHASES = {
    "A": dataclasses.replace(
        PHASES["A"],
        end_step=4,
        batch_size=8,
        seq_len=16,
        sequences_per_microbatch=1,
        optimizer=dataclasses.replace(PHASES["A"].optimizer, schedule_num_train_steps_override=40),
        milestone_every=2,
        eval_every=100,
    ),
    "B": dataclasses.replace(
        PHASES["B"],
        start_step=4,
        end_step=8,
        batch_size=16,
        seq_len=16,
        sequences_per_microbatch=2,
        source_batch_size=8,
        optimizer=dataclasses.replace(doubled_optimizer(), resume_step=4, ramp_end_step=5, end_step=40),
        milestone_every=2,
        eval_every=100,
    ),
    "C": dataclasses.replace(
        PHASES["C"],
        start_step=8,
        end_step=10,
        batch_size=8,
        seq_len=32,
        optimizer=dataclasses.replace(cooldown_optimizer(), resume_step=8, ramp_end_step=9, end_step=10),
        milestone_every=1,
        eval_every=100,
    ),
}


def _run_phase(name: str, root: Path, *, initialize_from: str | None, end_step: int | None = None) -> dict[int, float]:
    phase = TINY_PHASES[name]
    if end_step is not None:
        phase = dataclasses.replace(phase, end_step=end_step)
    model = dataclasses.replace(MODEL, max_seq_len=phase.seq_len, qk_mult=phase.qk_mult)
    examples = synthetic_examples(EXAMPLES, phase.seq_len, model.vocab_size)
    data = LmDataConfig(
        components={"synthetic": DirectDatasetComponent(datasets={"train": ListAsyncDataset(examples)})},
        tokenizer="passthrough",
        vocab_size=model.vocab_size,
        mixture_block_size=EXAMPLES,
    )
    config = phase_run_config(
        phase,
        model=model,
        data=data,
        run_id=f"snowball-{name}",
        checkpoint_dir=str(root / name),
        nodes=NODES,
        gpus_per_node=GPUS_PER_NODE,
        initialize_from=initialize_from,
        checkpoint_minutes=1000.0,
        tracker=JsonLoggerConfig(),
        log_dir=root / "logs",
    )
    trainer = dataclasses.replace(config.trainer.trainer, require_accelerator=False, log_jaxprs=False, log_xla_hlo=False)
    config = dataclasses.replace(config, trainer=dataclasses.replace(config.trainer, trainer=trainer))
    losses = LossesByStep()
    tracker_log = logging.getLogger(JsonLoggerConfig.logger_name)
    tracker_log.addHandler(losses)
    try:
        _run_grug_local(config)
    finally:
        tracker_log.removeHandler(losses)
    assert all(math.isfinite(loss) for loss in losses.by_step.values())
    return losses.by_step


# Five runs, each compiling the step on four CPU devices: about two minutes.
@pytest.mark.timeout(600)
def test_phases_hand_off_checkpoints(tmp_path):
    with use_test_devices(NODES * GPUS_PER_NODE):
        a = _run_phase("A", tmp_path, initialize_from=None)
        b_first = _run_phase("B", tmp_path, initialize_from=str(tmp_path / "A/checkpoints/step-4"), end_step=6)
        # Restarted with initialize_from still set, B continues from its own step-6 checkpoint.
        b_rest = _run_phase("B", tmp_path, initialize_from=str(tmp_path / "A/checkpoints/step-4"))
        c = _run_phase("C", tmp_path, initialize_from=str(tmp_path / "B/checkpoints/step-8"))

    assert sorted(a) == [0, 1, 2, 3]
    assert sorted(b_first) == [4, 5]
    assert sorted(b_rest) == [6, 7]
    assert sorted(c) == [8, 9]
    assert (tmp_path / "C/checkpoints/step-10").exists()


def test_microbatches_need_the_node_count_to_divide_the_batch():
    assert [microbatches(PHASES[name], 8 * 64) for name in "ABC"] == [2, 4, 2]
    for nodes in (3, 128):
        with pytest.raises(ValueError, match="does not split"):
            microbatches(PHASES["A"], 8 * nodes)


def test_mixture_weights_sources_by_size_and_groups_the_tail(tmp_path):
    registry = all_sources()
    names = ["nemotron_cc_v2/high_quality", "svg", "cp/peps", "cp/oercommons"]
    caches_json = tmp_path / "caches.json"
    caches_json.write_text(json.dumps({name: f"/caches/{name}" for name in names}))

    def weights(upweight: float) -> dict[str, float]:
        config = snowball_data_config(
            caches_json=str(caches_json), validation_root="/validation", cooldown_upweight=upweight
        )
        assert isinstance(config.components["svg"], DatasetComponent)
        tail = config.components[TAIL]
        assert isinstance(tail, ConcatDatasetComponent)
        assert sorted(tail.children) == ["cp/oercommons", "cp/peps"]
        assert config.components["paloma/c4_en"].cache_dir == "/validation/paloma/c4_en"
        train_weights = config.train_weights
        assert isinstance(train_weights, dict)
        assert all(train_weights[name] == 0.0 for name in VALIDATION_SETS)
        return {name: w for name, w in train_weights.items() if name not in VALIDATION_SETS}

    size = {name: registry[name].rough_token_count_b for name in names}
    tail_size = size["cp/peps"] + size["cp/oercommons"]
    total = size["nemotron_cc_v2/high_quality"] + size["svg"] + tail_size
    expected = {
        "nemotron_cc_v2/high_quality": size["nemotron_cc_v2/high_quality"] / total,
        "svg": size["svg"] / total,
        TAIL: tail_size / total,
    }
    assert weights(1.0) == pytest.approx(expected)

    upweighted = weights(2.0)
    hq = 2 * size["nemotron_cc_v2/high_quality"]
    assert upweighted["nemotron_cc_v2/high_quality"] == pytest.approx(hq / (hq + size["svg"] + tail_size))


def test_mixture_rejects_sources_missing_from_the_registry(tmp_path):
    caches_json = tmp_path / "caches.json"
    caches_json.write_text(json.dumps({"not-a-source": "/caches/x"}))
    with pytest.raises(ValueError, match="not-a-source"):
        snowball_data_config(caches_json=str(caches_json), validation_root="/v", cooldown_upweight=1.0)


def _build_store(root: Path, split: str) -> str:
    """A Levanter store with one split, written by build_levanter_store as build_caches.py does."""
    attrs = root / "attrs" / split
    attrs.mkdir(parents=True)
    rows = [{"id": f"doc{i:03d}", "chunk_index": 0, "input_ids": list(range(i, i + 20))} for i in range(16)]
    pq.write_table(pa.Table.from_pylist(rows), attrs / "part-00000.parquet")
    tokenized = TokenizedAttrData(
        output_dirs={split: str(attrs)},
        source_keys={split: "fixture"},
        tokenizer="passthrough",
        tokenizer_backend="huggingface",
        counters={},
    )
    build_levanter_store(BuildLevanterStoreConfig(sources=[tokenized], cache_path=str(root / "store"), max_workers=1))
    return str(root / "store")


def test_mixture_loads_train_only_stores(tmp_path):
    train_store = _build_store(tmp_path / "train", "train")
    validation_store = _build_store(tmp_path / "validation", "validation")
    validation_root = tmp_path / "validation_root"
    for name in VALIDATION_SETS:
        (validation_root / name).parent.mkdir(parents=True, exist_ok=True)
        (validation_root / name).symlink_to(validation_store)
    caches_json = tmp_path / "caches.json"
    caches_json.write_text(json.dumps({"svg": train_store, "cp/peps": train_store}))
    config = snowball_data_config(
        caches_json=str(caches_json), validation_root=str(validation_root), cooldown_upweight=1.0
    )
    Pos = Axis("position", 8)

    assert sorted(config.validation_sets(Pos)) == sorted(VALIDATION_SETS)
    assert sorted(config.train_sets(Pos, key=jax.random.PRNGKey(0))) == ["svg", TAIL]
