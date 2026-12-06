"""Exact draw count of every packed MRCR/ACC sequence in the #763 arm's 1,000 x 32 draws (trainer seed 2).

Builds the arm's real training mixture with the trainer's code (LmDataConfig.train_mixture, BatchSchedule(32),
data key = split(PRNGKey(2), 2)[0], as sft_runtime does) and reads only the block assignment, not training data.
The two new caches are read from the local verified copies (same bytes as the cw-rno2a upload).
Run with the Arm E source (6545aeb5) venv.

  python draw_replay.py TOKENIZER_DIR ARM_DIR CACHES_DIR
"""
import asyncio, hashlib, json, sys
from collections import Counter
from pathlib import Path

import draccus, jax
from haliax import Axis
from levanter.data.text.datasets import LmDataConfig
from levanter.schedule import BatchSchedule
from rigging.filesystem.s3_compat import configure_coreweave_s3

NEW = {"mrcr/pillar2_real_trace": "pillar2", "mrcr/pillar3_acc": "pillar3"}
STEPS, BATCH, SEED = 1000, 32, 2


def main(tokenizer: str, arm: Path, caches: Path):
    jax.config.update("jax_threefry_partitionable", True)
    configure_coreweave_s3()
    raw = json.loads((arm / "data.json").read_text())
    raw["tokenizer"] = tokenizer
    catalog = json.loads((arm / "cache_catalog.json").read_text())
    for name, pillar in NEW.items():
        catalog["splits"]["train"][name]["cache_dir"] = str(caches / pillar)
    local_catalog = arm / "cache_catalog.local.json"
    local_catalog.write_text(json.dumps(catalog, sort_keys=True))
    raw["cache_catalog"] = str(local_catalog)
    config = draccus.decode(LmDataConfig, raw)
    key = jax.random.split(jax.random.PRNGKey(SEED), 2)[0]
    mixture = config.train_mixture(Axis("position", 262144), BatchSchedule(BATCH), key=key)
    draws = {name: Counter() for name in NEW}
    by_source = Counter()
    for index in range(STEPS * BATCH):
        block, within = divmod(index, mixture.block_size)
        num, source_index = mixture._index_into_dataset_for_id(mixture._get_block(block)[within], block)
        source = mixture.dataset_index[num]
        by_source[source] += 1
        if source in draws:
            draws[source][source_index] += 1

    async def lengths():
        return {n: await mixture.datasets[n].async_len() for n in NEW}

    lens = asyncio.run(lengths())
    out = {"block_size": mixture.block_size, "mixture_sources": len(mixture.dataset_index),
           "total_draws": sum(by_source.values()), "new": {}}
    for name, c in draws.items():
        n = lens[name]
        per_seq = Counter()
        for i, k in c.items():
            per_seq[i % n] += k
        hist = Counter(per_seq.get(i, 0) for i in range(n))
        out["new"][name] = {"sequences": n, "draws": sum(c.values()), "epochs": sum(c.values()) / n,
                            "draws_per_sequence_histogram": dict(sorted(hist.items()))}
    replay = sum(v for k, v in by_source.items() if k.startswith("pretrain/"))
    out["replay_draws"] = replay
    out["other_sft_draws"] = out["total_draws"] - replay - sum(v["draws"] for v in out["new"].values())
    out["data_sha256"] = hashlib.sha256((arm / "data.json").read_bytes()).hexdigest()
    (arm / "draw-replay.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
