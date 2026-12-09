# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pre-packed Mochi SFT caches of the MRCR anti-recency dataset.

The pinned Hugging Face dataset holds two slices of chat rows, each with Pillar 2 (MRCR real traces) and
Pillar 3 (ACC search) rows:

- ``v4e``: the 4,049 rows of the Mochi 535B ablation;
- ``30k``: 30,162 rows, every sealed row.

Only each row's final assistant message is a target; its earlier turns are context. One cache is built per
slice and pillar, packed at the hero context with the SFT tokenizer. A cache's ``FinalTurnCacheData`` record
carries its path, tokenizer, context and packed sequence count; ``as_component()`` gives its training component.

Print the plan, with no storage access::

    uv run python experiments/sft_new_mix/mrcr_anti_recency.py --dry-run

Build the caches (CPU only) from a CoreWeave coordinator whose ``MARIN_PREFIX`` is
``s3://marin-us-east-02a/marin``; the download needs ``HF_TOKEN`` in the job's secrets::

    uv run python experiments/sft_new_mix/mrcr_anti_recency.py
"""

import argparse
import json
import logging
from collections.abc import Iterator

from fray.types import ResourceConfig
from levanter.compat.hf_checkpoints import load_tokenizer
from marin.datakit.download.huggingface import download_hf_step
from marin.execution.step_runner import StepRunner
from marin.execution.step_spec import StepSpec
from marin.processing.tokenize.final_turn_pack import LOSS_MODE, FinalTurnCacheData, build_final_turn_cache
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging

from experiments.grug.moe_hero_ep.hero_recipe import HERO_MODEL_CONFIG
from experiments.post_training.sft_mixes import SFT_MIX_TOKENIZER

logger = logging.getLogger(__name__)

MRCR_REPO = "open-athena/marin-mrcr-anti-recency-sft"
MRCR_REVISION = "5f70c919c6c0f488f9c5b94452d92ecf85fbecab"
SLICES = ("v4e", "30k")
PILLARS = ("pillar2", "pillar3")
SEQ_LEN = HERO_MODEL_CONFIG.max_seq_len
# The same document cap as the V10.1 SFT mix (``pack=256`` in ``experiments/post_training/sft_mixes.py``).
MAX_DOCS = 256
VERSION = "2026.12.08"
_RESOURCES = ResourceConfig(cpu=4, ram="64g", disk="64g")


def slice_rows(rows_path: str, pillar: str) -> Iterator[dict]:
    """Yield the rows of one pillar from a slice's JSONL file.

    Each final reply must carry native ``reasoning_content`` and no literal think tags: the SFT chat template
    renders the reasoning itself.
    """
    with StoragePath(rows_path).open("r") as stream:
        for line in stream:
            row = json.loads(line)
            if row["pillar"] not in PILLARS:
                raise ValueError(f"{row['id']}: unknown pillar {row['pillar']!r}")
            reply = row["messages"][-1]
            if not reply.get("reasoning_content") or "<think>" in reply["content"]:
                raise ValueError(f"{row['id']}: the final reply needs reasoning_content and no think tags")
            if row["pillar"] == pillar:
                yield row


def build_cache(rows_path: str, pillar: str, output_path: str) -> FinalTurnCacheData:
    return build_final_turn_cache(
        slice_rows(rows_path, pillar),
        tokenizer=load_tokenizer(SFT_MIX_TOKENIZER),
        tokenizer_name=SFT_MIX_TOKENIZER,
        cache_path=prefix_join(output_path, "train"),
        seq_len=SEQ_LEN,
        max_docs=MAX_DOCS,
    )


def mrcr_download_step() -> StepSpec:
    return download_hf_step(
        "raw/sft/mrcr-anti-recency",
        hf_dataset_id=MRCR_REPO,
        revision=MRCR_REVISION,
        hf_urls_glob=[f"{name}/rows.jsonl" for name in SLICES],
    )


def mrcr_cache_steps() -> dict[str, StepSpec]:
    """One cache step per slice and pillar, keyed ``<slice>/<pillar>``."""
    download = mrcr_download_step()
    steps = {}
    for slice_name in SLICES:
        rows_path = prefix_join(download.output_path, f"{slice_name}/rows.jsonl")
        for pillar in PILLARS:
            steps[f"{slice_name}/{pillar}"] = StepSpec(
                name=f"datakit/final-turn-store/sft/mrcr-anti-recency/{slice_name}/{pillar}",
                deps=[download],
                fn=lambda output_path, rows_path=rows_path, pillar=pillar: build_cache(rows_path, pillar, output_path),
                hash_attrs={
                    "version": VERSION,
                    "revision": MRCR_REVISION,
                    "slice": slice_name,
                    "pillar": pillar,
                    "tokenizer": SFT_MIX_TOKENIZER,
                    "seq_len": SEQ_LEN,
                    "max_docs": MAX_DOCS,
                    "loss": LOSS_MODE,
                },
                resources=_RESOURCES,
            )
    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="print the step plan without storage access")
    args = parser.parse_args()
    configure_logging()
    steps = mrcr_cache_steps()
    if args.dry_run:
        for key, step in steps.items():
            print(f"{key}\t{step.name_with_hash}")
        return
    StepRunner().run(list(steps.values()))


if __name__ == "__main__":
    main()
