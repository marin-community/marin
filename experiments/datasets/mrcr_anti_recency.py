# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pre-packed Mochi SFT caches of the MRCR anti-recency dataset.

The pinned Hugging Face dataset holds two slices of chat rows, each with Pillar 2 (MRCR real traces) and
Pillar 3 (ACC search) rows:

- ``v4e``: the 4,049 rows of the Mochi 535B ablation;
- ``30k``: 30,162 rows, every sealed row.

Only each row's final assistant message is a target; its earlier turns are context. The family holds one
``FinalTurnCache`` per slice and pillar, keyed ``<slice>/<pillar>``, packed at the hero context with the SFT
tokenizer. A resolved cache records its packed sequence count, and ``as_component()`` gives its training
component. ``python -m experiments.datasets.mrcr_anti_recency`` prints the build plan; ``--run`` builds it on
CPU workers, which need ``HF_TOKEN`` in the job's secrets to read the private dataset.
"""

import json
from collections.abc import Iterator

from fray.types import ResourceConfig
from levanter.compat.hf_checkpoints import load_tokenizer
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.execution.remote import remote
from marin.experiment.data import dataset_main, hf_download
from marin.processing.tokenize.final_turn_pack import FinalTurnCache, build_final_turn_cache
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.grug.moe_hero_ep.hero_recipe import HERO_MODEL_CONFIG
from experiments.post_training.sft_mixes import SFT_MIX_TOKENIZER

MRCR_REPO = "open-athena/marin-mrcr-anti-recency-sft"
MRCR_REVISION = "5f70c919c6c0f488f9c5b94452d92ecf85fbecab"
SLICES = ("v4e", "30k")
PILLARS = ("pillar2", "pillar3")
SEQ_LEN = HERO_MODEL_CONFIG.max_seq_len
# The same document cap as the V10.1 SFT mix (``pack=256`` in ``experiments/post_training/sft_mixes.py``).
MAX_DOCS = 256
VERSION = "2026.12.08"
ROWS_FILE = "rows.jsonl"
BUILD_RESOURCES = ResourceConfig(cpu=4, ram="64g", disk="64g")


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


def build_mrcr_cache(
    download: str, slice_name: str, pillar: str, tokenizer: str, seq_len: int, max_docs: int, output_path: str
) -> FinalTurnCache:
    return build_final_turn_cache(
        slice_rows(prefix_join(download, f"{slice_name}/{ROWS_FILE}"), pillar),
        tokenizer=load_tokenizer(tokenizer),
        tokenizer_name=tokenizer,
        output_path=output_path,
        seq_len=seq_len,
        max_docs=max_docs,
    )


def mrcr_anti_recency_datasets() -> dict[str, ArtifactStep[FinalTurnCache]]:
    """One pre-packed cache per slice and pillar, keyed ``<slice>/<pillar>``."""
    download = hf_download(
        "raw/sft/mrcr-anti-recency",
        hf_id=MRCR_REPO,
        revision=MRCR_REVISION,
        version=VERSION,
        urls_glob=[f"{name}/{ROWS_FILE}" for name in SLICES],
    )
    build = remote(build_mrcr_cache, resources=BUILD_RESOURCES)
    return {
        f"{slice_name}/{pillar}": apply(
            f"sft/mrcr-anti-recency/{slice_name}/{pillar}",
            build,
            version=VERSION,
            artifact_type=FinalTurnCache,
            download=download,
            slice_name=slice_name,
            pillar=pillar,
            tokenizer=SFT_MIX_TOKENIZER,
            seq_len=SEQ_LEN,
            max_docs=MAX_DOCS,
            output_path=OUT,
        )
        for slice_name in SLICES
        for pillar in PILLARS
    }


if __name__ == "__main__":
    dataset_main(mrcr_anti_recency_datasets())
