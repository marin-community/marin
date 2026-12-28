# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The PreTrainBench #1 data mix (GPT-6.3 Astra seed 1, run 1211-224447-f179) as a small d512 training set.

Astra's realized mix (https://pretrainbench.org/papers/1211-224447-f179/) reads public Hugging Face corpora.
``download_sample`` streams a sample of each into ``raw/pretrainbench-sample`` with byte budgets in Astra's family
shares (about 6 GB of text, ~1.5B tokens), one ``<family>/<source>-NNNNN.jsonl.gz`` series per source. Each family is
tokenized with the Marin tokenizer, and ``pretrainbench_data_config`` mixes them at Astra's shares, with or without
the multilingual family.

    # one CPU job: download the sample (run before the training launch)
    python -m experiments.grug.fast_track.pretrainbench_mix --output-path s3://marin-us-east-02a/marin/raw/...

Differences from Astra: a prefix sample of each corpus (no global shuffle), Stack-Edu replaced by OpenCoder's
FineWeb code corpus and Python-Edu (Stack-Edu ships only Software Heritage ids), Common Pile Stack Exchange and news
for Astra's "discussions and news", and no benchmark-fingerprint decontamination.
"""

import gzip
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import click
from datasets import load_dataset
from levanter.data.text.datasets import LmDataConfig
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.data import tokenized
from marin.processing.tokenize.tokenize import TokenizedCache
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import prefix_join

from experiments.grug.moe.launch_datakit_moe_mix import _val_component
from experiments.marin_tokenizer import marin_tokenizer

logger = logging.getLogger(__name__)

SAMPLE_VERSION = "2026.12.28.1"
SAMPLE_PATH = "raw/pretrainbench-sample"
SAMPLE_BYTES = 6_000_000_000
SHARD_BYTES = 128_000_000
MIN_CHARS = 60
MULTILINGUAL = "multilingual"


@dataclass(frozen=True)
class Source:
    repo: str
    config: str | None = None


# Astra seed 1's realized family shares (paper section "Realized mix"), and the corpora standing in for each family.
FAMILY_SHARES = {
    "climbmix": 0.2892,
    "dclm_edu": 0.1283,
    "fineweb_edu": 0.1143,
    "fineweb": 0.0404,
    MULTILINGUAL: 0.0931,
    "wiki": 0.0569,
    "books": 0.0172,
    "math": 0.0343,
    "papers": 0.0598,
    "code": 0.1000,
    "discussion_news": 0.0663,
}
FINEWEB_2_LANGUAGES = (
    "arb_Arab",
    "cmn_Hani",
    "fra_Latn",
    "deu_Latn",
    "hin_Deva",
    "ita_Latn",
    "jpn_Jpan",
    "kor_Hang",
    "por_Latn",
    "rus_Cyrl",
    "spa_Latn",
)
FAMILY_SOURCES = {
    "climbmix": (Source("karpathy/climbmix-400b-shuffle"),),
    "dclm_edu": (Source("HuggingFaceTB/dclm-edu"),),
    "fineweb_edu": (Source("HuggingFaceFW/fineweb-edu", "sample-10BT"),),
    "fineweb": (Source("HuggingFaceFW/fineweb", "sample-10BT"),),
    MULTILINGUAL: tuple(Source("HuggingFaceFW/fineweb-2", language) for language in FINEWEB_2_LANGUAGES),
    "wiki": (Source("HuggingFaceFW/finewiki", "en"),),
    "books": (Source("common-pile/project_gutenberg"),),
    "math": (Source("HuggingFaceTB/finemath", "finemath-4plus"),),
    "papers": (Source("HuggingFaceFW/finepdfs-edu", "eng_Latn"),),
    "code": (Source("OpenCoder-LLM/opc-fineweb-code-corpus"), Source("Avelina/python-edu-cleaned")),
    "discussion_news": (Source("common-pile/stackexchange"), Source("common-pile/news")),
}


def _source_slug(source: Source) -> str:
    name = source.repo.split("/")[-1]
    return f"{name}-{source.config}" if source.config else name


def _record_text(record: dict) -> str:
    """The record's text ("" when the text field is empty or null)."""
    key = "text" if "text" in record else "content"
    if key not in record:
        raise ValueError(f"no text field in record keys {sorted(record)}")
    text = record[key]
    return text if isinstance(text, str) else ""


def _download_source(output_path: str, family: str, source: Source, target_bytes: int) -> tuple[str, int, int]:
    """Stream ``source`` until ``target_bytes`` of UTF-8 text, written as gzipped JSONL shards."""
    fs, _ = url_to_fs(output_path)
    slug = _source_slug(source)
    stream = load_dataset(source.repo, name=source.config, split="train", streaming=True)
    written = docs = shard = shard_bytes = 0
    out = None
    try:
        for record in stream:
            text = _record_text(record)
            if len(text) < MIN_CHARS:
                continue
            if out is None:
                path = prefix_join(output_path, f"{family}/{slug}-{shard:05d}.jsonl.gz")
                fs.makedirs(prefix_join(output_path, family), exist_ok=True)
                raw = fs.open(path, "wb")
                out = gzip.GzipFile(fileobj=raw, mode="wb")
            line = (json.dumps({"text": text}, ensure_ascii=False) + "\n").encode()
            out.write(line)
            written += len(text.encode())
            shard_bytes += len(line)
            docs += 1
            if shard_bytes >= SHARD_BYTES:
                out.close()
                raw.close()
                out, shard, shard_bytes = None, shard + 1, 0
            if written >= target_bytes:
                break
    finally:
        if out is not None:
            out.close()
            raw.close()
    logger.info("%s/%s: %d docs, %.2f GB", family, slug, docs, written / 1e9)
    return f"{family}/{slug}", docs, written


def download_sample(output_path: str, total_bytes: int = SAMPLE_BYTES, workers: int = 16) -> None:
    jobs = [
        (family, source, int(total_bytes * share / len(FAMILY_SOURCES[family])))
        for family, share in FAMILY_SHARES.items()
        for source in FAMILY_SOURCES[family]
    ]
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda job: _download_source(output_path, *job), jobs))
    for name, docs, written in results:
        print(f"{name}: {docs} docs, {written / 1e9:.3f} GB")
    short = [name for (name, _, written), (_, _, target) in zip(results, jobs, strict=True) if written < 0.9 * target]
    if short:
        raise ValueError(f"sources exhausted below 90% of their byte budget: {short}")


def pretrainbench_caches(sample: str) -> dict[str, ArtifactStep[TokenizedCache]]:
    """One Marin-tokenized cache per family, read from the downloaded sample at ``sample`` (pinned path)."""
    return {
        family: tokenized(
            f"pretrainbench/{family}-marin",
            tokenizer=marin_tokenizer,
            version=SAMPLE_VERSION,
            paths=[prefix_join(sample, f"{family}/*.jsonl.gz")],
        )
        for family in FAMILY_SHARES
    }


def pretrainbench_data_config(
    *,
    ctx: StepContext,
    caches: dict[str, ArtifactStep[TokenizedCache]],
    validation: list[ArtifactStep[TokenizedCache]],
    multilingual: bool,
) -> LmDataConfig:
    """A single-stage mix of the families at Astra's shares (renormalized without multilingual if dropped)."""
    shares = {family: share for family, share in FAMILY_SHARES.items() if multilingual or family != MULTILINGUAL}
    total = sum(shares.values())
    if ctx.is_fingerprint:
        components = {family: _val_component(ctx.artifact_path(caches[family])) for family in shares}
        val_components = {item.name: _val_component(ctx.artifact_path(item)) for item in validation}
    else:
        components = {family: ctx.resolved(caches[family]).as_component() for family in shares}
        val_components = {item.name: ctx.resolved(item).as_component() for item in validation}
    weights = {**{family: share / total for family, share in shares.items()}, **{name: 0.0 for name in val_components}}
    return LmDataConfig(
        tokenizer=marin_tokenizer,
        cache_dir=None,
        components={**components, **val_components},
        train_weights=weights,
        auto_build_caches=False,
        shuffle=True,
    )


@click.command()
@click.option("--output-path", required=True, help="Where to write the sample (an s3:// path).")
@click.option("--total-bytes", type=int, default=SAMPLE_BYTES, show_default=True)
@click.option("--workers", type=int, default=16, show_default=True)
def main(output_path: str, total_bytes: int, workers: int) -> None:
    logging.basicConfig(level=logging.INFO)
    download_sample(output_path, total_bytes=total_bytes, workers=workers)


if __name__ == "__main__":
    main()
