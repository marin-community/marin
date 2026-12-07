# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage OLMo 3 samples in-region for the S-expert specialist study.

Three samples land under ``RAW_ROOT`` in marin-us-east-02a:

* ``pretrain/``: a token-stratified file sample of Dolma 3 Mix (``allenai/dolma3_mix-150B-1025``, Ai2's
  157B-token sample of the 6T mix), each ingredient contributing the same fraction of its bytes.
* ``midtrain/``: the same kind of sample of Dolma 3 Dolmino Mix (``allenai/dolma3_dolmino_mix-100B-1125``),
  with a held-out ``val`` split.
* ``probe/{train,val}``: documents from the Dolmino pool (``allenai/dolma3_dolmino_pool``) that are not in
  the Dolmino mix. Pool shards are drawn in proportion to their ingredient's share of the mix. A pool document
  is dropped when its id or exact text appears in a same-named mix shard (mix shards are drawn from their
  same-named pool shard; ``stats.json`` records the overlap) or in the staged midtrain sample. Each document
  goes to ``val`` with probability ``PROBE_VAL_FRACTION`` by a hash of its id.

Usage: ``python -m experiments.sexpert.stage_olmo3 --part {pretrain,midtrain,probe}`` (probe needs midtrain). Run it
with ``HF_HUB_DISABLE_XET=1`` (threaded Xet downloads hung the first midtrain staging). Copies are resumable.
"""

import collections
import concurrent.futures
import gzip
import hashlib
import io
import json
import logging
import os
import random
import re

import click
import fsspec
import zstandard
from huggingface_hub import HfApi, hf_hub_download

logger = logging.getLogger(__name__)

RAW_ROOT = "s3://marin-us-east-02a/marin/raw/olmo3_sexpert"
DOLMA3_MIX = ("allenai/dolma3_mix-150B-1025", "afa92bfb22")
DOLMINO_MIX = ("allenai/dolma3_dolmino_mix-100B-1125", "f23aa129fd")
DOLMINO_POOL = ("allenai/dolma3_dolmino_pool", "3709fcfe38")
# Fraction of each ingredient's bytes to stage. Dolma 3 Mix: 1.6% of 157B tokens ~ 2.5B tokens.
PRETRAIN_FRACTION = 0.016
MIDTRAIN_FRACTION = 0.012
MIDTRAIN_VAL_FRACTION = 0.02
# Probe: enough for 5% of every pretraining step's tokens plus a held-out split.
PROBE_TARGET_BYTES = 160_000_000
PROBE_VAL_FRACTION = 0.05
SEED = 0
WORKERS = 16
# Single-domain variants: (mix ingredient pattern, pool ingredient pattern). The pool names the fill-in-the-middle code
# shards ``stack_edu_fim-<Lang>``, the mix ``stack_edu-fim_vigintile_<N>_<Lang>``.
DOMAINS = {
    "code": (r"^(cranecode|stack_edu-fim)", r"^(cranecode|stack_edu_fim)"),
    "math": (r"^(dolmino-math|megamatt|tinymath|cranemath)", r"^(dolmino-math|megamatt|tinymath|cranemath)"),
}
DOMAIN_MIDTRAIN_BYTES = 2_500_000_000  # zst; ~0.7B tokens at the mix's ~3.4 bytes per token
DOMAIN_PROBE_BYTES = 400_000_000
# Code pool shards are ~58 MB zst; 16 workers holding whole shards ran out of 64 GB.
DOMAIN_PROBE_WORKERS = 4


def repo_files(repo: tuple[str, str]) -> list[tuple[str, int]]:
    ds, rev = repo
    items = HfApi().list_repo_tree(ds, repo_type="dataset", revision=rev, path_in_repo="data", recursive=True)
    return [(x.path, x.size) for x in items if hasattr(x, "size") and x.path.endswith(".jsonl.zst")]


def ingredient(path: str) -> str:
    return path.split("/")[1]


def stratified(files: list[tuple[str, int]], fraction: float, rng: random.Random) -> list[tuple[str, int]]:
    """Per ingredient, shuffled files until their bytes reach ``fraction`` of the ingredient. An ingredient
    whose target is below one file is included with probability target / (first file's size)."""
    by = collections.defaultdict(list)
    for f in files:
        by[ingredient(f[0])].append(f)
    chosen = []
    for ing in sorted(by):
        fs = sorted(by[ing])
        rng.shuffle(fs)
        target = fraction * sum(s for _, s in fs)
        if target < fs[0][1]:
            if rng.random() < target / fs[0][1]:
                chosen.append(fs[0])
            continue
        acc = 0
        for f in fs:
            if acc >= target:
                break
            chosen.append(f)
            acc += f[1]
    return chosen


def fetch(repo: tuple[str, str], path: str) -> str:
    return hf_hub_download(repo[0], path, repo_type="dataset", revision=repo[1])


def copy_raw(repo: tuple[str, str], files: list[tuple[str, int]], out: str) -> None:
    fs = fsspec.filesystem("s3")

    def one(f):
        # Ai2 names some Dolmino training shards ``mid-train-test_*``; tokenization refuses "test" in training paths.
        dest = f"{out}/{f[0].split('/', 1)[1]}".replace("mid-train-test", "mid-train-shard")
        if fs.exists(dest) and fs.size(dest) == f[1]:  # resumable: already copied
            return f[1]
        local = fetch(repo, f[0])
        with open(local, "rb") as src, fsspec.open(dest, "wb") as dst:
            dst.write(src.read())
        os.remove(local)
        return f[1]

    done = 0
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        for i, size in enumerate(pool.map(one, files)):
            done += size
            if i % 50 == 0:
                logger.info("%s: %d/%d files, %.2f GB", out, i + 1, len(files), done / 1e9)


def read_docs(local: str):
    with open(local, "rb") as fh:
        reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
        for line in reader:
            if line.strip():
                yield json.loads(line)


def text_hash(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=12).digest()


def write_jsonl_gz(path: str, docs: list[dict]) -> None:
    with fsspec.open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb") as gz:
        for d in docs:
            gz.write((json.dumps({"id": d.get("id"), "text": d["text"], "source": d.get("source", "")}) + "\n").encode())


def stage_midtrain(rng: random.Random) -> None:
    files = stratified(repo_files(DOLMINO_MIX), MIDTRAIN_FRACTION, rng)
    rng.shuffle(files)
    n_val = max(1, round(MIDTRAIN_VAL_FRACTION * len(files)))
    logger.info("midtrain: %d files (%.2f GB zst), %d to val", len(files), sum(s for _, s in files) / 1e9, n_val)
    copy_raw(DOLMINO_MIX, files[:n_val], f"{RAW_ROOT}/midtrain/val")
    copy_raw(DOLMINO_MIX, files[n_val:], f"{RAW_ROOT}/midtrain/train")
    with fsspec.open(f"{RAW_ROOT}/midtrain/files.json", "w") as fh:
        json.dump({"val": files[:n_val], "train": files[n_val:]}, fh)


def doc_keys(doc: dict) -> tuple[str | None, bytes]:
    return doc.get("id"), text_hash(doc["text"])


def midtrain_keys() -> tuple[set[str], set[bytes]]:
    ids, hashes = set(), set()
    fs = fsspec.filesystem("s3")
    paths = fs.glob(f"{RAW_ROOT}/midtrain/*/*/*.jsonl.zst")
    assert paths, "stage midtrain first"
    for p in paths:
        with fs.open(p, "rb") as fh:
            reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
            for line in reader:
                if line.strip():
                    doc_id, h = doc_keys(json.loads(line))
                    if doc_id is not None:
                        ids.add(doc_id)
                    hashes.add(h)
    logger.info("midtrain sample: %d documents", len(hashes))
    return ids, hashes


def pool_ingredient(mix_path: str) -> str:
    """The pool ingredient a mix file comes from: ``ingredient1-foo_part1`` -> ``foo-part1``."""
    return ingredient(mix_path).split("-", 1)[1].replace("_part", "-part")


def stage_probe(rng: random.Random) -> None:
    """Pool shards drawn in proportion to their ingredient's share of the mix; each pool document is dropped when it
    appears (by id or exact text) in a same-named mix shard or in the staged midtrain sample."""
    mix_bytes = collections.Counter()
    mix_by_name = collections.defaultdict(list)
    for path, size in repo_files(DOLMINO_MIX):
        ing = pool_ingredient(path)
        mix_bytes[ing] += size
        mix_by_name[(ing, path.rsplit("/", 1)[1])].append(path)
    pool = collections.defaultdict(list)
    for path, size in repo_files(DOLMINO_POOL):
        if ingredient(path) in mix_bytes:
            pool[ingredient(path)].append((path, size))
    total = sum(mix_bytes[i] for i in pool)
    plan = []
    for ing in sorted(pool):
        fs = sorted(pool[ing])
        rng.shuffle(fs)
        target, acc = PROBE_TARGET_BYTES * mix_bytes[ing] / total, 0
        for f in fs:
            if acc >= target:
                break
            plan.append((ing, f, target))
            acc += f[1]
    logger.info("probe: %d pool files from %d of %d mix ingredients", len(plan), len(pool), len(mix_bytes))
    ids, hashes = midtrain_keys()

    def one(item):
        ing, f, target = item
        twins = mix_by_name.get((ing, f[0].rsplit("/", 1)[1]), [])
        twin_ids, twin_hashes = set(), set()
        for path in twins:
            for d in read_docs(fetch(DOLMINO_MIX, path)):
                doc_id, h = doc_keys(d)
                twin_ids.add(doc_id)
                twin_hashes.add(h)
        keep, counts, nbytes = [], collections.Counter(), 0
        for d in read_docs(fetch(DOLMINO_POOL, f[0])):
            doc_id, h = doc_keys(d)
            counts["seen"] += 1
            if (doc_id is not None and doc_id in twin_ids) or h in twin_hashes:
                counts["in_mix_twin"] += 1
                continue
            if (doc_id is not None and doc_id in ids) or h in hashes:
                counts["in_midtrain_sample"] += 1
                continue
            keep.append(d)
            nbytes += len(d["text"])
            if nbytes >= 3 * target:  # zst ~3x: stop once this ingredient's share of text is reached
                break
        counts["twin_files"] = len(twins)
        counts["twin_docs"] = len(twin_hashes)
        return keep, counts

    stats = collections.Counter()
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as ex:
        for k, (docs, counts) in enumerate(ex.map(one, plan)):
            split = {"train": [], "val": []}
            for d in docs:
                key = d.get("id") or d["text"]
                h = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little")
                split["val" if h % 10_000 < PROBE_VAL_FRACTION * 10_000 else "train"].append(d)
            for name, part in split.items():
                if part:
                    write_jsonl_gz(f"{RAW_ROOT}/probe/{name}/{k:05d}.jsonl.gz", part)
                stats[f"{name}_docs"] += len(part)
            stats.update(counts)
            if k % 25 == 0:
                logger.info("probe %d/%d %s", k + 1, len(plan), dict(stats))
    with fsspec.open(f"{RAW_ROOT}/probe/stats.json", "w") as fh:
        json.dump(dict(stats), fh)
    logger.info("probe done: %s", dict(stats))


def by_ingredient_bytes(files: list[tuple[str, int]], target: float, rng: random.Random, name) -> list:
    """Shuffled files per ingredient, each ingredient contributing ``target`` times its share of the bytes."""
    by = collections.defaultdict(list)
    for f in files:
        by[name(f[0])].append(f)
    total = sum(s for _, s in files)
    chosen = []
    for ing in sorted(by):
        fs = sorted(by[ing])
        rng.shuffle(fs)
        want, acc = target * sum(s for _, s in fs) / total, 0
        for f in fs:
            if acc >= want:
                break
            chosen.append(f)
            acc += f[1]
    return chosen


def stage_domain(domain: str, rng: random.Random) -> None:
    """``{domain}/midtrain/{train,val}`` from the mix's ``domain`` ingredients and ``{domain}/probe/{train,val}``
    from the pool's, minus any pool document (id or exact text) in the staged domain midtrain sample."""
    mix_pattern, pool_pattern = DOMAINS[domain]
    root = f"{RAW_ROOT}/{domain}"
    mix = [f for f in repo_files(DOLMINO_MIX) if re.search(mix_pattern, ingredient(f[0]).split("-", 1)[1])]
    files = by_ingredient_bytes(mix, DOMAIN_MIDTRAIN_BYTES, rng, lambda p: ingredient(p))
    rng.shuffle(files)
    n_val = max(1, round(MIDTRAIN_VAL_FRACTION * len(files)))
    logger.info("%s midtrain: %d files, %.2f GB zst", domain, len(files), sum(s for _, s in files) / 1e9)
    copy_raw(DOLMINO_MIX, files[:n_val], f"{root}/midtrain/val")
    copy_raw(DOLMINO_MIX, files[n_val:], f"{root}/midtrain/train")
    ids, hashes = set(), set()
    fs = fsspec.filesystem("s3")
    for p in fs.glob(f"{root}/midtrain/*/*/*.jsonl.zst"):
        with fs.open(p, "rb") as fh:
            reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
            for line in reader:
                if line.strip():
                    doc_id, h = doc_keys(json.loads(line))
                    ids.add(doc_id)
                    hashes.add(h)
    pool = [f for f in repo_files(DOLMINO_POOL) if re.search(pool_pattern, ingredient(f[0]))]
    plan = by_ingredient_bytes(pool, DOMAIN_PROBE_BYTES, rng, lambda p: ingredient(p))
    logger.info("%s probe: %d pool files; excluding %d midtrain documents", domain, len(plan), len(hashes))

    def one(f):
        keep, dropped = [], 0
        local = fetch(DOLMINO_POOL, f[0])
        for d in read_docs(local):
            doc_id, h = doc_keys(d)
            if (doc_id is not None and doc_id in ids) or h in hashes:
                dropped += 1
            else:
                keep.append({"id": d.get("id"), "text": d["text"]})
        os.remove(local)
        return keep, dropped

    stats = collections.Counter()
    with concurrent.futures.ThreadPoolExecutor(DOMAIN_PROBE_WORKERS) as ex:
        for k, (docs, dropped) in enumerate(ex.map(one, plan)):
            split = {"train": [], "val": []}
            for d in docs:
                key = d.get("id") or d["text"]
                h = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little")
                split["val" if h % 10_000 < PROBE_VAL_FRACTION * 10_000 else "train"].append(d)
            for name, part in split.items():
                if part:
                    write_jsonl_gz(f"{root}/probe/{name}/{k:05d}.jsonl.gz", part)
                stats[f"{name}_docs"] += len(part)
            stats["dropped_in_midtrain_sample"] += dropped
            if k % 25 == 0:
                logger.info("%s probe %d/%d %s", domain, k + 1, len(plan), dict(stats))
    with fsspec.open(f"{root}/probe/stats.json", "w") as fh:
        json.dump(dict(stats), fh)
    logger.info("%s probe done: %s", domain, dict(stats))


@click.command()
@click.option("--part", type=click.Choice(["pretrain", "midtrain", "probe", "domain"]), required=True)
@click.option("--domain", type=click.Choice(sorted(DOMAINS)), default=None, help="With --part domain.")
def main(part: str, domain: str | None) -> None:
    logging.basicConfig(level=logging.INFO)
    rng = random.Random(f"{SEED}-{part}")
    if part == "pretrain":
        files = stratified(repo_files(DOLMA3_MIX), PRETRAIN_FRACTION, rng)
        logger.info("pretrain: %d files, %.2f GB zst", len(files), sum(s for _, s in files) / 1e9)
        copy_raw(DOLMA3_MIX, files, f"{RAW_ROOT}/pretrain")
        with fsspec.open(f"{RAW_ROOT}/pretrain/files.json", "w") as fh:
            json.dump(files, fh)
    elif part == "midtrain":
        stage_midtrain(rng)
    elif part == "probe":
        stage_probe(rng)
    else:
        if domain is None:
            raise click.UsageError("--part domain needs --domain")
        stage_domain(domain, rng)


if __name__ == "__main__":
    main()
