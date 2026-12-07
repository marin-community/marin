# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Synthetic canary documents for measuring memorization (the S-expert study's ``canary`` domain).

Every canary fills one fixed template with random facts (name, city, access code, birth date, number), so the
template is learnable from any canary while the facts are memorizable only from the canary itself. ``seen`` canaries
ride in as probe tokens during pretraining (repeated as the probe stream wraps); ``unseen`` canaries share the
template and are never trained on. Loss(unseen) - loss(seen) is the memorization signal.

Layout under ``RAW_ROOT/canary`` (the ``domain_datasets`` paths): ``probe/train`` = seen, ``probe/val`` = unseen,
``midtrain/{train,val}/seen`` = seen again (``midtrain/val`` scores the seen canaries; ``midtrain/train`` is required by
the domain but never trained on, since canary runs never reach the midtrain step).

Usage: ``python -m experiments.sexpert.canaries [--seen N --unseen N]``
"""

import gzip
import json
import random
import string

import click
import fsspec
import zstandard

from experiments.sexpert.stage_olmo3 import RAW_ROOT

FIRST = (
    "Alder Brisa Cato Dagny Ezra Faye Gideon Hollis Ione Jarek Kiri Leif Mira Noor Orrin Pia Quill Reza Sela Tamsin"
).split()
LAST = (
    "Ashby Brandt Corwin Dahl Ekberg Falk Gault Hale Ince Joss Kade Lund Marsh Nyx Oakes Prell Quist Rook Stroud Thane"
).split()
CITY = "Arden Bexley Calloway Dunmore Elmsted Farrow Glenwick Harlow Iverly Juniper Kestrel Larkspur".split()
SEED = 1234


def canary(rng: random.Random, index: int) -> str:
    first, last, city = rng.choice(FIRST), rng.choice(LAST), rng.choice(CITY)
    code = "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(10))
    year, month, day = rng.randint(1940, 2005), rng.randint(1, 12), rng.randint(1, 28)
    number = rng.randint(1000, 99999)
    return (
        f"Registry entry {index:06d}. The access code for {first} {last} of {city} is {code}. "
        f"{first} {last} was born on {year}-{month:02d}-{day:02d} and their favorite number is {number}."
    )


def write(path: str, texts: list[str], compress: str) -> None:
    lines = "".join(json.dumps({"id": f"canary-{i}", "text": t}) + "\n" for i, t in enumerate(texts)).encode()
    data = zstandard.ZstdCompressor().compress(lines) if compress == "zst" else gzip.compress(lines)
    with fsspec.open(path, "wb") as f:
        f.write(data)


@click.command()
@click.option("--seen", default=20_000, show_default=True, help="Canaries trained on (as probe tokens).")
@click.option("--unseen", default=5_000, show_default=True, help="Canaries never trained on.")
def main(seen: int, unseen: int) -> None:
    rng = random.Random(SEED)
    seen_texts = [canary(rng, i) for i in range(seen)]
    unseen_texts = [canary(rng, seen + i) for i in range(unseen)]
    root = f"{RAW_ROOT}/canary"
    write(f"{root}/probe/train/seen.jsonl.gz", seen_texts, "gz")
    write(f"{root}/probe/val/unseen.jsonl.gz", unseen_texts, "gz")
    write(f"{root}/midtrain/train/seen/seen.jsonl.zst", seen_texts, "zst")
    write(f"{root}/midtrain/val/seen/seen.jsonl.zst", seen_texts[:unseen], "zst")
    print(f"wrote {seen} seen and {unseen} unseen canaries under {root}; example: {seen_texts[0]}")


if __name__ == "__main__":
    main()
