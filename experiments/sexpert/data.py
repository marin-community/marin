# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tokenized OLMo 3 caches for the S-expert specialist study (raw samples from ``stage_olmo3``).

``python -m experiments.sexpert.data --run [--only pretrain,...]`` builds them (needs ``MARIN_PREFIX`` in
marin-us-east-02a).
"""

import functools

from marin.experiment.data import dataset_main, tokenized

# The Belay recipe's tokenizer (``launch.V16384_TOKENIZER``; ``launch`` imports this module).
V16384_TOKENIZER = "hero-bpe-v16384"
VERSION = "2026.12.06"
_RAW = "raw/olmo3_sexpert"
_TAG = "v16384"

PRETRAIN = tokenized(
    f"sexpert/dolma3-mix-sample-{_TAG}",
    tokenizer=V16384_TOKENIZER,
    version=VERSION,
    paths=[f"{_RAW}/pretrain/*/*.jsonl.zst"],
)
MIDTRAIN = tokenized(
    f"sexpert/dolmino-mix-sample-{_TAG}",
    tokenizer=V16384_TOKENIZER,
    version=VERSION,
    paths=[f"{_RAW}/midtrain/train/*/*.jsonl.zst"],
)
PROBE = tokenized(
    f"sexpert/dolmino-probe-{_TAG}",
    tokenizer=V16384_TOKENIZER,
    version=VERSION,
    paths=[f"{_RAW}/probe/train/*.jsonl.gz"],
)
PROBE_VAL = tokenized(
    f"sexpert/dolmino-probe-val-{_TAG}",
    tokenizer=V16384_TOKENIZER,
    version=VERSION,
    paths=[f"{_RAW}/probe/val/*.jsonl.gz"],
    validation=True,
)
MIDTRAIN_VAL = tokenized(
    f"sexpert/dolmino-mix-val-{_TAG}",
    tokenizer=V16384_TOKENIZER,
    version=VERSION,
    paths=[f"{_RAW}/midtrain/val/*/*.jsonl.zst"],
    validation=True,
)

DATASETS = {
    "pretrain": PRETRAIN,
    "midtrain": MIDTRAIN,
    "probe": PROBE,
    "probe_val": PROBE_VAL,
    "midtrain_val": MIDTRAIN_VAL,
}


@functools.cache
def domain_datasets(domain: str) -> dict:
    """A single-domain midtrain target (``stage_olmo3 --part domain``): midtrain, probe and their validation splits.
    Cached: a run's data config must use the very handles it declares as dependencies."""
    raw = f"{_RAW}/{domain}"

    def make(kind: str, paths: str, validation: bool):
        return tokenized(
            f"sexpert/{domain}-{kind}-{_TAG}",
            tokenizer=V16384_TOKENIZER,
            version=VERSION,
            paths=[f"{raw}/{paths}"],
            validation=validation,
        )

    return {
        "midtrain": make("midtrain", "midtrain/train/*/*.jsonl.zst", False),
        "midtrain_val": make("midtrain-val", "midtrain/val/*/*.jsonl.zst", True),
        "probe": make("probe", "probe/train/*.jsonl.gz", False),
        "probe_val": make("probe-val", "probe/val/*.jsonl.gz", True),
    }


DOMAINS = ("code", "math", "canary")
for _domain in DOMAINS:
    DATASETS.update({f"{_domain}_{k}": v for k, v in domain_datasets(_domain).items()})

if __name__ == "__main__":
    dataset_main(DATASETS)
