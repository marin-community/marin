# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tokenized OLMo 3 caches for the S-expert specialist study (raw samples from ``stage_olmo3``).

``python -m experiments.sexpert.data --run [--only pretrain,...]`` builds them (needs ``MARIN_PREFIX`` in
marin-us-east-02a).
"""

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

if __name__ == "__main__":
    dataset_main(DATASETS)
