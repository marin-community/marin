# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check a stage-1 key build against the fixed contamination regression set (marin-logbooks#81, F8).

Reads the regression parquet (columns ``record``, ``item``, ``right``, ``kind``, ``label``) and reports
per-``(kind, label)`` hit rates for key-1-only matching and full stage-1 matching (key 1 plus spread key
sets) using the production :class:`marin.datakit.decon_keys.ScanIndex` and :func:`record_pairs`.

    uv run python -m experiments.datakit.decontam.encoder.regression \\
        --regression <regression.parquet> --keys <decon-keys output dir>
"""

import argparse
import logging

import pandas as pd
from marin.datakit.decon import KEY_SETS_FILENAME, LOCATORS_FILENAME
from marin.datakit.decon_keys import CJK_WINDOW, WINDOW, ScanIndex, record_pairs
from marin.datakit.decon_tables import read_frame, read_table
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging

logger = logging.getLogger(__name__)


def evaluate_regression(regression: pd.DataFrame, index: ScanIndex, key1_index: ScanIndex) -> pd.DataFrame:
    """Per-``(kind, label)`` stage-1 hit rates for *key1_index* and full *index*."""
    hit_key1: list[bool] = []
    hit_full: list[bool] = []
    for record_id, text, item in zip(
        regression["record"].astype(str),
        regression["right"].fillna(""),
        regression["item"].astype(str),
        strict=True,
    ):
        hit_key1.append(any(pair.item == item for pair in record_pairs(record_id, text, key1_index)))
        hit_full.append(any(pair.item == item for pair in record_pairs(record_id, text, index)))
    scored = regression.assign(key1=hit_key1, stage1=hit_full)
    grouped = scored.groupby(["kind", "label"])
    return grouped[["key1", "stage1"]].mean().assign(rows=grouped.size())


def main() -> None:
    configure_logging(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regression", required=True, help="fixed regression parquet (F8)")
    parser.add_argument("--keys", required=True, help="decon-keys output directory (locators.parquet, key_sets.parquet)")
    parser.add_argument("--width", type=int, default=WINDOW)
    parser.add_argument("--cjk-width", type=int, default=CJK_WINDOW)
    args = parser.parse_args()

    locators = read_table(prefix_join(args.keys, LOCATORS_FILENAME))
    key_sets_path = prefix_join(args.keys, KEY_SETS_FILENAME)
    key_sets = read_table(key_sets_path) if StoragePath(key_sets_path).exists() else None
    key1_index = ScanIndex(locators, None, width=args.width, cjk_width=args.cjk_width)
    full_index = ScanIndex(locators, key_sets, width=args.width, cjk_width=args.cjk_width)
    regression = read_frame(args.regression, ["record", "item", "right", "kind", "label"])
    summary = evaluate_regression(regression, full_index, key1_index)
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
