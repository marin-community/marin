# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind complete derived contract censuses to the measured source population."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from taskcompendium.derived_contract import SHAPE_TAGS, summary_shape_tags

from experiments.post_training.task_curation.derived_contract_census import DerivedContractReceipt
from experiments.post_training.task_curation.receipt_shards import write_receipt_shards
from experiments.post_training.task_curation.source import RlDataSource


class DerivedContractShard(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    receipt: DerivedContractReceipt


def bind_derived_contract_tags(source: RlDataSource, receipt: DerivedContractReceipt | None) -> RlDataSource:
    """Assign the population's shape tags from its measured contract.

    Shape tags are build-time derived values: a current receipt assigns them and
    every stored copy is dropped first, so a stale declared tag can never
    disagree with the tasks it describes. Unmeasured or stale populations carry
    no shape tags at all and stay pending instead.
    """
    dataset = source.dataset
    if (
        receipt is None
        or dataset is None
        or (source.info.id, dataset.name, dataset.revision, source.version)
        != (receipt.source_id, receipt.input.dataset_id, receipt.input.dataset_revision, receipt.input.converter_version)
    ):
        return replace(
            source,
            info=replace(source.info, derived_contract=None, tags=_without_shape_tags(source.info.tags)),
        )
    assert receipt is not None
    summary = receipt.contract_summary()
    derived = summary_shape_tags(summary)
    info = replace(source.info, derived_contract=summary)
    info = replace(info, tags=_without_shape_tags(info.tags) + tuple(sorted(derived)))
    return replace(source, info=info)


def _without_shape_tags(tags: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(t for t in tags if t not in SHAPE_TAGS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    receipts = {}
    for raw in json.loads(args.receipts.read_text()):
        receipt = DerivedContractReceipt.model_validate(raw)
        if receipt.source_id in receipts:
            raise ValueError(f"Duplicate derived contract census: {receipt.source_id}")
        receipts[receipt.source_id] = receipt.model_dump(mode="json")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_receipt_shards(args.output_dir, receipts)


if __name__ == "__main__":
    main()
