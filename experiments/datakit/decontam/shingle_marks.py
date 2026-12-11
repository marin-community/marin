# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind the shingle-containment decontamination marks of a normalized post-training source."""

from marin.datakit.decon import DECON_ATTRIBUTES_VERSION, ITEMS_SUBDIR
from marin.datakit.decon_shingles import SHINGLE_RULE_VERSION, mark_shingles
from marin.datakit.normalize import NormalizedData
from marin.execution.artifact import read_artifact
from marin.execution.step_spec import StepSpec
from rigging.filesystem.storage_path import prefix_join


def shingle_mark_step(
    *, name: str, normalized: StepSpec, items: StepSpec, output_path_prefix: str | None = None
) -> StepSpec:
    """A StepSpec for :func:`~marin.datakit.decon_shingles.mark_shingles` over the output of *normalized*, against
    the item table of *items* (a step whose output holds ``items/*.parquet``)."""
    return StepSpec(
        name=name,
        fn=lambda output_path: mark_shingles(
            normalized=read_artifact(normalized.output_path, NormalizedData),
            items_dir=prefix_join(items.output_path, ITEMS_SUBDIR),
            output_path=output_path,
        ),
        deps=[normalized, items],
        hash_attrs={"shingle_rule_version": SHINGLE_RULE_VERSION, "attribute_schema_version": DECON_ATTRIBUTES_VERSION},
        output_path_prefix=output_path_prefix,
    )
