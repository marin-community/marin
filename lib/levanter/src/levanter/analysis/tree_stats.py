# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from importlib.util import find_spec
from typing import Any, cast

import jax
import optax

from levanter.gradients import is_arrayish
from levanter.layers.stacked import ArrayStacked, layer_in_axes
from levanter.tracker.histogram import SummaryStats
from levanter.utils import tree_utils

if find_spec("haliax") is not None:
    import haliax as hax
else:
    hax = None


def _stacked_leaves(stacked: Any) -> list[tuple[str, Any]]:
    """(key path, leaf) for each array leaf of a scan module's stacked body.

    Keyed as the non-split path keys them so the whole-stack norm, taken over each original leaf,
    stays comparable to non-split logging (and is correct for leaves shared across layers).
    """
    key_paths = tree_utils.leaf_key_paths(stacked, is_leaf=is_arrayish)
    return list(
        zip(
            jax.tree.leaves(key_paths, is_leaf=is_arrayish),
            jax.tree.leaves(stacked, is_leaf=is_arrayish),
            strict=True,
        )
    )


def summary_statistics_for_tree(
    prefix: str,
    tree: Any,
    split_scan_layers: bool,
    *,
    include_histogram: bool = False,
    include_norms: bool = True,
    include_per_parameter_norms: bool = True,
) -> dict[str, jax.Array | SummaryStats]:
    """
    Computes the summary statistics for a tree of (named) arrays.

    This function is designed to allow you to emulate the behavior of Wandb's PyTorch-only built-in gradient logging,
    but also works for any PyTree. It computes the Froebinius norm of each array,
    and optionally the histogram as well.

    Args:
        prefix: The prefix to use for logging.
        tree: The tree of arrays to compute the summary statistics for.
        split_scan_layers: Whether to split the scan layers into separate histograms/norms. Recommended.
        include_norms: Whether to include norms of the gradients. This increases overhead significantly.
        include_histogram: Whether to include histograms of the gradients. This increases overhead significantly.
        include_per_parameter_norms: Whether to include per-parameter norms.

    Returns:
        A dictionary of summary statistics.

    """

    def is_leaf(node):
        if split_scan_layers and isinstance(node, ArrayStacked):
            return True
        return hax is not None and (
            hax.is_named_array(node) or (split_scan_layers and isinstance(node, hax.nn.Stacked))
        )

    def _rec_log_magnitudes(norms, hists, path_prefix, tree):
        leaf_key_paths = tree_utils.leaf_key_paths(tree, prefix=path_prefix, is_leaf=is_leaf)
        del path_prefix
        for key_path, g in zip(
            jax.tree.leaves(leaf_key_paths, is_leaf=is_leaf),
            jax.tree.leaves(tree, is_leaf=is_leaf),
            strict=True,
        ):
            if hax is not None and split_scan_layers and isinstance(g, hax.nn.Stacked):
                vmapped_norms, vmapped_hists = hax.vmap(_rec_log_magnitudes, g.Block)({}, {}, "", g.stacked)

                for k, v in vmapped_norms.items():
                    for i in range(g.Block.size):
                        norms[f"{key_path}.{i}.{k}"] = v[i]

                for k, v in vmapped_hists.items():
                    for i in range(g.Block.size):
                        hists[f"{key_path}.{i}.{k}"] = jax.tree.map(lambda x: x[i] if is_arrayish(x) else x, v)

                if include_norms:
                    for sub_key, leaf in _stacked_leaves(g.stacked):
                        norms[f"{key_path}.stacked.{sub_key}"] = optax.global_norm(leaf)

            elif split_scan_layers and isinstance(g, ArrayStacked):
                num_layers = g.num_layers
                in_axes = layer_in_axes(g.stacked, num_layers, is_array_like=is_arrayish)
                vmapped_norms, vmapped_hists = jax.vmap(_rec_log_magnitudes, in_axes=(None, None, None, in_axes))(
                    {}, {}, "", g.stacked
                )

                for k, v in vmapped_norms.items():
                    for i in range(num_layers):
                        norms[f"{key_path}.{i}.{k}"] = v[i]

                for k, v in vmapped_hists.items():
                    for i in range(num_layers):
                        hists[f"{key_path}.{i}.{k}"] = jax.tree.map(lambda x: x[i] if is_arrayish(x) else x, v)

                if include_norms:
                    for sub_key, leaf in _stacked_leaves(g.stacked):
                        norms[f"{key_path}.stacked.{sub_key}"] = optax.global_norm(leaf)

            elif hax is not None and isinstance(g, hax.NamedArray):
                if include_norms:
                    norms[key_path] = optax.global_norm(g)
                if include_histogram:
                    hists[key_path] = SummaryStats.from_sharded_array(
                        g.array, spec=hax.partitioning.pspec_for_axis(g.axes)
                    )
            elif is_arrayish(g):
                if include_norms:
                    norms[key_path] = optax.global_norm(g)

                if include_histogram:
                    with jax.named_scope(f"histogram({prefix}/{key_path})"):
                        hist = SummaryStats.from_array(g, include_histogram=include_histogram)
                        hists[key_path] = hist

        return norms, hists

    norms_to_log: dict[str, jax.Array] = {}
    hists_to_log: dict[str, SummaryStats] = {}

    _rec_log_magnitudes(norms_to_log, hists_to_log, None, tree)

    to_log: dict[str, jax.Array | SummaryStats] = {}

    for key, value in norms_to_log.items():
        if include_per_parameter_norms:
            to_log[f"{prefix}/norm/{key}"] = value

    to_log[f"{prefix}/norm/total"] = cast(jax.Array, optax.global_norm(tree))

    for key, hist in hists_to_log.items():
        to_log[f"{prefix}/hist/{key}"] = hist

    return to_log
