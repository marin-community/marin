# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Harden the ScaleCUA chart verifier so an untouched workbook cannot earn credit.

The original ``extreme1228/ScaleCUA`` task 2bd59342 reward awards 0.35 for pre-existing workbook
structure before checking whether a chart exists. It also awards 0.5 when half the Chart cells carry
any content or fill even with zero charts. The repaired metric requires at least one chart, at least
one column chart, and at least one chart with Jan-Mar data references before any score, and removes
the cell-content shortcut.
"""

from __future__ import annotations

import ast

CHART_TASK_PREFIX = "extreme1228_scalecua:2bd59342-"
CHART_METRIC = "check_calc_chart_creation__2bd59342"
_ORIGINAL_GUARD = (
    "    expected_chart_count = result_state.get('order_id_count', 0)\n"
    "    if expected_chart_count == 0:\n"
    "        return 0.0\n"
)
_REPAIRED_GUARD = (
    "    expected_chart_count = result_state.get('order_id_count', 0)\n"
    "    if expected_chart_count == 0:\n"
    "        return 0.0\n"
    "    if result_state.get('chart_count', 0) <= 0:\n"
    "        return 0.0\n"
    "    if result_state.get('column_chart_count', 0) <= 0:\n"
    "        return 0.0\n"
    "    if result_state.get('charts_with_correct_data', 0) <= 0:\n"
    "        return 0.0\n"
)
_CELL_CONTENT_HACK = (
    "    chart_cells_with_content = result_state.get('chart_cells_with_content', 0)\n"
    "    if chart_count == 0 and chart_cells_with_content >= expected_chart_count * 0.5:\n"
    "        score = max(score, 0.5)\n"
)


def harden_chart_reward(source: str) -> str:
    """Return the chart reward with the untouched-workbook credit paths removed."""
    if _REPAIRED_GUARD in source:
        return source
    if _ORIGINAL_GUARD not in source:
        raise ValueError("the ScaleCUA chart reward no longer matches the expected guard")
    if _CELL_CONTENT_HACK not in source:
        raise ValueError("the ScaleCUA chart reward no longer contains the expected cell-content shortcut")
    patched = source.replace(_ORIGINAL_GUARD, _REPAIRED_GUARD, 1).replace(_CELL_CONTENT_HACK, "", 1)
    tree = ast.parse(patched)
    if not any(isinstance(node, ast.FunctionDef) and node.name == CHART_METRIC for node in tree.body):
        raise ValueError("the patched ScaleCUA chart reward is missing its metric function")
    return patched
