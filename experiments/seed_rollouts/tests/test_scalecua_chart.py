# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify the ScaleCUA chart reward rejects untouched workbooks before any score."""

import ast

import pytest

from experiments.seed_rollouts.held_sources.scalecua_chart import CHART_METRIC, harden_chart_reward

ORIGINAL_METRIC = """
def check_calc_chart_creation__2bd59342(result_state, expected_state, **options) -> float:
    if not result_state.get('exists', False):
        return 0.0
    score = 0.0
    expected_chart_count = result_state.get('order_id_count', 0)
    if expected_chart_count == 0:
        return 0.0
    if result_state.get('has_expected_structure', False):
        score += 0.15
    if result_state.get('has_chart_column', False):
        score += 0.1
    if result_state.get('has_jan_feb_mar_cols', False):
        score += 0.1
    chart_count = result_state.get('chart_count', 0)
    if chart_count == expected_chart_count:
        score += 0.4
    elif chart_count > 0:
        score += 0.4 * min(chart_count / expected_chart_count, 1.0)
    column_chart_count = result_state.get('column_chart_count', 0)
    if column_chart_count == expected_chart_count:
        score += 0.15
    elif column_chart_count > 0 and chart_count > 0:
        score += 0.15 * min(column_chart_count / chart_count, 1.0)
    charts_with_correct_data = result_state.get('charts_with_correct_data', 0)
    if charts_with_correct_data > 0 and chart_count > 0:
        score += 0.1 * min(charts_with_correct_data / chart_count, 1.0)
    chart_cells_with_content = result_state.get('chart_cells_with_content', 0)
    if chart_count == 0 and chart_cells_with_content >= expected_chart_count * 0.5:
        score = max(score, 0.5)
    return min(score, 1.0)
"""


def _metric(reward: str):
    namespace: dict = {}
    tree = ast.parse(reward)
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == CHART_METRIC]
    assert len(definitions) == 1
    module = ast.Module(body=definitions, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), "scale-cua-chart", "exec"), namespace)
    return namespace[CHART_METRIC]


def test_hardened_chart_metric_scores_untouched_workbook_zero():
    metric = _metric(harden_chart_reward(ORIGINAL_METRIC))
    untouched = {
        "exists": True,
        "order_id_count": 18,
        "has_expected_structure": True,
        "has_chart_column": True,
        "has_jan_feb_mar_cols": True,
        "chart_count": 0,
        "column_chart_count": 0,
        "charts_with_correct_data": 0,
        "chart_cells_with_content": 18,
    }
    assert metric(untouched, []) == 0.0


def test_hardened_chart_metric_keeps_full_chart_score():
    metric = _metric(harden_chart_reward(ORIGINAL_METRIC))
    valid = {
        "exists": True,
        "order_id_count": 18,
        "has_expected_structure": True,
        "has_chart_column": True,
        "has_jan_feb_mar_cols": True,
        "chart_count": 18,
        "column_chart_count": 18,
        "charts_with_correct_data": 18,
        "chart_cells_with_content": 18,
    }
    assert metric(valid, []) == pytest.approx(1.0)


def test_hardened_chart_metric_rejects_non_chart_paths():
    metric = _metric(harden_chart_reward(ORIGINAL_METRIC))
    base = {
        "exists": True,
        "order_id_count": 18,
        "has_expected_structure": True,
        "has_chart_column": True,
        "has_jan_feb_mar_cols": True,
        "chart_count": 18,
        "column_chart_count": 18,
        "charts_with_correct_data": 18,
        "chart_cells_with_content": 18,
    }
    assert metric({**base, "chart_count": 0}, []) == 0.0
    assert metric({**base, "column_chart_count": 0}, []) == 0.0
    assert metric({**base, "charts_with_correct_data": 0}, []) == 0.0


def test_harden_chart_reward_requires_known_source():
    with pytest.raises(ValueError):
        harden_chart_reward("def unrelated():\n    return 1.0\n")
