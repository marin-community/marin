# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The landing page's rendered checks.

Every tile, chart panel and metric total comes from the page's own scripts
(`dist/dashboard.js`, `dist/dashboard-metrics.js` and `dist/column-widths.js`)
rendered into a minimal DOM, so each check asserts on the element tree and the
arithmetic the browser runs.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

CHECKS = {
    "dashboard_reconciliation_check.mjs": "the tiles, charts and table reconcile through one metric module",
    "dashboard_render_check.mjs": "the tiles and every chart panel render no subtitle, caption or remainder row",
    "dataset_picker_check.mjs": "the dataset chip picker adds, removes and resets the plotted datasets",
    "column_widths_check.mjs": "the source table columns resize with the pointer",
    "source_table_ui_check.mjs": "the source table drops redundant columns, filters RL/SFT, and renders SFT N/A chips",
}


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize(("name", "behavior"), sorted(CHECKS.items()))
def test_landing_page_renders_and_reconciles(name: str, behavior: str) -> None:
    result = subprocess.run(["node", str(Path(__file__).with_name(name))], capture_output=True, text=True)
    assert result.returncode == 0, f"{behavior}: {result.stdout}\n{result.stderr}"
