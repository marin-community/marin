# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The landing page's presentation rules.

KPI tiles and chart panels carry no secondary line of text, the source table's
columns resize with the pointer, and no third "declared use" category exists.
The Node checks render the page's own dashboard.js and column-widths.js into a
minimal DOM.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

DIST = Path(__file__).resolve().parents[1] / "dist"
CHECKS = {
    "dashboard_render_check.mjs": "the tiles and every chart panel render no subtitle or caption",
    "column_widths_check.mjs": "the source table columns resize with the pointer",
}


def run_check(name: str) -> None:
    result = subprocess.run(["node", str(Path(__file__).with_name(name))], capture_output=True, text=True)
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize(("name", "behavior"), sorted(CHECKS.items()))
def test_landing_page_renders_without_captions_and_resizes_columns(name: str, behavior: str) -> None:
    run_check(name)


def test_landing_assets_carry_no_third_use_and_no_caption_hooks() -> None:
    forbidden = {
        "app.js": ("No declared use", "NO DECLARED USE"),
        "dashboard.js": ("No declared use", "NO DECLARED USE", "tile-note", "chart-note", "bars-summary"),
        "dashboard-metrics.js": ("No declared use", "NO DECLARED USE", "undeclared"),
        "index.html": ('id="chart-note"', "No declared use", "NO DECLARED USE"),
        "dashboard.css": (".tile-note", ".chart-note", ".bars-summary", ".bar-group-unit"),
    }
    for name, strings in forbidden.items():
        text = (DIST / name).read_text()
        for string in strings:
            assert string not in text, f"{name} still carries {string!r}"
