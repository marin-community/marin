# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The landing page's presentation rules.

KPI tiles and chart panels carry no secondary line of text, the source table's
columns resize with the pointer, the dataset chip picker above the plot adds and
removes the plotted datasets, and no third "declared use" category exists.
Every check renders the page's own scripts into a minimal DOM.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

CHECKS = {
    "dashboard_render_check.mjs": "the tiles and every chart panel render no subtitle or caption",
    "dataset_picker_check.mjs": "the dataset chip picker adds, removes and resets the plotted datasets",
    "column_widths_check.mjs": "the source table columns resize with the pointer",
}


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize(("name", "behavior"), sorted(CHECKS.items()))
def test_landing_page_renders_without_captions_and_resizes_columns(name: str, behavior: str) -> None:
    result = subprocess.run(["node", str(Path(__file__).with_name(name))], capture_output=True, text=True)
    assert result.returncode == 0, f"{behavior}: {result.stdout}\n{result.stderr}"
