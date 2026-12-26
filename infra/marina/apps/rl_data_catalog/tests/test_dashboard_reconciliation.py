# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The landing page's tiles, charts and table reconcile through one metric module."""

import shutil
import subprocess
from pathlib import Path

import pytest

CHECK = Path(__file__).with_name("dashboard_reconciliation_check.mjs")


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_landing_dashboard_tiles_charts_and_table_reconcile() -> None:
    result = subprocess.run(["node", str(CHECK)], capture_output=True, text=True)
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
