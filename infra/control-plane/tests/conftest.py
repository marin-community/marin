# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pytest configuration exposing `infra/control-plane` modules for testing."""

import sys
from pathlib import Path

CONTROL_PLANE_DIR = str(Path(__file__).resolve().parents[1])
if CONTROL_PLANE_DIR not in sys.path:
    sys.path.insert(0, CONTROL_PLANE_DIR)
