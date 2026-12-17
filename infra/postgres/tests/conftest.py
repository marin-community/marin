# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pytest configuration exposing `infra/postgres` modules for testing."""

import sys
from pathlib import Path

POSTGRES_DIR = str(Path(__file__).resolve().parents[1])
if POSTGRES_DIR not in sys.path:
    sys.path.insert(0, POSTGRES_DIR)
