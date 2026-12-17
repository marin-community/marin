# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Make `infra/openbao-config` modules importable when pytest runs from the repo root."""

import sys
from pathlib import Path

OPENBAO_CONFIG_DIR = str(Path(__file__).resolve().parents[1])
if OPENBAO_CONFIG_DIR not in sys.path:
    sys.path.insert(0, OPENBAO_CONFIG_DIR)
