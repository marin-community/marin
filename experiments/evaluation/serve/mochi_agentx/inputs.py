# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Inputs shared by the Mochi rack benchmark and its offline preparation."""

from pathlib import Path

MODEL_CATALOG = Path(__file__).parent.parent / "models/open-athena/Mochi-SFT-step400407.yaml"
CONTEXT_WINDOW = 65_536
COHORT_SHA256 = "df9210a110a1ab123478dc33e7e3e2af722f4a825e09d33b46b48fdaf0e6b6c4"
