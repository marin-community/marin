# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Database values shared by Atlas seals and the release audit."""

from enum import StrEnum


class LoadKind(StrEnum):
    CATALOG = "catalog"
    CURRICULUM = "curriculum"


SEALED_LOAD_SQLSTATE = "23514"
SELECTED_LOAD_NAME = "latest"
