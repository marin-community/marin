# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pulumi entry point for the CoreWeave Loom deployment."""

from infrastructure import LoomConfig, create_infrastructure  # pyrefly: ignore[missing-import]

create_infrastructure(LoomConfig.from_pulumi())
