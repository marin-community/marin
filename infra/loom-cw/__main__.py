# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pulumi entry point for the CoreWeave Loom deployment."""

import os

from infrastructure import DeploymentConfig, create_infrastructure  # pyrefly: ignore[missing-import]

if not os.environ.get("KUBECONFIG"):
    raise ValueError("marin-loom-cw requires KUBECONFIG in the environment")

create_infrastructure(DeploymentConfig.from_pulumi())
