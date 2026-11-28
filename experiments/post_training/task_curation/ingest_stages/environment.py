# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Workspace selection shared by local validation and regional worker setup."""

WORKER_PACKAGES = ("marin-root", "marin-core", "marin-shellbox")
WORKER_EXTRAS = ("cpu", "dedup", "daytona")
