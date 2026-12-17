# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Workspace selection shared by local validation and regional worker setup."""

from iris.rpc import job_pb2

WORKER_PACKAGES = ("marin-root", "marin-core", "marin-shellbox", "marin-taskforge")
WORKER_EXTRAS = ("cpu", "dedup", "daytona", "shellsim")
# The outer worker hosts Shellbox's nested bubblewrap sandbox, as in driver.py.
WORKER_CONTAINER_PROFILE = job_pb2.ContainerProfile.Name(job_pb2.CONTAINER_PROFILE_PRIVILEGED)
