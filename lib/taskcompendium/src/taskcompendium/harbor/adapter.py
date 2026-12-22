# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""On-disk layout constants shared by Harbor task exporters.

The full Harbor TaskSpec exporter is not on ``main`` yet: it needs the launch
branch's executor adapters (tool-provider lowering and the Docker-build route).
This module carries only the archive paths the curated sources already assert.
"""

TASK_SPEC_FILE = "task-spec.json"
ARCHIVED_SOURCE_CONFIG = "source_archive/task.toml"
ARCHIVED_SOURCE_PROVENANCE = "taskcompendium/crosscode-remediation.json"
