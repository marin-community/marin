# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-task repository license policy for the GAIR/OpenSWE TaskTrove cohort.

OpenSWE aggregates tasks from about twelve thousand GitHub repositories, and its own card
declares ``license: other`` with ``license_name: mixed-permissive-and-cc-by-4.0``. The card
therefore grants no single license the cohort could rest on: each task's repository carries
its own license, and the TaskTrove conversion records that license in the task package's
``task.toml`` under ``[metadata].upstream_license``.

The policy keeps a task only when its repository license is permissive. A kept task carries
its license, plus the attribution CC-BY-4.0 requires, in its labels; every other task is
dropped with the reason it was dropped.
"""

import tomllib
from dataclasses import dataclass
from enum import StrEnum

from taskcompendium.models import TaskSpec
from taskcompendium.runtime.resources import resource_bytes

TASK_METADATA_FILE = "task.toml"
"""The task package file whose ``[metadata]`` table records the repository license."""

UPSTREAM_LICENSE_KEY = "upstream_license"
"""The ``[metadata]`` key holding the repository's lowercased license name."""

PERMISSIVE_TASK_LICENSES = frozenset(
    {
        "0bsd",
        "apache-2.0",
        "bsd-1-clause",
        "bsd-2-clause",
        "bsd-3-clause",
        "bsd-3-clause-clear",
        "bsd-4-clause",
        "isc",
        "mit",
        "mit-0",
        "wtfpl",
    }
)
"""Repository licenses this cohort keeps, by lowercased SPDX id.

Every id here is a permissive license on the Blue Oak Council's list, which is the
list the repository's own license policy already admits. The cohort carries no other
permissive family, and its copyleft repositories (GPL, AGPL, LGPL) are dropped.
"""

ATTRIBUTION_TASK_LICENSES = frozenset({"cc-by-4.0"})
"""Licenses a task keeps only while it records the attribution the license requires."""

MISSING_TASK_LICENSE = "missing"
"""The license id reported for a task whose package records no repository license."""

LICENSE_LABEL = "license"
ATTRIBUTION_LABEL = "attribution"


class TaskLicensePolicy(StrEnum):
    """A cohort's per-task repository-license rule."""

    PERMISSIVE = "permissive"


@dataclass(frozen=True)
class TaskLicenseDecision:
    """Whether a cohort keeps one task, with the license it keeps or the reason it drops."""

    keep: bool
    license_id: str
    reason: str
    attribution: str | None = None


def task_repository_license(task: TaskSpec) -> str | None:
    """The repository license a task package records, or None when it records none."""
    for resource in task.resources.verifier:
        if resource.path != TASK_METADATA_FILE:
            continue
        metadata = tomllib.loads(resource_bytes(resource).decode("utf-8")).get("metadata") or {}
        license_id = metadata.get(UPSTREAM_LICENSE_KEY)
        if isinstance(license_id, str) and license_id.strip():
            return license_id.strip().lower()
    return None


def _attribution(task: TaskSpec, license_id: str) -> str:
    """The credit a task under an attribution license must carry."""
    repository = task.id.removesuffix(".tar.gz").rsplit("-", 1)[0].replace("__", "/", 1)
    return f"{repository} under {license_id}, task {task.id}"


def decide_task_license(task: TaskSpec, policy: TaskLicensePolicy) -> TaskLicenseDecision:
    """Decide one task under a cohort policy on the license its package records."""
    if policy is not TaskLicensePolicy.PERMISSIVE:
        raise ValueError(f"Unknown task license policy: {policy}")
    license_id = task_repository_license(task)
    if license_id is None:
        return TaskLicenseDecision(
            keep=False,
            license_id=MISSING_TASK_LICENSE,
            reason=f"{MISSING_TASK_LICENSE}: task package records no {UPSTREAM_LICENSE_KEY}",
        )
    if license_id in PERMISSIVE_TASK_LICENSES:
        return TaskLicenseDecision(keep=True, license_id=license_id, reason="permissive repository license")
    if license_id in ATTRIBUTION_TASK_LICENSES:
        return TaskLicenseDecision(
            keep=True,
            license_id=license_id,
            reason="permissive repository license with attribution",
            attribution=_attribution(task, license_id),
        )
    return TaskLicenseDecision(
        keep=False,
        license_id=license_id,
        reason=f"non-permissive repository license: {license_id}",
    )


def with_task_license(task: TaskSpec, decision: TaskLicenseDecision) -> TaskSpec:
    """Label a kept task with the repository license, and attribution when one is required."""
    labels = {**task.labels, LICENSE_LABEL: decision.license_id}
    if decision.attribution is not None:
        labels[ATTRIBUTION_LABEL] = decision.attribution
    return task.model_copy(update={"labels": labels})
