# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""ProgramGym/programgym-1648's 1,648 pinned Harbor packages, lowered to run offline.

Every package is a reverse-engineering task: ``environment/Dockerfile`` ships one compiled binary and
its documentation, and ``tests/test.sh`` recreates the binary's observed behavior with the package's
own ``/tests/programgym_task.json`` metadata. The pinned release declares
``[environment].network_mode = "public"`` and ``[agent].network_mode = "allowlist"`` with
``allowed_hosts = ["api.anthropic.com", "api.openai.com"]`` on all 1,648 packages; the allowlist names
the model endpoints ProgramGym's own agent loop calls from inside its sandbox. This repository's
harness drives the model outside the task machine and runs only the shell tool inside it, so the
machine needs neither host.

The measured population backs that reading: no instruction names either host, no ``tests/test.sh``
fetches anything, and every package-manager instruction lives in the two Dockerfiles, so dependency
traffic stays at image build time. The packages' Compose ``build`` mappings pass only host-templated
ProgramGym mirror settings, and the Dockerfiles declare the same values as their own ``ARG`` defaults.

The converter therefore rewrites every phase's network declaration to ``no-network`` before lowering,
which keeps the agent offline with the shipped binary and grades on a separate verifier that is
offline too. A package that allowlists a host its own work needs is deferred instead, because that
access cannot be lowered.
"""

import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import tomlkit
from taskcompendium.convert.answers import unsupported
from taskcompendium.importers.harbor.config import TASK_CONFIG, NetworkMode
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets import harbor_cohorts
from experiments.post_training.task_curation.harbor_packages import extract_package

AGENT_API_HOSTS = frozenset({"api.anthropic.com", "api.openai.com"})
"""The model endpoints ProgramGym's in-sandbox agent loop calls; the harness calls them from the host."""
ALLOWLIST_KEY = "allowed_hosts"
ALLOWLIST_REASON = "agent_allowlist_hosts"
"""Why a package that allowlists task-relevant hosts is deferred: the machines cannot express it."""


def _offline_section(section: dict[str, Any] | None, name: str) -> str | None:
    """Set one phase's network declaration to offline; return a rejection reason for an unusable allowlist."""
    if section is None:
        return None
    hosts = {str(host) for host in section.pop(ALLOWLIST_KEY, ())}
    if section.get("network_mode") == NetworkMode.ALLOWLIST and not hosts <= AGENT_API_HOSTS:
        return f"{name} allowlist names {', '.join(sorted(hosts - AGENT_API_HOSTS))}"
    section["network_mode"] = NetworkMode.NO_NETWORK.value
    if "allow_internet" in section:
        section["allow_internet"] = False
    return None


def _offline_network(config: dict[str, Any]) -> str | None:
    """Rewrite the agent, environment and verifier network declarations to offline.

    Harbor's default policy is public, so a verifier environment that declares none is rewritten too;
    only a table the package already has is touched, because declaring ``[verifier.environment]``
    would turn a shared verifier into a separate machine.
    """
    reasons = (
        _offline_section(config.get("agent"), "agent"),
        _offline_section(config.get("environment"), "environment"),
        _offline_section(config.get("verifier"), "verifier"),
        _offline_section((config.get("verifier") or {}).get("environment"), "verifier.environment"),
    )
    return next((reason for reason in reasons if reason is not None), None)


def lower_offline(directory: Path, row: RawRow) -> TaskSpec | ImportRejection:
    """Rewrite one extracted package's network policy, then lower it with the Harbor importer."""
    path = directory / TASK_CONFIG
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    rejection = _offline_network(config)
    if rejection is not None:
        return unsupported(ALLOWLIST_REASON, f"{row.id}: {rejection}")
    path.write_text(tomlkit.dumps(config), encoding="utf-8")
    return harbor_cohorts.lower_directory(directory, row)


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one row's Harbor package as an offline task."""
    with TemporaryDirectory(prefix="programgym-") as root:
        directory = Path(root) / row.data["name"]
        extract_package(row.data["archive"], directory)
        return lower_offline(directory, row)
