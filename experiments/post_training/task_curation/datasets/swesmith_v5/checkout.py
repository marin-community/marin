# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair the solver checkout in swesmith-verifier-repaired-v5 bootstrap grading.py."""

import re

_LEGACY_CHECKOUT = (
    "    checked(\n"
    "        command(\n"
    '            ["git", "clone", "--no-local", "--single-branch", "--branch", "task-bug", str(repo), str(WORKSPACE)],\n'
    "            cwd=TRUST,\n"
    "            timeout=pins.setup_timeout,\n"
    "        )\n"
    "    )\n"
    '    checked(git(WORKSPACE, "checkout", "-B", pins.branch, pins.bug))\n'
    '    checked(git(WORKSPACE, "remote", "set-url", "origin", pins.repository))'
)

_BASE_ONLY_CHECKOUT = (
    "    WORKSPACE.mkdir(parents=True, exist_ok=True)\n"
    '    checked(git(WORKSPACE, "init", "-q"))\n'
    "    checked(\n"
    "        git(\n"
    "            WORKSPACE,\n"
    '            "fetch",\n'
    '            "-q",\n'
    '            "--depth=1",\n'
    '            "--no-tags",\n'
    '            "--no-write-fetch-head",\n'
    '            "--no-recurse-submodules",\n'
    "            repo.as_uri(),\n"
    '            f"{pins.bug}:refs/heads/{pins.branch}",\n'
    "            timeout=pins.setup_timeout,\n"
    "        )\n"
    "    )\n"
    '    checked(git(WORKSPACE, "checkout", "-q", pins.branch))'
)

_FORBIDDEN_WORKSPACE_GIT_RE = re.compile(r'"clone"|"set-url"')


def repair_grading_script(source: str) -> str:
    """Rewrite swesmith-v5 bootstrap to shallow-fetch only pins.bug with no HEAD~1 parent and no remote."""
    count = source.count(_LEGACY_CHECKOUT)
    if count != 1:
        raise ValueError(f"Expected exactly one legacy swesmith-v5 checkout block, found {count}")
    repaired = source.replace(_LEGACY_CHECKOUT, _BASE_ONLY_CHECKOUT, 1)
    if _FORBIDDEN_WORKSPACE_GIT_RE.search(repaired):
        raise ValueError("Repaired swesmith-v5 grading.py still contains a clone or remote set-url call")
    return repaired
