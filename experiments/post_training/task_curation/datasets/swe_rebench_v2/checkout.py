# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair the solver checkout in a published SWE-rebench setup command."""

import re
import shlex

# Match the archived setup verbatim so a changed checkout recipe requires review.
TESTBED = "/testbed"
CHECKOUT = re.compile(
    rf"^(?P<cleanup>cd / && rm -rf {TESTBED} && mkdir -p {TESTBED})\n"
    rf"git clone -o origin (?P<url>https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+) {TESTBED}\n"
    rf"chmod -R 777 {TESTBED}\ncd {TESTBED}\ngit reset --hard (?P<base>[a-f0-9]{{40}})\ngit remote remove origin$",
    re.MULTILINE,
)


def base_only_setup(command: str) -> str:
    """Rewrite setup to fetch the base commit and retain tags used for package versions."""
    matches = list(CHECKOUT.finditer(command))
    if len(matches) != 1:
        raise ValueError("Expected exactly one published SWE-rebench checkout block")
    match = matches[0]
    checkout = (
        # Bash ignores set -e for a failed rm in the middle of an && chain.
        f"{match['cleanup']} || exit 1\n"
        f"git init -q {TESTBED}\n"
        f"cd {TESTBED}\n"
        f"git fetch --no-write-fetch-head --no-recurse-submodules {match['url']} {match['base']}:refs/heads/base\n"
        f"git checkout -q --detach {match['base']}"
    )
    return command[: match.start()] + checkout + command[match.end() :]


def repaired_bash_setup(command: str) -> str:
    """Preserve the released Bash invocation and change only its checkout block."""
    args = shlex.split(command)
    if len(args) != 3 or args[:2] != ["bash", "-c"] or shlex.join(args) != command:
        raise ValueError("Expected the released SWE-rebench setup to use an explicit bash -c command")
    args[2] = base_only_setup(args[2])
    return shlex.join(args)
