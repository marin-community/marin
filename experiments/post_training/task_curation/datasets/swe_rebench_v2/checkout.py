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
BASE_ONLY_CHECKOUT = re.compile(
    rf"^cd / && rm -rf {TESTBED} && mkdir -p {TESTBED} \|\| exit 1\n"
    rf"git init -q {TESTBED}\n"
    rf"cd {TESTBED}\n"
    rf"git fetch --no-write-fetch-head --no-recurse-submodules "
    rf"(?P<url>https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+) "
    rf"(?P<base>[a-f0-9]{{40}}):refs/heads/base\n"
    rf"git checkout -q --detach (?P=base)$",
    re.MULTILINE,
)
_TESTBED_CLONE_RE = re.compile(rf"\bgit\s+clone\b[^\n]*[\s'\"=]{re.escape(TESTBED)}(?=$|[\s'\"&;|)/])")


def _assert_no_target_clone(script: str, repo_url: str) -> None:
    """Fail closed if a script still clones the target repo or anything into /testbed."""
    if _TESTBED_CLONE_RE.search(script):
        raise ValueError(f"SWE-rebench setup still contains a git clone targeting {TESTBED}")
    repo_pattern = re.compile(
        rf"\bgit\s+clone\b[^\n]*{re.escape(repo_url)}(?:\.git)?(?=$|[\s'\"&;|)])",
        re.IGNORECASE,
    )
    if repo_pattern.search(script):
        raise ValueError(f"SWE-rebench setup still contains a git clone of {repo_url}")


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
    repaired = command[: match.start()] + checkout + command[match.end() :]
    _assert_no_target_clone(repaired, match["url"])
    return repaired


def repaired_bash_setup(command: str) -> str:
    """Preserve the released Bash invocation and change only its checkout block."""
    args = shlex.split(command)
    if len(args) != 3 or args[:2] != ["bash", "-c"] or shlex.join(args) != command:
        raise ValueError("Expected the released SWE-rebench setup to use an explicit bash -c command")
    args[2] = base_only_setup(args[2])
    return shlex.join(args)


def ensure_base_only_setup(command: str) -> str:
    """Enforce a base-only checkout for a sealed SWE-rebench setup command, failing closed on any target git clone."""
    try:
        args = shlex.split(command)
    except ValueError:
        args = []
    if len(args) == 3 and args[:2] == ["bash", "-c"] and shlex.join(args) == command:
        script = args[2]
        if CHECKOUT.search(script):
            return repaired_bash_setup(command)
        base_only = BASE_ONLY_CHECKOUT.search(script)
        if base_only is not None:
            _assert_no_target_clone(script, base_only["url"])
            return command
        if _TESTBED_CLONE_RE.search(script):
            raise ValueError(f"Unrecognized git clone targeting {TESTBED} in SWE-rebench setup command")
        return command
    if _TESTBED_CLONE_RE.search(command):
        raise ValueError(f"Unrecognized git clone targeting {TESTBED} in SWE-rebench setup command")
    return command
