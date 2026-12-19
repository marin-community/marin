# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair the solver checkout in a published SWE-rebench setup command."""

import re
import shlex

TESTBED = "/testbed"
GITHUB_REPO_PREFIX = "https://github.com/"
_CLEANUP = f"cd / && rm -rf {TESTBED} && mkdir -p {TESTBED}"
_REPO_URL_PATTERN = rf"{re.escape(GITHUB_REPO_PREFIX)}[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+"
_SHA_PATTERN = r"[a-f0-9]{40}"

# Match the archived setup verbatim so a changed checkout recipe requires review.
CHECKOUT = re.compile(
    rf"^(?P<cleanup>{re.escape(_CLEANUP)})\n"
    rf"git clone -o origin (?P<url>{_REPO_URL_PATTERN}) {re.escape(TESTBED)}\n"
    rf"chmod -R 777 {re.escape(TESTBED)}\ncd {re.escape(TESTBED)}\n"
    rf"git reset --hard (?P<base>{_SHA_PATTERN})\ngit remote remove origin$",
    re.MULTILINE,
)
_TESTBED_CLONE_RE = re.compile(rf"\bgit\s+clone\b[^\n]*[\s'\"=]{re.escape(TESTBED)}(?=$|[\s'\"&;|)/])")


def _render_base_only_checkout(cleanup: str, url: str, base: str, *, checkout_ref: str | None = None) -> str:
    """Render the base-only checkout block (also used to build BASE_ONLY_CHECKOUT from one template)."""
    target = base if checkout_ref is None else checkout_ref
    return (
        # Bash ignores set -e for a failed rm in the middle of an && chain.
        f"{cleanup} || exit 1\n"
        f"git init -q {TESTBED}\n"
        f"cd {TESTBED}\n"
        f"git fetch --no-write-fetch-head --no-recurse-submodules {url} {base}:refs/heads/base\n"
        f"git checkout -q --detach {target}\n"
        f"chmod -R a+rwX {TESTBED}"
    )


_SENTINELS = {
    "__CLEANUP__": re.escape(_CLEANUP),
    "__URL__": f"(?P<url>{_REPO_URL_PATTERN})",
    "__BASE__": f"(?P<base>{_SHA_PATTERN})",
    "__CHECKOUT_REF__": "(?P=base)",
}


def _compile_base_only_pattern() -> re.Pattern[str]:
    pattern = re.escape(
        _render_base_only_checkout("__CLEANUP__", "__URL__", "__BASE__", checkout_ref="__CHECKOUT_REF__")
    )
    for sentinel, regex in _SENTINELS.items():
        pattern = pattern.replace(re.escape(sentinel), regex)
    return re.compile(f"^{pattern}$", re.MULTILINE)


BASE_ONLY_CHECKOUT = _compile_base_only_pattern()


def _unwrap_bash_c(command: str) -> str | None:
    """Return the inner script when command is a canonical `bash -c <script>` invocation, else None."""
    args = shlex.split(command)
    if len(args) == 3 and args[:2] == ["bash", "-c"] and shlex.join(args) == command:
        return args[2]
    return None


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
    checkout = _render_base_only_checkout(match["cleanup"], match["url"], match["base"])
    repaired = command[: match.start()] + checkout + command[match.end() :]
    _assert_no_target_clone(repaired, match["url"])
    return repaired


def repaired_bash_setup(command: str) -> str:
    """Preserve the released Bash invocation and change only its checkout block."""
    script = _unwrap_bash_c(command)
    if script is None:
        raise ValueError("Expected the released SWE-rebench setup to use an explicit bash -c command")
    return shlex.join(["bash", "-c", base_only_setup(script)])


def github_repository(url: str) -> str:
    """Normalize a GitHub repository URL to its case-insensitive owner and name."""
    url = url.rstrip("/")
    if re.fullmatch(_REPO_URL_PATTERN, url) is None:
        raise ValueError(f"Expected a GitHub repository URL: {url}")
    return url.removeprefix(GITHUB_REPO_PREFIX).removesuffix(".git").lower()


def base_only_repository(command: str) -> str:
    """Verify the released base-only checkout and return its normalized GitHub repository."""
    script = _unwrap_bash_c(command)
    matches = [] if script is None else list(BASE_ONLY_CHECKOUT.finditer(script))
    if len(matches) != 1:
        raise ValueError("Expected exactly one canonical base-only SWE-rebench checkout")
    assert script is not None
    url = matches[0]["url"]
    _assert_no_target_clone(script, url)
    return github_repository(url)


def ensure_base_only_setup(command: str) -> str:
    """Enforce a base-only checkout for a sealed setup command.

    Rewrites a legacy clone/reset block to a base-only fetch, verifies an already-repaired checkout
    does not re-clone /testbed or the task repository, and rejects unrecognized git clones targeting
    /testbed or malformed shell quoting.
    """
    script = _unwrap_bash_c(command)
    if script is not None:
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
