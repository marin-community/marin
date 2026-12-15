# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair the repository clone in GAIR OpenSWE openswe_oss repository Dockerfiles."""

import re

_CLONE_RE = re.compile(
    r"^RUN git clone (?P<url>https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\.git)?) "
    r"repo && git -C repo checkout (?P<base>[a-f0-9]{40})$",
    re.MULTILINE,
)
_GIT_CLONE_RE = re.compile(r"\bgit\s+clone\b")


def repair_repository_dockerfile(dockerfile: str) -> str:
    """Rewrite environment/repository/Dockerfile to fetch only the base commit and its ancestry with no remote."""
    matches = list(_CLONE_RE.finditer(dockerfile))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one openswe_oss git clone line, found {len(matches)}")
    match = matches[0]
    url = match["url"]
    base = match["base"]
    replacement = (
        f"RUN git init -q repo && "
        f"git -C repo fetch --no-write-fetch-head --no-recurse-submodules {url} {base}:refs/heads/base && "
        f"git -C repo checkout -q --detach {base}"
    )
    repaired = dockerfile[: match.start()] + replacement + dockerfile[match.end() :]
    if _GIT_CLONE_RE.search(repaired):
        raise ValueError("Repaired openswe_oss repository Dockerfile still contains a git clone command")
    return repaired
