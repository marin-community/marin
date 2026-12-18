# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a base-only Git workspace inside a disposable SWE-rebench sandbox."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

BASE_MARKER = "trace-repair-base"


def git(repository: Path, *arguments: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run Git without inheriting host repositories, alternates or config."""
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    environment.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null", GIT_TERMINAL_PROMPT="0")
    return subprocess.run(
        ["git", "-c", f"safe.directory={repository}", "-C", str(repository), *arguments],
        env=environment,
        capture_output=True,
        text=True,
        check=check,
        timeout=120,
    )


def clear_pip_caches() -> None:
    """Clear pip caches in the guest's user homes and configured pip cache."""
    pip_cache = [sys.executable, "-m", "pip", "cache"]
    location = subprocess.run([*pip_cache, "dir"], capture_output=True, text=True, timeout=30)
    if location.returncode == 0 and Path(location.stdout.strip()).is_dir():
        subprocess.run([*pip_cache, "purge"], capture_output=True, check=True, timeout=30)
    homes = {Path.home(), Path("/root"), *Path("/home").glob("*")}
    for home in homes:
        cache = home / ".cache" / "pip"
        if not os.access(cache.parent, os.X_OK):
            continue
        if cache.is_symlink():
            cache.unlink()
        elif cache.is_dir() and os.access(cache, os.R_OK | os.X_OK):
            shutil.rmtree(cache)


def verify_base_only(repository: Path) -> str:
    """Require the original base, one reachable commit and zero unreachable objects."""
    expected = (repository / ".git" / BASE_MARKER).read_text().strip()
    actual = git(repository, "rev-parse", "--verify", "HEAD^{commit}").stdout.strip()
    reachable = git(repository, "rev-list", "--all").stdout.split()
    unreachable = git(repository, "fsck", "--full", "--no-progress", "--no-reflogs", "--unreachable").stdout.strip()
    if actual != expected or reachable != [expected] or unreachable:
        raise ValueError("the workspace does not contain exactly the original base commit and its tree")
    return expected


def prepare_base_only(repository: Path) -> str:
    """Fetch only HEAD into new Git metadata while preserving the authored working files."""
    repository = repository.resolve(strict=True)
    git_dir = repository / ".git"
    actual_git_dir = Path(git(repository, "rev-parse", "--absolute-git-dir").stdout.strip())
    if git_dir.is_symlink() or not git_dir.is_dir() or actual_git_dir != git_dir:
        raise ValueError("expected standalone Git metadata inside the task workspace")
    base = git(repository, "rev-parse", "--verify", "HEAD^{commit}").stdout.strip()
    branch = git(repository, "symbolic-ref", "--quiet", "HEAD", check=False).stdout.strip()
    with TemporaryDirectory(prefix=".trace-repair-", dir=repository) as temporary:
        checkout = Path(temporary)
        git(checkout, "init", "--quiet")
        git(
            checkout,
            "-c",
            "protocol.file.allow=always",
            "fetch",
            "--quiet",
            "--depth=1",
            "--no-tags",
            repository.as_uri(),
            "HEAD",
        )
        fetched = git(checkout, "rev-parse", "--verify", "FETCH_HEAD^{commit}").stdout.strip()
        if fetched != base:
            raise ValueError("the clean checkout resolved to a different base commit")
        if branch:
            git(checkout, "update-ref", branch, base)
            git(checkout, "symbolic-ref", "HEAD", branch)
        else:
            git(checkout, "update-ref", "--no-deref", "HEAD", base)
        git(checkout, "read-tree", base)
        (checkout / ".git" / "FETCH_HEAD").unlink()
        (checkout / ".git" / BASE_MARKER).write_text(base + "\n")
        verify_base_only(checkout)
        shutil.rmtree(git_dir)
        (checkout / ".git").rename(git_dir)
    return verify_base_only(repository)


if __name__ == "__main__":
    root = Path("/testbed")
    if "--verify" not in sys.argv[1:]:
        prepare_base_only(root)
    clear_pip_caches()
    verify_base_only(root)
