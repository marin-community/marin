# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify that a replay machine cannot inspect future repository objects."""

from experiments.bigmochi_trace_repair import swe_workspace


def test_preparation_keeps_base_and_discards_future_refs_and_objects(tmp_path):
    repo = tmp_path / "testbed"
    repo.mkdir()
    git = swe_workspace.git
    git(repo, "init", "--quiet", "-b", "main")
    git(repo, "config", "user.name", "Test Fixture")
    git(repo, "config", "user.email", "fixture@example.invalid")
    source = repo / "project.py"
    source.write_text("value = 0\n")
    git(repo, "add", source.name)
    git(repo, "commit", "--quiet", "-m", "initial")
    source.write_text("value = 1\n")
    git(repo, "commit", "--quiet", "-am", "base")
    base = git(repo, "rev-parse", "HEAD").stdout.strip()
    git(repo, "checkout", "--quiet", "-b", "future")
    source.write_text("value = 2\n")
    git(repo, "commit", "--quiet", "-am", "future fix")
    future = git(repo, "rev-parse", "HEAD").stdout.strip()
    git(repo, "checkout", "--quiet", "main")
    temporary = repo / "unreachable.txt"
    temporary.write_text("discarded")
    unreachable = git(repo, "hash-object", "-w", temporary.name).stdout.strip()
    temporary.unlink()

    assert swe_workspace.prepare_base_only(repo) == base
    assert swe_workspace.verify_base_only(repo) == base
    assert git(repo, "branch", "--show-current").stdout.strip() == "main"
    assert source.read_text() == "value = 1\n"
    assert git(repo, "status", "--porcelain").stdout == ""
    assert git(repo, "cat-file", "-e", future, check=False).returncode != 0
    assert git(repo, "cat-file", "-e", unreachable, check=False).returncode != 0
