# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for workspace bundling."""

import io
import os
import re
import subprocess
import zipfile
from unittest.mock import patch

import pytest
from iris.cluster.client.bundle import MAX_BUNDLE_SIZE_BYTES, collect_workspace_files, create_workspace_zip


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hello')")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "main.cpython-312.pyc").write_bytes(b"cached")
    return tmp_path


def _mock_git_none():
    return patch("iris.cluster.client.bundle._get_git_non_ignored_files", return_value=None)


def _mock_git_files(workspace, *rel_paths):
    files = {workspace / p for p in rel_paths}
    return patch("iris.cluster.client.bundle._get_git_non_ignored_files", return_value=files)


def test_collect_falls_back_when_git_unavailable(workspace):
    with _mock_git_none():
        files = collect_workspace_files(workspace)
    rel = {str(f.relative_to(workspace)) for f in files}
    assert "pyproject.toml" in rel
    assert "src/main.py" in rel
    assert not any("__pycache__" in r for r in rel)


@pytest.mark.parametrize("git_repo", [True, False], ids=["tracked", "without-git"])
def test_zip_excludes_development_artifacts_and_keeps_runtime_files(workspace, git_repo):
    runtime = {
        "pyproject.toml",
        "uv.lock",
        "README.md",
        "LICENSE",
        "src/main.py",
        "lib/marin/src/marin/inference/serve_dashboard.html",
        "lib/marin/src/marin/resources/config.json",
        "lib/iris/rust/Cargo.toml",
        "lib/iris/rust/Cargo.lock",
        "lib/iris/rust/src/lib.rs",
        "lib/iris/src/iris/rpc/job_pb2.py",
    }
    development = {
        "docs/guide.md",
        "docs/design/diagram.png",
        "lib/levanter/docs/figures/bitwise_repro_curve.png",
        "tests/snapshots/web/inputs/dbrx.html",
        "lib/iris/tests/e2e/gang_jax_smoke_workload.py",
        "tests/test_june_snowball_model.py",
        "lib/levanter/tests/test_snowball.py",
        "lib/iris/tests/cluster/test_controller.py",
        "tests/blocked.py",
        "gha-creds-test.json",
        "pr_reviews.db",
        "experiments/plot.png",
        "experiments/weights.joblib",
        ".env",
        ".env.bak",
        "src/.env.local",
        ".env~",
        "..env.~undo-tree~",
        "src/#main.py#",
        "src/.#main.py",
        "src/.main.py.swp",
        ".agents/projects/report.md",
        ".github/workflows/ci.yaml",
        "AGENTS.md",
        "lib/iris/OPS.md",
        "lib/iris/config/examples/tpu-demo.ipynb",
        "lib/iris/rust/target/release/libiris_native.so",
        "lib/dupekit/rust/target/release/libdupekit_native.so",
        "lib/finelog/rust/target/debug/finelog-migrate",
        "lib/finelog/rust/target/release/libfinelog_server.so",
        "lib/finelog/rust/target/debug/examples/planner_probe",
        "lib/finelog/rust/target/debug/finelog-server",
        "src/local_extension.so",
        "infra/marina/journeys-out/tasktrove/sources.png",
    }
    for relative in runtime | development:
        path = workspace / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative != "pyproject.toml":
            path.write_text("fixture")

    if git_repo:
        subprocess.run(["git", "init", "--quiet"], cwd=workspace, check=True)
        (workspace / ".gitignore").write_text("*_pb2.py\n")
        subprocess.run(["git", "add", "--force", "."], cwd=workspace, check=True)
        subprocess.run(["git", "rm", "--cached", "lib/iris/src/iris/rpc/job_pb2.py"], cwd=workspace, check=True)

    with zipfile.ZipFile(io.BytesIO(create_workspace_zip(workspace))) as bundle:
        bundled = set(bundle.namelist())
    assert runtime <= bundled
    assert development.isdisjoint(bundled)

    selected_tests = {
        "lib/iris/tests/e2e/gang_jax_smoke_workload.py",
        "tests/test_june_snowball_model.py",
        "lib/levanter/tests/test_snowball.py",
    }
    with zipfile.ZipFile(
        io.BytesIO(
            create_workspace_zip(
                workspace,
                extra_includes=[
                    "tests/*.py",
                    "lib/levanter/tests/*.py",
                    "lib/iris/tests/e2e/*.py",
                    "lib/finelog/rust/target/**/*",
                    "gha-creds-*.json",
                    "pr_reviews.db",
                    ".env*",
                ],
                exclude=re.compile(r"^tests/blocked\.py$"),
            )
        )
    ) as bundle:
        bundled = set(bundle.namelist())
    assert runtime | selected_tests <= bundled
    assert (development - selected_tests).isdisjoint(bundled)


def test_collect_includes_generated_proto_files(workspace):
    rpc_dir = workspace / "src" / "iris" / "rpc"
    rpc_dir.mkdir(parents=True)
    (rpc_dir / "job_pb2.py").write_text("# generated")
    (rpc_dir / "job_pb2.pyi").write_text("# generated")
    (rpc_dir / "controller_connect.py").write_text("# generated")

    with _mock_git_files(workspace, "pyproject.toml", "src/main.py"):
        files = collect_workspace_files(workspace)
    rel = {str(f.relative_to(workspace)) for f in files}
    assert "src/iris/rpc/job_pb2.py" in rel
    assert "src/iris/rpc/job_pb2.pyi" in rel
    assert "src/iris/rpc/controller_connect.py" in rel


def test_collect_adds_caller_extra_includes(workspace):
    # a gitignored build dir the caller needs at runtime (e.g. a bundled frontend dist)
    build = workspace / "build"
    build.mkdir()
    (build / "app.js").write_text("// built")

    with _mock_git_files(workspace, "pyproject.toml"):
        without = {str(f.relative_to(workspace)) for f in collect_workspace_files(workspace)}
        with_hook = {
            str(f.relative_to(workspace)) for f in collect_workspace_files(workspace, extra_includes=["build/**/*"])
        }
    assert "build/app.js" not in without  # gitignored → not bundled by default
    assert "build/app.js" in with_hook  # caller opts it back in


def test_collect_respects_extra_exclude(workspace):
    (workspace / "data").mkdir()
    (workspace / "data" / "big.csv").write_text("1,2,3")

    with _mock_git_none():
        files = collect_workspace_files(workspace, exclude=re.compile(r"^data(/|$)"))
    rel = {str(f.relative_to(workspace)) for f in files}
    assert "data/big.csv" not in rel
    assert "pyproject.toml" in rel


def test_zip_with_all_files_excluded_has_no_bundle(workspace):
    assert create_workspace_zip(workspace, exclude=re.compile(r".*")) == b""


def test_zip_with_files_preserves_workspace_contents(workspace):
    with zipfile.ZipFile(io.BytesIO(create_workspace_zip(workspace))) as archive:
        assert set(archive.namelist()) == {"pyproject.toml", "src/main.py"}
        assert archive.read("src/main.py") == b"print('hello')"


def test_extra_exclude_is_matched_literally_not_verbose(workspace):
    # DEFAULT_EXCLUDE is verbose; the merge must not extend re.VERBOSE onto the
    # caller's pattern, or literal whitespace in it would be dropped and match
    # the wrong path.
    (workspace / "my dir").mkdir()
    (workspace / "my dir" / "keep.txt").write_text("hi")
    (workspace / "mydir").mkdir()
    (workspace / "mydir" / "drop.txt").write_text("hi")

    with _mock_git_none():
        files = collect_workspace_files(workspace, exclude=re.compile(r"^mydir/"))
    rel = {str(f.relative_to(workspace)) for f in files}
    assert "mydir/drop.txt" not in rel
    assert "my dir/keep.txt" in rel


@pytest.mark.parametrize("use_git", [True, False], ids=["git-checkout", "unpacked-workspace"])
def test_repository_excludes_keep_runtime_and_allow_explicit_validation_files(workspace, use_git):
    (workspace / "pyproject.toml").write_text(
        '[project]\nname = "test"\n[tool.iris.bundle]\n'
        'include = ["vendor/harbor/src/**/*", "vendor/harbor/tests/**/*.py"]\n'
        'exclude = ["^vendor/harbor/tests(/|$)"]\n'
    )
    runtime_paths = {
        "vendor/harbor/pyproject.toml",
        "vendor/harbor/uv.lock",
        "vendor/harbor/UPSTREAM.toml",
        "vendor/harbor/src/harbor/job.py",
        "vendor/harbor/src/harbor_config/__init__.py",
        "vendor/harbor/src/harbor/cli/template-task/tests/test.sh",
        "vendor/harbor/src/harbor/cli/template-task/instruction.md",
        "lib/rigging/src/rigging/__init__.py",
        "lib/finestore/src/finestore/__init__.py",
    }
    test_path = "vendor/harbor/tests/unit/test_job.py"
    for relative in runtime_paths | {test_path}:
        path = workspace / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative)
    if use_git:
        subprocess.run(["git", "init", "--quiet", str(workspace)], check=True)
        subprocess.run(["git", "-C", str(workspace), "add", "."], check=True)

    with zipfile.ZipFile(io.BytesIO(create_workspace_zip(workspace))) as archive:
        names = set(archive.namelist())
        assert runtime_paths <= names
        assert test_path not in names
    with zipfile.ZipFile(
        io.BytesIO(
            create_workspace_zip(
                workspace,
                extra_includes=["vendor/harbor/tests/**/*.py", "**/*.pyc"],
            )
        )
    ) as archive:
        names = set(archive.namelist())
        assert runtime_paths <= names
        assert test_path in names
        assert not any(name.endswith(".pyc") for name in names)
    with zipfile.ZipFile(
        io.BytesIO(
            create_workspace_zip(
                workspace,
                extra_includes=["vendor/harbor/tests/**/*.py"],
                exclude=re.compile("test_job[.]py$"),
            )
        )
    ) as archive:
        assert test_path not in archive.namelist()


def test_zip_rejects_oversized_bundles(workspace):
    large_file = workspace / "large_file.bin"
    large_file.write_bytes(os.urandom(MAX_BUNDLE_SIZE_BYTES + 1024 * 1024))

    with _mock_git_none():
        with pytest.raises(ValueError, match=r"Bundle size .* exceeds maximum"):
            create_workspace_zip(workspace)
