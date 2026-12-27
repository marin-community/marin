# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral contracts for Marin-owned package releases."""

import hashlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from scripts.ci.package_release import (
    LINUX_TARGETS,
    MAC_TARGETS,
    PACKAGES,
    PYTHON_LIBS_FAMILY,
    ArtifactExpectation,
    BuildOperation,
    NativeBuild,
    PublishedArtifact,
    artifact_manifest,
    cargo_compatible_version,
    latest_native_release_versions,
    latest_supported_version,
    lock_changed_outside,
    lock_paths_recording,
    next_development_version,
    packages_for_changes,
    python_compatible_version,
    reconcile_published_artifacts,
    release_plan,
    requirement_paths_for_packages,
    update_native_requirement,
    validate_targeted_lock_change,
)
from scripts.python_libs_package import _rewrite_sibling_pins

RELEASE_WORKFLOW = Path(".github/workflows/marin-release-libs-wheels.yaml")
EXTERNAL_UPDATE_WORKFLOW = Path(".github/workflows/ops-external-dependencies.yaml")
NATIVE_UPDATE_WORKFLOW = Path(".github/workflows/ops-native-package-dependencies.yaml")

PLATFORM_WHEEL_TAGS = (
    "cp312-cp312-manylinux_2_28_x86_64.whl",
    "cp312-cp312-manylinux_2_28_aarch64.whl",
    "cp312-cp312-macosx_11_0_x86_64.whl",
    "cp312-cp312-macosx_11_0_arm64.whl",
)

# maturin builds one wheel per Rust target on the leg that owns that platform.
WHEELS_PER_LEG = {BuildOperation.LINUX: len(LINUX_TARGETS), BuildOperation.MACOS: len(MAC_TARGETS)}


def _project_name(directory: Path) -> str:
    return tomllib.loads((directory / "pyproject.toml").read_text())["project"]["name"]


def _artifact_names(package: str, version: str) -> list[str]:
    """Name the artifact set the build legs upload for a complete `package` release.

    Filenames are spelled out from the wheel naming spec rather than borrowed from
    the release script, so `artifact_manifest` still has to recover the distribution
    and the artifact kind from each name on its own.
    """
    names = []
    for distribution, expectation in PACKAGES[package].artifacts.items():
        stem = f"{distribution.replace('-', '_')}-{version}"
        if expectation.pure_python:
            assert expectation.wheels == 1, "a pure-Python distribution has exactly one py3-none-any wheel"
            names.append(f"{stem}-py3-none-any.whl")
        else:
            assert expectation.wheels <= len(PLATFORM_WHEEL_TAGS), "add a platform tag for the new build leg"
            names.extend(f"{stem}-{tag}" for tag in PLATFORM_WHEEL_TAGS[: expectation.wheels])
        assert expectation.sdists == 1, "an sdist filename is fully determined, so a distribution has one"
        names.append(f"{stem}.tar.gz")
    return names


def _write_artifacts(root: Path, package: str, version: str) -> list[Path]:
    paths = []
    for index, name in enumerate(_artifact_names(package, version)):
        path = root / name
        path.write_bytes(f"artifact-{index}".encode())
        paths.append(path)
    return paths


def _workflow(path: Path) -> dict:
    data = yaml.safe_load(path.read_text())
    assert isinstance(data, dict)
    return data


def _triggers(workflow: dict) -> dict:
    # PyYAML 1.1 parses the unquoted workflow key `on` as True.
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict)
    return triggers


def test_next_development_version_is_retry_stable_and_above_stable() -> None:
    first = next_development_version("0.1.3", "0.1.4", 30194118926)
    retry = next_development_version("0.1.3", first, 30194118926)
    later = next_development_version("0.1.3", "0.1.4", 30194120716)

    assert first == retry == "0.1.5.dev30194118926"
    assert later == "0.1.5.dev30194120716"


def test_development_version_is_compatible_with_cargo_build_manifests() -> None:
    assert cargo_compatible_version("0.1.4.dev30194118926") == "0.1.4-dev.30194118926"
    assert cargo_compatible_version("0.1.4") == "0.1.4"
    assert cargo_compatible_version("0.1.4+abc12345") == "0.1.4+abc12345"
    assert python_compatible_version("0.1.4+abc12345") == "0.1.4+abc12345"


def test_latest_supported_version_includes_development_and_ignores_unsupported_releases() -> None:
    versions = ["0.1.3", "0.1.4.dev30194118926", "0.1.2", "0.2.0rc1"]

    assert latest_supported_version(versions) == "0.1.4.dev30194118926"


def test_next_development_version_advances_past_legacy_timestamp_serial() -> None:
    version = next_development_version("0.2.11", "0.2.12.dev202607250802", 30220111744)

    assert version == "0.2.13.dev30220111744"


def test_change_detection_maps_shared_and_owned_sources() -> None:
    assert packages_for_changes(["lib/iris/rust/src/lib.rs"]) == ["iris"]
    assert packages_for_changes(["lib/dupekit/src/dupekit/__init__.py"]) == ["dupekit"]
    assert packages_for_changes(["lib/finelog/config/marin.yaml"]) == ["finelog"]
    assert packages_for_changes(["lib/finelog/src/finelog/client/log_client.py"]) == ["finelog"]
    assert packages_for_changes(["rust/Cargo.lock"]) == ["dupekit", "finelog", "iris"]
    assert packages_for_changes(["scripts/python_libs_package.py"]) == ["python-libs"]
    assert packages_for_changes(["lib/iris/hatch_build.py"]) == ["python-libs"]
    assert packages_for_changes(["lib/finestore/src/finestore/eval.py"]) == ["python-libs"]
    assert packages_for_changes(["lib/shellbox/src/shellbox/machine.py"]) == ["python-libs"]
    assert packages_for_changes(["lib/verifyit/README.md"]) == ["python-libs"]
    assert packages_for_changes(["scripts/ci/package_release.py"]) == [
        "dupekit",
        "finelog",
        "iris",
        "python-libs",
    ]


def test_pull_request_plan_uses_one_declarative_build_matrix() -> None:
    plan = release_plan(
        event_name="pull_request",
        ref="refs/pull/1/merge",
        input_mode="manual",
        input_package="all",
        input_version="",
        revision="abcdef123456",
        serial=42,
        changed_paths=["scripts/ci/package_release.py"],
        repo_root=Path.cwd(),
    )

    assert plan.packages == ("dupekit", "finelog", "iris", "python-libs")
    expected_builds = {
        ("dupekit", "ubuntu-latest", "linux"),
        ("dupekit", "macos-15", "macos"),
        ("dupekit", "ubuntu-latest", "sdist"),
        ("finelog", "ubuntu-latest", "linux"),
        ("finelog", "macos-15", "macos"),
        ("finelog", "ubuntu-latest", "sdist"),
        ("iris", "ubuntu-latest", "linux"),
        ("iris", "macos-15", "macos"),
        ("iris", "ubuntu-latest", "sdist"),
        ("python-libs", "ubuntu-latest", "python"),
    }
    actual_builds = {(entry["package"], entry["os"], entry["operation"]) for entry in plan.builds}
    assert actual_builds == expected_builds
    assert all(plan.versions[package].version.endswith("+abcdef12") for package in plan.packages)
    assert plan.versions["iris"].mode == "manual"
    assert plan.bump


def test_pull_request_plan_with_no_package_changes_skips_build_and_publish(tmp_path: Path) -> None:
    paths = tmp_path / "changed-files"
    paths.write_text("experiments/post_training/mochi_rl.py\n")
    output = tmp_path / "github-output"
    subprocess.run(
        [
            sys.executable,
            "scripts/ci/package_release.py",
            "plan",
            "--event-name",
            "pull_request",
            "--ref",
            "refs/pull/1/merge",
            "--revision",
            "abcdef123456",
            "--serial",
            "42",
            "--changed-files",
            str(paths),
            "--github-output",
            str(output),
        ],
        check=True,
    )
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert json.loads(values["packages"]) == []
    assert json.loads(values["build_matrix"]) == {"include": []}
    assert values["publish"] == "false"


def test_schedule_selects_only_coupled_python_libraries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("scripts.ci.package_release.latest_family_version", lambda package: "0.2.0")

    plan = release_plan(
        event_name="schedule",
        ref="refs/heads/main",
        input_mode="manual",
        input_package="all",
        input_version="",
        revision="abcdef123456",
        serial=30220111744,
        changed_paths=[],
        repo_root=Path.cwd(),
    )

    assert plan.packages == ("python-libs",)
    assert plan.versions["python-libs"].version == "0.2.1.dev30220111744"
    assert plan.builds == ({"package": "python-libs", "os": "ubuntu-latest", "operation": "python"},)
    assert not plan.bump


def test_general_library_tag_selects_one_stable_family() -> None:
    plan = release_plan(
        event_name="push",
        ref="refs/tags/marin-libs-v0.3.0",
        input_mode="manual",
        input_package="all",
        input_version="",
        revision="abcdef123456",
        serial=30220111744,
        changed_paths=[],
        repo_root=Path.cwd(),
    )

    assert plan.packages == ("python-libs",)
    assert plan.versions["python-libs"].version == "0.3.0"
    assert plan.builds == ({"package": "python-libs", "os": "ubuntu-latest", "operation": "python"},)
    assert not plan.bump


def test_dispatch_rejects_one_explicit_version_for_multiple_families() -> None:
    with pytest.raises(ValueError, match="one package family"):
        release_plan(
            event_name="workflow_dispatch",
            ref="refs/heads/main",
            input_mode="development",
            input_package="all",
            input_version="0.3.0",
            revision="abcdef123456",
            serial=30220111744,
            changed_paths=[],
            repo_root=Path.cwd(),
        )


def test_shared_requirement_path_is_emitted_once() -> None:
    assert requirement_paths_for_packages(["finelog", "iris"]) == (Path("lib/iris/pyproject.toml"),)


def _release_files(wheels: int, sdists: int) -> list[str]:
    return ["bdist_wheel"] * wheels + ["sdist"] * sdists


def test_latest_native_releases_skip_partially_published_versions() -> None:
    complete = _release_files(wheels=4, sdists=1)
    published = {
        "marin-dupekit-native": {"0.1.4.dev1": complete},
        "marin-finelog-server": {"0.2.13.dev2": complete, "0.2.14.dev9": _release_files(wheels=1, sdists=0)},
        "marin-iris-native": {"0.1.3": complete, "0.1.4.dev3": complete},
    }

    versions = latest_native_release_versions(published.__getitem__)

    assert dict(versions) == {
        "dupekit": "0.1.4.dev1",
        "finelog": "0.2.13.dev2",
        "iris": "0.1.4.dev3",
    }


def test_update_native_requirement_advances_floor_without_touching_neighbors() -> None:
    before = """\
dependencies = [
    "marin-finelog >= 0.2.10",
    "marin-finelog-server >= 0.2.12.dev202607250802",
    "marin-iris-native >= 0.1.3",
]
"""

    after, changed = update_native_requirement(before, "marin-iris-native", "0.1.4.dev30194118926")

    assert changed
    assert after == before.replace(
        '"marin-iris-native >= 0.1.3"',
        '"marin-iris-native >= 0.1.4.dev30194118926"',
    )


def test_update_native_requirement_never_downgrades_floor() -> None:
    text = 'dependencies = ["marin-iris-native >= 0.1.5.dev40000000000"]\n'

    assert update_native_requirement(text, "marin-iris-native", "0.1.4")[0] == text


def test_shellbox_iris_extra_pins_to_bundle_release() -> None:
    pyproject = Path("lib/shellbox/pyproject.toml").read_text()
    released = tomllib.loads(_rewrite_sibling_pins(pyproject, "0.3.0.dev30194118926"))

    assert released["project"]["optional-dependencies"]["iris"] == ["marin-iris==0.3.0.dev30194118926"]
    assert "marin-rigging==0.3.0.dev30194118926" in released["project"]["dependencies"]


@pytest.mark.parametrize("package", ["iris", "dupekit", "finelog"])
def test_native_release_expectations_track_the_build_legs(package: str) -> None:
    """Native families must expect exactly the distributions and wheels their legs build.

    The distribution names come from the pyprojects maturin and uv build, and the
    wheel counts from the Rust targets each leg compiles. Expect fewer artifacts than
    the legs emit and the extras are published unverified; expect more and the release
    stalls on artifacts nobody builds.
    """
    family = PACKAGES[package]
    build = family.build
    assert isinstance(build, NativeBuild)

    native_wheels = sum(WHEELS_PER_LEG.get(operation, 0) for _, operation in family.build_legs)
    expected = {_project_name(build.native_path): ArtifactExpectation(wheels=native_wheels, sdists=1, pure_python=False)}
    if build.pure_path is not None:
        expected[_project_name(build.pure_path)] = ArtifactExpectation(wheels=1, sdists=1, pure_python=True)

    assert dict(family.artifacts) == expected


@pytest.mark.parametrize("package", ["iris", "dupekit", "finelog", "python-libs"])
def test_artifact_manifest_requires_complete_release_pair(tmp_path: Path, package: str) -> None:
    version = "0.3.0.dev30194118926"
    paths = _write_artifacts(tmp_path, package, version)

    manifest = artifact_manifest(package, version, paths)

    assert set(manifest) == {path.name for path in paths}
    with pytest.raises(ValueError, match="artifact manifest"):
        artifact_manifest(package, version, paths[:-1])


@pytest.mark.parametrize(
    ("package", "distribution"),
    [("python-libs", "marin-core"), ("iris", "marin-iris-native")],
)
def test_artifact_manifest_rejects_a_wheel_built_for_the_wrong_target(
    tmp_path: Path, package: str, distribution: str
) -> None:
    """A pure-Python leg must not ship a platform wheel, nor a native leg a py3-none-any wheel.

    Either one has the right count and uploads cleanly, so the manifest is the only
    place that notices the leg built the wrong thing.
    """
    version = "0.3.0.dev30194118926"
    paths = _write_artifacts(tmp_path, package, version)
    stem = f"{distribution.replace('-', '_')}-{version}"
    pure_python = PACKAGES[package].artifacts[distribution].pure_python
    wrong_tag = PLATFORM_WHEEL_TAGS[0] if pure_python else "py3-none-any.whl"

    wheel = next(path for path in paths if path.name.startswith(f"{stem}-") and path.name.endswith(".whl"))
    paths[paths.index(wheel)] = wheel.rename(wheel.parent / f"{stem}-{wrong_tag}")

    with pytest.raises(ValueError, match="Wrong wheel kind"):
        artifact_manifest(package, version, paths)


def test_reconcile_published_artifacts_accepts_matching_partial_upload(tmp_path: Path) -> None:
    version = "0.1.4.dev30194118926"
    paths = _write_artifacts(tmp_path, "iris", version)
    manifest = artifact_manifest("iris", version, paths)
    published_name = paths[0].name
    published = {
        "marin-iris-native": [
            PublishedArtifact(filename=published_name, sha256=manifest[published_name]),
        ]
    }

    missing = reconcile_published_artifacts("iris", version, manifest, published)

    assert missing == set(manifest) - {published_name}


@pytest.mark.parametrize(
    "published",
    [
        {"marin-iris-native": [PublishedArtifact(filename="unexpected.whl", sha256="0" * 64)]},
        {
            "marin-iris-native": [
                PublishedArtifact(
                    filename="marin_iris_native-0.1.4.dev30194118926-cp312-cp312-manylinux_2_28_x86_64.whl",
                    sha256=hashlib.sha256(b"different").hexdigest(),
                )
            ]
        },
    ],
)
def test_reconcile_published_artifacts_rejects_collision(
    tmp_path: Path, published: dict[str, list[PublishedArtifact]]
) -> None:
    version = "0.1.4.dev30194118926"
    manifest = artifact_manifest("iris", version, _write_artifacts(tmp_path, "iris", version))

    with pytest.raises(ValueError, match="PyPI"):
        reconcile_published_artifacts("iris", version, manifest, published)


def test_validate_targeted_lock_change_rejects_unrelated_package_update() -> None:
    before = """\
version = 1
revision = 3

[[package]]
name = "marin-iris-native"
version = "0.1.3"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "typing-extensions"
version = "4.16.0"
source = { registry = "https://pypi.org/simple" }
"""
    targeted = before.replace('version = "0.1.3"', 'version = "0.1.4.dev30194118926"')
    unrelated = targeted.replace('version = "4.16.0"', 'version = "4.17.0"')

    validate_targeted_lock_change(before, targeted, "marin-iris-native", "0.1.4.dev30194118926")
    with pytest.raises(ValueError, match="typing-extensions"):
        validate_targeted_lock_change(before, unrelated, "marin-iris-native", "0.1.4.dev30194118926")


def test_validate_targeted_lock_change_accepts_newer_uv_lock_revision() -> None:
    before = """\
version = 1
revision = 3

[[package]]
name = "marin-iris-native"
version = "0.1.3"
source = { registry = "https://pypi.org/simple" }
"""
    targeted = before.replace('version = "0.1.3"', 'version = "0.1.4.dev30194118926"')
    newer_uv = targeted.replace("revision = 3", "revision = 5")

    validate_targeted_lock_change(before, newer_uv, "marin-iris-native", "0.1.4.dev30194118926")
    with pytest.raises(ValueError, match="lockfile metadata"):
        validate_targeted_lock_change(
            before, newer_uv.replace("version = 1", "version = 2"), "marin-iris-native", "0.1.4.dev30194118926"
        )


def test_marker_changes_pass_the_lock_guard_and_are_reported() -> None:
    # uv 0.13.9 factors shared terms out of the markers that uv 0.13.8 and earlier wrote.
    expanded = (
        "(python_full_version < '3.13' and sys_platform == 'linux') or "
        "(python_full_version < '3.13' and sys_platform == 'darwin')"
    )
    factored = "python_full_version < '3.13' and (sys_platform == 'darwin' or sys_platform == 'linux')"
    lock = """\
version = 1
revision = 3
resolution-markers = ["{marker}"]

[[package]]
name = "jax"
version = "0.8.0"
source = {{ registry = "https://pypi.org/simple" }}
dependencies = [{{ name = "jaxlib", marker = "{marker}" }}]

[[package]]
name = "marin-iris-native"
version = "{native}"
source = {{ registry = "https://pypi.org/simple" }}
"""
    before = lock.format(marker=expanded, native="0.1.3")
    target = "0.1.4.dev30194118926"
    bumped = lock.format(marker=expanded, native=target)
    respelled = lock.format(marker=factored, native=target)

    validate_targeted_lock_change(before, respelled, "marin-iris-native", target)
    assert lock_changed_outside(before, respelled, ("marin-iris-native",))
    assert not lock_changed_outside(before, bumped, ("marin-iris-native",))


def test_lock_paths_include_vendored_locks_that_install_the_owner_locally(tmp_path: Path) -> None:
    lock = """\
version = 1

[[package]]
name = "marin-iris"
version = "0.2.0"
source = {{ {source} }}
"""
    for project, source in {
        "skyrl": 'editable = "../../lib/iris"',
        "harbor": 'registry = "https://pypi.org/simple"',
    }.items():
        (tmp_path / "vendor" / project).mkdir(parents=True)
        (tmp_path / "vendor" / project / "uv.lock").write_text(lock.format(source=source))

    assert lock_paths_recording(tmp_path, "marin-iris") == [tmp_path / "uv.lock", tmp_path / "vendor/skyrl/uv.lock"]
    assert lock_paths_recording(tmp_path, "marin-dupekit") == [tmp_path / "uv.lock"]


def test_vendored_lock_may_record_the_floor_without_the_distribution() -> None:
    lock = """\
version = 1
revision = 3

[[package]]
name = "marin-iris"
version = "0.2.0"
source = {{ editable = "../../lib/iris" }}

[package.metadata]
requires-dist = [{{ name = "marin-finelog-server", marker = "extra == 'controller'", specifier = "{floor}" }}]
"""
    before = lock.format(floor=">=0.2.67")
    after = lock.format(floor=">=0.2.87")
    root_before = f'{before}\n[[package]]\nname = "marin-finelog-server"\nversion = "0.2.67"\n'

    validate_targeted_lock_change(before, after, "marin-finelog-server", "0.2.87", allowed_packages=("marin-iris",))
    with pytest.raises(ValueError, match="Expected marin-finelog-server"):
        validate_targeted_lock_change(
            root_before, after, "marin-finelog-server", "0.2.87", allowed_packages=("marin-iris",)
        )


def test_release_workflow_publishes_only_trusted_package_releases() -> None:
    workflow = _workflow(RELEASE_WORKFLOW)
    triggers = _triggers(workflow)
    push = triggers["push"]

    assert push["branches"] == ["main"]
    assert "schedule" in triggers
    assert "uv.lock" not in push["paths"]
    assert "pyproject.toml" not in push["paths"]
    python_sources = set(PACKAGES[PYTHON_LIBS_FAMILY].source_patterns)
    assert python_sources <= set(push["paths"])
    assert python_sources <= set(triggers["pull_request"]["paths"])
    assert "shellbox-v*" not in push["tags"]

    publish = workflow["jobs"]["publish"]
    assert publish["permissions"] == {"contents": "read", "id-token": "write"}
    assert "github.repository == 'marin-community/marin'" in publish["if"]
    assert "needs.plan.outputs.packages" in str(publish["strategy"])
    assert "needs.plan.outputs.build_matrix" in str(workflow["jobs"]["build"]["strategy"])


def test_native_version_updates_run_from_main_after_trusted_releases() -> None:
    release_workflow = _workflow(RELEASE_WORKFLOW)
    workflow = _workflow(NATIVE_UPDATE_WORKFLOW)

    assert "bump" not in release_workflow["jobs"]
    assert workflow["permissions"] == {"contents": "read"}
    assert "workflow_run.event != 'pull_request'" in workflow["jobs"]["update"]["if"]


@pytest.mark.parametrize("workflow_path", [EXTERNAL_UPDATE_WORKFLOW, NATIVE_UPDATE_WORKFLOW])
def test_dependency_update_workflows_share_scoped_app_pr_lifecycle(workflow_path: Path) -> None:
    workflow = _workflow(workflow_path)
    job = workflow["jobs"]["update"]

    assert job["environment"] == "external-runtime-updater"
    steps = workflow["jobs"]["update"]["steps"]
    token_step = next(step for step in steps if step.get("id") == "app-token")
    assert token_step["uses"] == "actions/create-github-app-token@v3"
    assert token_step["with"] == {
        "client-id": "${{ vars.DEPENDENCY_UPDATER_CLIENT_ID }}",
        "private-key": "${{ secrets.DEPENDENCY_UPDATER_PRIVATE_KEY }}",
        "repositories": "${{ github.event.repository.name }}",
    }
    pr_step = next(step for step in steps if step.get("name") == "Open or update pull request")
    assert pr_step["env"]["GH_TOKEN"] == "${{ steps.app-token.outputs.token }}"
    updater_commands = [step["run"] for step in steps if "scripts.ci.dependency_update" in step.get("run", "")]
    assert updater_commands
    assert all("python -m scripts.ci.dependency_update" in command for command in updater_commands)
