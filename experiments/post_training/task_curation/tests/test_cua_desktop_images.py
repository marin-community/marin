# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import subprocess
from dataclasses import replace
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from experiments.post_training.task_curation.environment import FRAGMENT_INSTRUCTIONS, dockerfile_instructions
from experiments.post_training.task_curation.images import __main__ as images
from experiments.post_training.task_curation.images import build
from experiments.post_training.task_curation.images.cua_desktop import recipes
from experiments.post_training.task_curation.tests.image_builds import install_fake_build_tools


def test_desktop_recipes_are_distinct_registered_leaf_images_with_full_as_superset():
    office, full = recipes.CUA_DESKTOP_OFFICE, recipes.CUA_DESKTOP_FULL
    assert images.IMAGE_RECIPES["cua-desktop-office"] is office
    assert images.IMAGE_RECIPES["cua-desktop-full"] is full
    assert office.base_image == full.base_image == recipes.BASE_IMAGE
    assert office.image is None and full.image is None
    assert office.wheelhouse == full.wheelhouse == "/opt/cua-wheelhouse"
    assert office.dockerfile != full.dockerfile
    assert set(office.requirements) < set(full.requirements)
    assert set(office.apt) < set(full.apt)
    for environment in (office, full):
        assert set(dockerfile_instructions(environment.dockerfile.read_text())) <= FRAGMENT_INSTRUCTIONS
        for source in environment.context_files.values():
            assert source.is_file()


def test_desktop_helper_scripts_parse_as_bash_and_are_executable():
    for guest_path, source in recipes.CONTEXT_FILES.items():
        assert guest_path.startswith("/usr/local/bin/")
        assert source.stat().st_mode & 0o111
        subprocess.run(["bash", "-n", str(source)], check=True)


def test_desktop_recipe_context_files_enter_the_build_context_with_modes(tmp_path, monkeypatch):
    install_fake_build_tools(tmp_path, monkeypatch)
    context = tmp_path / "context"

    build.write_context(recipes.CUA_DESKTOP_OFFICE, context)

    dockerfile = (context / "Dockerfile").read_text()
    assert f"FROM {recipes.BASE_IMAGE}" in dockerfile
    assert "COPY files/ /" in dockerfile
    assert 'ENV DISPLAY=":0"' in dockerfile
    assert 'ENV LIBGL_ALWAYS_SOFTWARE="1"' in dockerfile
    assert 'ENV PIP_NO_INDEX="1"' in dockerfile
    assert 'ENV PIP_FIND_LINKS="/opt/cua-wheelhouse"' in dockerfile
    assert "uv==0.13.5" in dockerfile
    assert "/opt/cua-wheelhouse" in dockerfile
    assert "env -u PIP_NO_INDEX -u PIP_FIND_LINKS python3 -m pip wheel" in dockerfile
    for guest_path, source in recipes.CONTEXT_FILES.items():
        staged = context / "files" / guest_path.removeprefix("/")
        assert staged.read_bytes() == source.read_bytes()
        assert staged.stat().st_mode & 0o111
    assert build.BASE_IMAGE not in dockerfile


def test_full_recipe_build_context_applies_the_vscode_fragment_after_the_office_base(tmp_path, monkeypatch):
    install_fake_build_tools(tmp_path, monkeypatch)
    context = tmp_path / "context"

    build.write_context(recipes.CUA_DESKTOP_FULL, context)

    dockerfile = (context / "Dockerfile").read_text()
    office = build.dockerfile(recipes.CUA_DESKTOP_OFFICE)
    assert dockerfile != office
    assert "update.code.visualstudio.com/1.151.1/linux-deb-x64/stable" in dockerfile
    assert "a640c30d7111d6d0bddf9e8aa3ebec9a9a541a43d2299453eb75ad77123f7d93" in dockerfile
    assert "/opt/officerl_rules" in dockerfile


def test_desktop_recipe_identity_tracks_context_files_base_image_and_wheelhouse():
    office = recipes.CUA_DESKTOP_OFFICE
    original = build.environment_identity(office)
    changed_script = dict(office.context_files)
    changed_script["/usr/local/bin/cua-launch"] = Path(__file__)
    assert build.environment_identity(replace(office, context_files=changed_script)) != original
    assert build.environment_identity(replace(office, wheelhouse=None)) != original
    other_base = recipes.BASE_IMAGE.replace("3.12.13-bookworm", "3.12.12-bookworm")
    assert build.environment_identity(replace(office, base_image=other_base)) != original


def test_validate_recipe_image_runs_size_smoke_and_session_gates(monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        stdout = "1024\n" if command[:3] == ["docker", "image", "inspect"] else ""
        return CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(recipes.subprocess, "run", fake_run)

    recipes.validate_recipe_image("cua-desktop-office", "local:office")
    recipes.validate_recipe_image("cua-desktop-full", "local:full")

    assert calls[0][:3] == ["docker", "image", "inspect"]
    assert calls[0][-1] == "local:office"
    import_command = calls[1]
    assert import_command[:4] == ["docker", "run", "--rm", "local:office"]
    assert "openpyxl" in import_command[-1] and "fitz" in import_command[-1]
    assert calls[2] == ["docker", "run", "--rm", "local:office", "cua-desktop-session", "start"]
    full_imports = calls[4][-1]
    assert "gimpformats" in full_imports and "cv2" in full_imports and "requests" in full_imports
    assert calls[5] == ["docker", "run", "--rm", "local:full", "cua-desktop-session", "start"]


def test_validate_recipe_image_fails_the_size_gate_before_any_smoke_run(monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return CompletedProcess(command, 0, stdout=str(recipes.CUA_DESKTOP_OFFICE_SIZE_LIMIT_BYTES + 1), stderr="")

    monkeypatch.setattr(recipes.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="size gate"):
        recipes.validate_recipe_image("cua-desktop-office", "local:office")
    assert len(calls) == 1
