# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import ast
import json
import re
import shutil
import subprocess
import sys
from importlib import import_module
from pathlib import Path

from pydantic import ValidationError

from experiments import post_training
from experiments.post_training import task_sets
from experiments.post_training.rl_presets import ModelPresets
from experiments.post_training.task_curation import selection
from experiments.post_training.task_sets import TASK_SETS_DIRECTORY, read_lock

POST_TRAINING = TASK_SETS_DIRECTORY.parent
REPO = POST_TRAINING.parents[1]
VERSION_ONLY_LOCKS = {
    "v2-mix-026": "Absent from rl-data/task-selection on 2026-12-09. The loop-judge defaults fail on main too.",
}
# Recipes on main that predate this standard, each with the change that moves it into task_sets.
PENDING_RECIPES = {
    "experiments/post_training/task_curation/recipes/big-mochi.json": "#13199 locks it as big-mochi",
    "experiments/post_training/task_curation/recipes/mochi-loop-judge-105-mix-v2.json": (
        "#13041 moves recipes into task_sets; this five-family selection has no lock yet"
    ),
}
# The adopted builds were checked for overlap on 2026-12-09.
UNPINNED_HELD_OUT = {"snowball-100k@2026.11.25.1": "eval-lite@2026.11.25.1"}
BUILDER_MODULES = {
    POST_TRAINING / "rl_compose.py",
    POST_TRAINING / "rl_measurements.py",
    POST_TRAINING / "task_curation/selection.py",
    POST_TRAINING / "task_curation/task_health.py",
}
BUILDERS = re.compile(
    r"\b(?:SELECTION_PREFIX|SELECTION_ROOT|SelectionConfig|SelectionRecipe|EvalLiteRecipe)\b"
    r"|\b(?:task_selection_step|eval_lite_step|_publish_selection)\s*\("
    r"|\bselection\s*\.\s*prepare\b"
    r"|rl-data/task-selection"
)


def _uses_selection_builder(source: str) -> bool:
    if BUILDERS.search(source):
        return True
    if "prepare" not in source or "selection" not in source:
        return False
    nodes = list(ast.walk(ast.parse(source)))
    modules = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            modules.update(
                alias.asname for alias in node.names if alias.name.endswith(".task_curation.selection") and alias.asname
            )
        elif isinstance(node, ast.ImportFrom):
            owner = node.module or ""
            if owner.endswith("task_curation") or (node.level and not owner):
                modules.update(alias.asname or alias.name for alias in node.names if alias.name == "selection")
            if owner.endswith("selection") and any(alias.name == "prepare" for alias in node.names):
                return True
    return any(
        isinstance(node, ast.Attribute)
        and node.attr == "prepare"
        and isinstance(node.value, ast.Name)
        and node.value.id in modules
        for node in nodes
    )


def _declares_recipe(path: Path) -> bool:
    document = json.loads(path.read_bytes())
    if not isinstance(document, dict):
        return False
    payload = {"name": path.stem, "version": "2026.12.08.1", **document}
    kind = payload.pop("kind", None)
    if kind == "harbor_cohort":
        return isinstance(document.get("packages"), list)
    if kind not in (None, "selection", "eval_lite"):
        return False
    payload.pop("held_out_sets", None)
    for recipe in (selection.SelectionRecipe, selection.EvalLiteRecipe):
        try:
            recipe.model_validate(payload)
        except ValidationError:
            continue
        return True
    return False


def test_rl_task_sets_have_one_definition_and_build_route():
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "experiments", "lib"], cwd=REPO)
    for entry in tracked.decode().split("\0"):
        if not entry:
            continue
        path = REPO / entry
        if not path.is_file() or path.is_relative_to(TASK_SETS_DIRECTORY):
            continue
        if {"tests", "rl_tests"} & set(path.relative_to(REPO).parts) or path.name.startswith("test_"):
            continue
        if path.suffix == ".py" and path not in BUILDER_MODULES:
            assert not _uses_selection_builder(path.read_text()), entry
        if path.suffix == ".json" and path.is_relative_to(REPO / "experiments"):
            assert _declares_recipe(path) == (entry in PENDING_RECIPES), entry
    assert all((REPO / entry).is_file() for entry in PENDING_RECIPES)


def test_rl_task_set_definitions_match_locks_and_default_development_panel():
    version_only = {
        path.name.removesuffix(".lock.json")
        for path in TASK_SETS_DIRECTORY.glob("*.lock.json")
        if read_lock(path.name.removesuffix(".lock.json")).definition_sha256 is None
    }
    assert version_only == VERSION_ONLY_LOCKS.keys()
    default_definition = TASK_SETS_DIRECTORY / "snowball-100k.json"
    heldout = json.loads(default_definition.read_text())["heldout"]
    default_version = read_lock(default_definition.stem).version
    panel_path = f"/{selection.SELECTION_PREFIX}/{default_definition.stem}/{default_version}/full_validation.parquet"
    for path in TASK_SETS_DIRECTORY.glob("*.json"):
        if path.name.endswith(".lock.json"):
            continue
        definition = json.loads(path.read_text())
        if definition.get("kind") == "selection":
            assert definition["heldout"] == heldout or any(
                row["uri"].endswith(panel_path)
                and row["version"] == default_version
                and row["format"] != selection.PanelFormat.TASK_DIGEST
                for row in definition.get("exclusions", ())
            ), path.name


def test_preset_launch_values_follow_the_lock_checkout(tmp_path, monkeypatch):
    original_directory = TASK_SETS_DIRECTORY
    directory = tmp_path / "task_sets"
    shutil.copytree(original_directory, directory, ignore=shutil.ignore_patterns("__pycache__", "*.py"))
    for path in directory.glob("*.lock.json"):
        document = json.loads(path.read_text())
        original = document["version"]
        document["version"] = "2099.01.01.2" if original == "2099.01.01.1" else "2099.01.01.1"
        path.write_text(json.dumps(document))
    monkeypatch.setattr(task_sets, "TASK_SETS_DIRECTORY", directory)
    checked = set()
    used_exceptions = set()
    for path in POST_TRAINING.glob("*.py"):
        if "ModelPresets(" not in path.read_text():
            continue
        module_name = f"{post_training.__name__}.{path.stem}"
        with monkeypatch.context() as imports:
            # Import publishes the module in both places. Save their original state for teardown.
            imports.setitem(sys.modules, module_name, None)
            imports.setattr(post_training, path.stem, None, raising=False)
            del sys.modules[module_name]
            module = import_module(module_name)
        for table in (value for value in vars(module).values() if isinstance(value, ModelPresets)):
            for preset in table.presets:
                for reference in (preset.tasks, preset.held_out_tasks):
                    if reference is not None:
                        name = reference.partition("@")[0]
                        assert reference == f"{name}@{read_lock(name).version}", (preset.name, reference)
                        checked.add(name)
                if preset.tasks and preset.held_out_tasks:
                    name = preset.tasks.partition("@")[0]
                    training = read_lock(name, directory=original_directory)
                    if training.definition_sha256 is not None:
                        held_out_name = preset.held_out_tasks.partition("@")[0]
                        evaluation = read_lock(held_out_name, directory=original_directory)
                        if training.held_out:
                            assert training.held_out.get(held_out_name) == evaluation.version, (
                                preset.name,
                                name,
                                held_out_name,
                            )
                        else:
                            source = f"{name}@{training.version}"
                            assert UNPINNED_HELD_OUT.get(source) == f"{held_out_name}@{evaluation.version}"
                            used_exceptions.add(source)
    assert used_exceptions == UNPINNED_HELD_OUT.keys()
    assert {"snowball-100k", "eval-lite"} <= checked
    assert VERSION_ONLY_LOCKS.keys() <= checked
