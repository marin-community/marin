# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the import-driven test selector (infra/ci/select_tests.py)."""

import os
import re
import shutil
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from infra.ci import run_tests
from infra.ci.select_tests import (
    EXTERNAL_TEST_INPUTS,
    SCOPES,
    UV_PACKAGE,
    MatrixLeg,
    SelectionResult,
    classify,
    matrix_leg,
    select_all_tests,
    select_changed_tests,
    select_local_tests,
    shard_files,
)

GITHUB_FILE = re.compile(r"\.github/[\w./-]+\.yaml")


def select_matrix(changed_files: list[str], repo_root: Path) -> list[MatrixLeg]:
    """Return the selector's diff-driven matrix without invoking git."""
    return select_changed_tests(changed_files, repo_root).matrix


def write(repo_root: Path, relative: str, body: str = "") -> Path:
    path = repo_root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body))
    return path


def leg_paths(matrix: list[MatrixLeg], scope: str) -> list[str]:
    leg = next(entry for entry in matrix if entry.package == UV_PACKAGE[scope])
    return leg.test_paths.split()


def scopes_in(matrix: list[MatrixLeg]) -> set[str]:
    packages = {entry.package for entry in matrix}
    return {scope for scope in SCOPES if UV_PACKAGE[scope] in packages}


def _workspace(repo_root: Path) -> None:
    """A workspace exercising each edge the selector has to walk."""
    write(repo_root, "lib/rigging/src/rigging/__init__.py")
    write(repo_root, "lib/rigging/src/rigging/timing.py", "TIMEOUT = 1\n")
    write(repo_root, "lib/rigging/src/rigging/other.py", "OTHER = 2\n")
    write(repo_root, "lib/rigging/tests/test_timing.py", "from rigging import timing\n")
    write(repo_root, "lib/rigging/tests/test_other.py", "import rigging.other\n")

    # iris.controller depends on rigging.timing, so a rigging change reaches iris tests.
    write(repo_root, "lib/iris/src/iris/__init__.py")
    write(repo_root, "lib/iris/src/iris/controller.py", "import rigging.timing\n")
    write(repo_root, "lib/iris/tests/test_controller.py", "from iris import controller\n")

    # zephyr.writers imports rigging lazily; a rigging change must not select it.
    write(repo_root, "lib/zephyr/src/zephyr/__init__.py")
    write(
        repo_root,
        "lib/zephyr/src/zephyr/writers.py",
        """\
        def write():
            from rigging import timing  # lazy import
        """,
    )
    write(repo_root, "lib/zephyr/tests/test_writers.py", "from zephyr import writers\n")


def test_top_level_import_reaches_transitive_dependents(tmp_path: Path) -> None:
    _workspace(tmp_path)

    matrix = select_matrix(["lib/rigging/src/rigging/timing.py"], tmp_path)

    assert leg_paths(matrix, "rigging") == ["lib/rigging/tests/test_timing.py"]
    assert leg_paths(matrix, "iris") == ["lib/iris/tests/test_controller.py"]
    assert "zephyr" not in scopes_in(matrix), "a lazy import must not propagate"


def test_taskforge_source_change_selects_external_importers_and_its_dedicated_suite(tmp_path: Path) -> None:
    write(tmp_path, "lib/taskforge/src/taskforge/__init__.py")
    write(tmp_path, "lib/taskforge/src/taskforge/events.py", "class Event: pass\n")
    write(tmp_path, "lib/iris/src/iris/__init__.py")
    write(tmp_path, "lib/iris/src/iris/driver.py", "from taskforge.events import Event\n")
    write(tmp_path, "lib/iris/tests/test_driver.py", "from iris import driver\n")

    selection = select_changed_tests(["lib/taskforge/src/taskforge/events.py"], tmp_path)

    assert leg_paths(selection.matrix, "iris") == ["lib/iris/tests/test_driver.py"]
    assert "taskforge-unit" in selection.suites


@pytest.mark.parametrize("select_tests", [select_changed_tests, select_local_tests])
def test_taskforge_source_change_runs_affected_taskforge_tests_locally_and_in_ci(
    tmp_path: Path, select_tests: Callable[..., SelectionResult]
) -> None:
    write(tmp_path, "lib/taskforge/src/taskforge/__init__.py")
    write(tmp_path, "lib/taskforge/src/taskforge/events.py", "class Event: pass\n")
    write(tmp_path, "lib/taskforge/tests/test_events.py", "from taskforge.events import Event\n")
    selection = select_tests(["lib/taskforge/src/taskforge/events.py"], tmp_path)
    assert leg_paths(selection.matrix, "taskforge") == ["lib/taskforge/tests/test_events.py"]


def test_selection_is_empty_when_nothing_depends_on_the_change(tmp_path: Path) -> None:
    _workspace(tmp_path)
    write(tmp_path, "lib/rigging/src/rigging/unused.py", "X = 1\n")

    assert select_matrix(["lib/rigging/src/rigging/unused.py"], tmp_path) == []
    assert select_matrix([], tmp_path) == []


def test_package_init_reexport_ties_importers_to_every_submodule(tmp_path: Path) -> None:
    """`import haliax` runs haliax/__init__.py, so a re-exported submodule reaches its importers."""
    write(tmp_path, "lib/haliax/src/haliax/__init__.py", "from haliax.core import dot\n")
    write(tmp_path, "lib/haliax/src/haliax/core.py", "def dot():\n    pass\n")
    write(tmp_path, "lib/haliax/tests/test_axis.py", "import haliax\n")

    matrix = select_matrix(["lib/haliax/src/haliax/core.py"], tmp_path)

    assert leg_paths(matrix, "haliax") == ["lib/haliax/tests/test_axis.py"]


def test_submodule_import_does_not_select_unrelated_siblings(tmp_path: Path) -> None:
    """With a docstring-only __init__, sibling modules stay independent."""
    write(tmp_path, "lib/iris/src/iris/__init__.py", '"""iris."""\n')
    write(tmp_path, "lib/iris/src/iris/scheduler.py", "SCHED = 1\n")
    write(tmp_path, "lib/iris/src/iris/worker.py", "WORKER = 2\n")
    write(tmp_path, "lib/iris/tests/test_scheduler.py", "from iris.scheduler import SCHED\n")
    write(tmp_path, "lib/iris/tests/test_worker.py", "from iris.worker import WORKER\n")

    matrix = select_matrix(["lib/iris/src/iris/scheduler.py"], tmp_path)

    assert leg_paths(matrix, "iris") == ["lib/iris/tests/test_scheduler.py"]


def test_experiments_changes_select_dependent_marin_tests(tmp_path: Path) -> None:
    write(tmp_path, "experiments/__init__.py")
    write(tmp_path, "experiments/tokenizer_sweep.py", "def sweep():\n    pass\n")
    write(tmp_path, "tests/test_tokenizer_sweep.py", "from experiments.tokenizer_sweep import sweep\n")
    write(tmp_path, "tests/test_unrelated.py", "def test_x():\n    pass\n")

    matrix = select_matrix(["experiments/tokenizer_sweep.py"], tmp_path)

    assert leg_paths(matrix, "marin") == ["tests/test_tokenizer_sweep.py"]


@pytest.mark.parametrize("select_tests", [select_changed_tests, select_local_tests])
@pytest.mark.parametrize(
    "changed_file,expected",
    [
        (path, ["experiments/moe/test_optimizer.py"])
        for path in (
            "experiments/moe/test_optimizer.py",
            "experiments/moe/optimizer.py",
            "lib/levanter/src/levanter/optim.py",
        )
    ]
    + [
        (
            path,
            [
                "experiments/post_training/rl_tests/test_rl.py",
                "experiments/post_training/rl_tests/test_rl_gate.py",
                "tests/rl/test_skyrl.py",
            ],
        )
        for path in ("vendor/skyrl/cloud/iris/launch_config.py",)
    ]
    + [
        (
            "vendor/skyrl/marinskyrl/checkpoint_paths.py",
            ["experiments/post_training/rl_tests/test_rl.py", "tests/rl/test_skyrl.py"],
        )
    ],
)
def test_experiment_tests_run_for_test_and_dependency_changes(
    tmp_path: Path, select_tests: Callable[[list[str], Path], SelectionResult], changed_file: str, expected: list[str]
) -> None:
    write(tmp_path, "lib/levanter/src/levanter/optim.py", "RATE = 1\n")
    write(tmp_path, "experiments/moe/optimizer.py", "from levanter.optim import RATE\n")
    write(
        tmp_path,
        "experiments/moe/test_optimizer.py",
        "from experiments.moe.optimizer import RATE\n\ndef test_rate():\n    assert RATE == 1\n",
    )
    write(tmp_path, "experiments/moe/test_unrelated.py", "def test_other():\n    assert True\n")
    write(tmp_path, "tests/test_unrelated.py", "def test_other():\n    assert True\n")

    write(tmp_path, "experiments/post_training/rl_tests/test_rl.py", "def test_native_config():\n    pass\n")
    write(
        tmp_path,
        "experiments/post_training/rl_tests/test_rl_gate.py",
        "def test_native_protocol():\n    pass\n",
    )
    write(tmp_path, "tests/rl/test_skyrl.py", "def test_stored_record_boundary():\n    pass\n")
    selection = select_tests([changed_file], tmp_path)

    assert leg_paths(selection.matrix, "marin") == expected


@pytest.mark.parametrize(
    "changed_file",
    [
        "lib/rolloutengine/src/rolloutengine/engine.py",
        "lib/shellbox/src/shellbox/machine.py",
        "lib/taskcompendium/src/taskcompendium/models.py",
    ],
)
def test_standalone_rollout_dependencies_select_marin_and_experiment_consumers(
    tmp_path: Path, changed_file: str
) -> None:
    write(tmp_path, "lib/taskcompendium/src/taskcompendium/models.py", "TASK = 1\n")
    write(tmp_path, "lib/shellbox/src/shellbox/machine.py", "MACHINE = 1\n")
    write(
        tmp_path,
        "lib/rolloutengine/src/rolloutengine/engine.py",
        "from taskcompendium.models import TASK\nfrom shellbox.machine import MACHINE\n",
    )
    write(tmp_path, "lib/marin/src/marin/rollouts/evaluation.py", "from rolloutengine.engine import TASK\n")
    write(tmp_path, "tests/evaluation/test_task_rollouts.py", "from marin.rollouts.evaluation import TASK\n")
    write(tmp_path, "experiments/evaluation/task_driver.py", "from marin.rollouts.evaluation import TASK\n")
    write(
        tmp_path, "experiments/evaluation/test_task_driver.py", "from experiments.evaluation.task_driver import TASK\n"
    )
    write(tmp_path, "tests/test_unrelated.py", "def test_other():\n    assert True\n")

    matrix = select_matrix([changed_file], tmp_path)

    assert leg_paths(matrix, "marin") == [
        "experiments/evaluation/test_task_driver.py",
        "tests/evaluation/test_task_rollouts.py",
    ]


@pytest.mark.parametrize(
    "changed_files, run_all_tests",
    [
        ([], True),
        (["pyproject.toml"], False),
        (["experiments/moe/conftest.py"], False),
    ],
)
def test_full_marin_suite_includes_experiment_tests(
    tmp_path: Path, changed_files: list[str], run_all_tests: bool
) -> None:
    write(tmp_path, "tests/test_root.py", "def test_root():\n    assert True\n")
    write(tmp_path, "experiments/moe/test_optimizer.py", "def test_optimizer():\n    assert True\n")

    selection = select_changed_tests(changed_files, tmp_path, run_all_tests=run_all_tests)

    assert leg_paths(selection.matrix, "marin") == ["experiments/moe/test_optimizer.py", "tests/test_root.py"]


def _experiment_areas(repo_root: Path) -> None:
    write(repo_root, "experiments/moe/test_optimizer.py", "def test_optimizer():\n    assert True\n")
    write(repo_root, "experiments/moe/data/test_loader.py", "def test_loader():\n    assert True\n")
    write(repo_root, "experiments/grug/test_model.py", "def test_model():\n    assert True\n")
    write(
        repo_root,
        "tests/test_moe_configs.py",
        'CONFIG = "experiments/moe/configs/base.yaml"\n\ndef test_config():\n    assert CONFIG\n',
    )
    write(
        repo_root,
        "tests/test_moe_tree.py",
        'from pathlib import Path\n\nROOT = Path("x") / "experiments" / "moe"\n\ndef test_tree():\n    assert ROOT\n',
    )
    write(repo_root, "tests/test_root.py", "def test_root():\n    assert True\n")


@pytest.mark.parametrize(
    "changed_file",
    ["experiments/moe/fixtures/weights.json", "experiments/moe/configs/base.yaml", "experiments/moe/launch.sh"],
)
def test_experiment_asset_selects_its_area_and_tests_that_name_it(tmp_path: Path, changed_file: str) -> None:
    _experiment_areas(tmp_path)

    matrix = select_matrix([changed_file], tmp_path)

    assert leg_paths(matrix, "marin") == [
        "experiments/moe/data/test_loader.py",
        "experiments/moe/test_optimizer.py",
        "tests/test_moe_configs.py",
        "tests/test_moe_tree.py",
    ]


def test_experiment_asset_selects_tests_that_import_its_area(tmp_path: Path) -> None:
    """A test that reaches the asset through an area module is selected by import."""
    write(tmp_path, "experiments/__init__.py")
    write(tmp_path, "experiments/datakit/__init__.py")
    write(tmp_path, "experiments/datakit/manifest.py", 'PATH = "manifest.json"\n')
    write(
        tmp_path,
        "tests/datakit/test_manifest.py",
        "from experiments.datakit import manifest\n\ndef test_manifest():\n    assert manifest.PATH\n",
    )
    write(tmp_path, "tests/test_root.py", "def test_root():\n    assert True\n")

    matrix = select_matrix(["experiments/datakit/manifest.json"], tmp_path)

    assert leg_paths(matrix, "marin") == ["tests/datakit/test_manifest.py"]


def test_experiment_readme_selects_no_tests(tmp_path: Path) -> None:
    _experiment_areas(tmp_path)

    assert select_matrix(["experiments/moe/README.md", "experiments/README.md"], tmp_path) == []


def test_asset_directly_in_experiments_runs_full_marin_suite(tmp_path: Path) -> None:
    _experiment_areas(tmp_path)

    matrix = select_matrix(["experiments/defaults.yaml"], tmp_path)

    assert "tests/test_root.py" in leg_paths(matrix, "marin")
    assert "experiments/grug/test_model.py" in leg_paths(matrix, "marin")


def test_deleted_experiment_source_runs_full_marin_suite(tmp_path: Path) -> None:
    write(tmp_path, "experiments/moe/test_optimizer.py", "from experiments.moe.optimizer import RATE\n")
    write(tmp_path, "tests/test_root.py", "def test_root():\n    assert True\n")

    matrix = select_matrix(["experiments/moe/optimizer.py"], tmp_path)

    assert leg_paths(matrix, "marin") == ["experiments/moe/test_optimizer.py", "tests/test_root.py"]


def test_deleted_experiment_test_is_not_handed_to_pytest(tmp_path: Path) -> None:
    write(tmp_path, "experiments/moe/test_other.py", "def test_other():\n    assert True\n")

    assert select_matrix(["experiments/moe/test_removed.py"], tmp_path) == []


@pytest.mark.parametrize(
    "changed_file",
    ["lib/iris/src/iris/client.py", "lib/ducky/src/ducky/server.py"],
)
def test_iris_and_ducky_changes_select_dependent_ducky_test(tmp_path: Path, changed_file: str) -> None:
    write(tmp_path, "lib/iris/src/iris/__init__.py")
    write(tmp_path, "lib/iris/src/iris/client.py", "class IrisClient: ...\n")
    write(tmp_path, "lib/ducky/src/ducky/__init__.py")
    write(tmp_path, "lib/ducky/src/ducky/server.py", "from iris.client import IrisClient\n")
    write(tmp_path, "lib/ducky/tests/test_server.py", "from ducky.server import IrisClient\n")

    matrix = select_matrix([changed_file], tmp_path)

    assert leg_paths(matrix, "ducky") == ["lib/ducky/tests/test_server.py"]


def test_test_helper_module_propagates_source_changes(tmp_path: Path) -> None:
    """A test reaching source only through a shared helper is still selected."""
    write(tmp_path, "lib/iris/src/iris/__init__.py")
    write(tmp_path, "lib/iris/src/iris/scheduler.py", "SCHED = 1\n")
    write(tmp_path, "lib/iris/tests/support.py", "from iris.scheduler import SCHED\n")
    write(tmp_path, "lib/iris/tests/test_via_helper.py", "from lib.iris.tests.support import SCHED\n")
    write(tmp_path, "lib/iris/tests/test_relative_helper.py", "from .support import SCHED\n")
    write(tmp_path, "lib/iris/tests/test_direct.py", "def test_x():\n    pass\n")

    matrix = select_matrix(["lib/iris/src/iris/scheduler.py"], tmp_path)

    assert leg_paths(matrix, "iris") == [
        "lib/iris/tests/test_relative_helper.py",
        "lib/iris/tests/test_via_helper.py",
    ]


def test_changed_test_module_runs_directly(tmp_path: Path) -> None:
    _workspace(tmp_path)
    write(tmp_path, "lib/iris/tests/test_new.py", "def test_x():\n    pass\n")

    assert select_matrix(["lib/iris/tests/test_new.py"], tmp_path) == [
        matrix_leg("iris", ["lib/iris/tests/test_new.py"])
    ]


def test_deleted_test_module_is_not_handed_to_pytest(tmp_path: Path) -> None:
    """git reports deleted paths; pytest aborts the whole run on a missing path."""
    _workspace(tmp_path)

    assert select_matrix(["lib/iris/tests/test_removed.py"], tmp_path) == []


def test_changed_helper_module_forces_full_scope(tmp_path: Path) -> None:
    """A changed helper under tests/ runs the full scope, even when named test_*.py."""
    write(tmp_path, "lib/iris/tests/test_utils.py", "def helper():\n    pass\n")
    result = classify(
        ["lib/iris/tests/e2e/gang_jax_smoke_workload.py", "lib/iris/tests/test_utils.py"],
        tmp_path,
    )

    assert result.forced == {"iris"}
    assert result.direct_tests == {}


@pytest.mark.parametrize(
    "path", [".github/workflows/ops-codehealth-refinement.yaml", ".github/actions/launch-loom-run/action.yaml"]
)
def test_loom_workflow_change_runs_the_iac_suite(tmp_path: Path, path: str) -> None:
    write(tmp_path, "infra/loom/tests/test_infrastructure.py", "def test_workflow():\n    assert True\n")
    write(tmp_path, "infra/pulumi/tests/test_stack.py", "def test_stack():\n    assert True\n")

    assert scopes_in(select_matrix([path], tmp_path)) == {"iac"}


def test_every_github_file_read_by_loom_tests_selects_the_iac_suite() -> None:
    loom_tests = Path(__file__).resolve().parents[3] / "infra/loom/tests"
    read_paths = {match for test_file in loom_tests.glob("*.py") for match in GITHUB_FILE.findall(test_file.read_text())}

    assert read_paths
    assert read_paths <= EXTERNAL_TEST_INPUTS["iac"]


def test_local_selection_targets_ci_tool_dependents(tmp_path: Path) -> None:
    write(tmp_path, "infra/ci/__init__.py")
    write(tmp_path, "infra/ci/select_tests.py", "def select():\n    pass\n")
    write(tmp_path, "infra/ci/analyze_import_graph.py", "from infra.ci.select_tests import select\n")
    write(tmp_path, "tests/infra/ci/test_analyze_import_graph.py", "from infra.ci.analyze_import_graph import select\n")
    write(tmp_path, "tests/infra/ci/test_select_tests.py", "from infra.ci.select_tests import select\n")

    selection = select_local_tests(
        ["infra/ci/select_tests.py", ".github/workflows/unified-unit.yaml"],
        tmp_path,
    )

    assert selection.reason == "diff-driven"
    assert leg_paths(selection.matrix, "marin") == [
        "tests/infra/ci/test_analyze_import_graph.py",
        "tests/infra/ci/test_select_tests.py",
    ]


def test_skyrl_changes_select_rl_launcher_tests(tmp_path: Path) -> None:
    runner = "experiments/post_training/rl_tests/test_rl.py"
    write(tmp_path, runner, "def test_launch(): pass\n")
    native_changes = (
        "vendor/skyrl/uv.lock",
        "lib/skyrlrecipe/src/skyrlrecipe/recipe.py",
        "vendor/skyrl/skyrl-train/skyrl_train/callbacks/builtin.py",
    )
    for changed in native_changes:
        assert leg_paths(select_matrix([changed], tmp_path), "marin") == [runner]
    matrix = select_matrix([*native_changes, runner], tmp_path)
    paths = [path for leg in matrix if leg.package == UV_PACKAGE["marin"] for path in leg.test_paths.split()]
    assert paths == [runner]


@pytest.mark.parametrize(
    "changed_path,suites",
    [
        (
            "lib/taskcompendium/src/taskcompendium/lowering.py",
            ["harbor-unit", "rolloutengine-unit", "skyrl-wheel", "taskcompendium-unit", "taskforge-unit"],
        ),
        ("lib/rolloutengine/src/rolloutengine/engine.py", ["rolloutengine-unit", "skyrl-wheel", "taskforge-unit"]),
        (
            "lib/shellbox/src/shellbox/machine.py",
            [
                "harbor-unit",
                "rolloutengine-unit",
                "shellbox-unit",
                "skyrl-wheel",
                "taskcompendium-unit",
                "taskforge-unit",
            ],
        ),
        (
            "lib/shellbox/tests/test_docker_machine.py",
            [
                "harbor-unit",
                "rolloutengine-unit",
                "shellbox-unit",
                "skyrl-wheel",
                "taskcompendium-unit",
                "taskforge-unit",
            ],
        ),
        (
            "lib/shellbox/pyproject.toml",
            [
                "harbor-unit",
                "rolloutengine-unit",
                "shellbox-unit",
                "skyrl-wheel",
                "taskcompendium-unit",
                "taskforge-unit",
            ],
        ),
        (
            "lib/verifyit/src/verifyit/grading.py",
            ["harbor-unit", "rolloutengine-unit", "skyrl-wheel", "taskcompendium-unit", "taskforge-unit"],
        ),
        (
            "lib/rigging/src/rigging/message.py",
            [
                "harbor-unit",
                "rolloutengine-unit",
                "skyrl-wheel",
                "taskcompendium-unit",
                "taskforge-unit",
            ],
        ),
        ("vendor/harbor/src/harbor/job.py", ["harbor-unit"]),
        ("vendor/harbor/uv.lock", ["harbor-unit"]),
        ("lib/finestore/src/finestore/table.py", ["harbor-unit", "skyrl-wheel", "taskforge-unit"]),
        ("lib/iris/src/iris/client/client.py", ["iris-e2e-smoke", "skyrl-wheel", "taskforge-unit"]),
        ("lib/taskforge/src/taskforge/llm/glm_client.py", ["taskforge-unit"]),
        ("vendor/skyrl/skyrl-train/skyrl_train/trainer.py", ["skyrl-wheel"]),
        ("vendor/skyrl/uv.lock", ["skyrl-wheel"]),
        ("lib/taskforge/src/taskforge/unimported.py", ["taskforge-unit"]),
    ],
)
def test_execution_dependencies_select_isolated_suites(tmp_path: Path, changed_path: str, suites: list[str]) -> None:
    selection = select_changed_tests([changed_path], tmp_path)

    assert selection.matrix == []
    assert selection.suites == suites

    full_selection = select_changed_tests([], tmp_path, run_all_tests=True)
    assert set(suites) <= set(full_selection.suites)


@pytest.mark.parametrize(
    "path",
    [
        "experiments/post_training/task_curation/calibforge_rebuild.py",
        "experiments/post_training/task_curation/tests/test_calibforge_rebuild.py",
        "experiments/post_training/task_curation/daytona_identity.py",
        "experiments/post_training/task_curation/tests/test_daytona_identity.py",
    ],
)
def test_harbor_curation_changes_select_isolated_runtime(tmp_path: Path, path: str) -> None:
    selection = select_changed_tests([path], tmp_path)

    assert "harbor-unit" in selection.suites


@pytest.mark.parametrize(
    "suite_result, expected_exit", [("success", 0), ("skipped", 0), ("failure", 1), ("cancelled", 1)]
)
@pytest.mark.parametrize("suite", ["shellbox", "skyrl", "harbor"])
def test_required_unit_check_propagates_isolated_suite_result(suite: str, suite_result: str, expected_exit: int) -> None:
    workflow_path = Path(__file__).resolve().parents[3] / ".github/workflows/unified-unit.yaml"
    aggregate = yaml.safe_load(workflow_path.read_text())["jobs"]["unit_tests"]
    results = dict.fromkeys(aggregate["needs"], "success")
    assert suite in results
    results[suite] = suite_result
    script = re.sub(
        r"\$\{\{ needs\.(\w+)\.result \}\}",
        lambda match: results.get(match.group(1), ""),
        aggregate["steps"][0]["run"],
    )

    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)

    assert result.returncode == expected_exit


@pytest.mark.parametrize("lock_status,test_status,rebuild_status", [(0, 0, 0), (0, 7, 0), (0, 0, 8), (3, 0, 0)])
def test_local_runner_executes_harbor_only_changes_and_propagates_failures(
    tmp_path: Path, lock_status: int, test_status: int, rebuild_status: int
) -> None:
    source_root = Path(run_tests.__file__).resolve().parents[2]
    for name in ("run_tests.py", "run_harbor_tests.py", "select_tests.py"):
        target = tmp_path / "infra/ci" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_root / "infra/ci" / name, target)
    task = write(tmp_path, "vendor/harbor/src/harbor/job.py", "INITIAL = 1\n")
    subprocess.run(["git", "init", "-b", "main"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "initial"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    task.write_text("CHANGED = 2\n")
    uv = write(
        tmp_path,
        "bin/uv",
        f"""\
        #!/bin/sh
        if [ "$1" = lock ]; then exit {lock_status}; fi
        case " $* " in
          *" experiments/post_training/task_curation/tests/test_calibforge_rebuild.py "*)
            case " $* " in *" --noconftest "*) ;; *) exit 9 ;; esac
            touch harbor-rebuild-tests-ran
            exit {rebuild_status}
            ;;
        esac
        touch harbor-tests-ran
        exit {test_status}
        """,
    )
    uv.chmod(0o755)
    result = subprocess.run(
        [sys.executable, str(tmp_path / "infra/ci/run_tests.py"), "--base-ref", "HEAD", "--workers", "2"],
        cwd=tmp_path,
        env={**os.environ, "PATH": f"{uv.parent}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == (lock_status or test_status or rebuild_status), result.stderr
    assert (tmp_path / "harbor-tests-ran").exists() == (lock_status == 0)
    assert (tmp_path / "harbor-rebuild-tests-ran").exists() == (lock_status == 0 and test_status == 0)


@pytest.mark.parametrize("changed_file", ["pyproject.toml", "uv.lock"])
def test_shared_dependency_change_selects_taskcompendium_and_shellbox_suites(tmp_path: Path, changed_file: str) -> None:
    selection = select_changed_tests([changed_file], tmp_path)

    assert "taskcompendium-unit" in selection.suites
    assert "shellbox-unit" in selection.suites


def test_verifier_change_selects_library_and_dependent_marin_tests(tmp_path: Path) -> None:
    write(tmp_path, "lib/verifyit/src/verifyit/__init__.py")
    write(tmp_path, "lib/verifyit/src/verifyit/grade.py", "def grade(): ...\n")
    write(tmp_path, "lib/verifyit/tests/test_grade.py", "from verifyit.grade import grade\n")
    write(tmp_path, "tests/test_verifier.py", "from verifyit.grade import grade\n")

    matrix = select_matrix(["lib/verifyit/src/verifyit/grade.py"], tmp_path)

    assert leg_paths(matrix, "verifyit") == ["lib/verifyit/tests/test_grade.py"]
    assert leg_paths(matrix, "marin") == ["tests/test_verifier.py"]
    verifier_leg = next(leg for leg in matrix if leg.package == "marin-verifyit")
    assert verifier_leg.extras == "--extra all"


def test_verifier_source_change_selects_the_grader_interpreter_sweep(tmp_path: Path) -> None:
    # The sweep imports every verifyit module at run time; no import edge reaches it from a grading mode.
    write(tmp_path, "lib/verifyit/src/verifyit/__init__.py")
    write(tmp_path, "lib/verifyit/src/verifyit/modes/__init__.py")
    write(tmp_path, "lib/verifyit/src/verifyit/modes/ifeval.py", "PATTERN = 'x'\n")
    write(tmp_path, "lib/verifyit/tests/test_grader_interpreters.py", "import verifyit\n\ndef test_sweep(): ...\n")
    write(tmp_path, "lib/verifyit/tests/test_grade.py", "import verifyit.modes.ifeval\n\ndef test_grade(): ...\n")

    matrix = select_matrix(["lib/verifyit/src/verifyit/modes/ifeval.py"], tmp_path)

    assert leg_paths(matrix, "verifyit") == [
        "lib/verifyit/tests/test_grade.py",
        "lib/verifyit/tests/test_grader_interpreters.py",
    ]


@pytest.mark.parametrize("run_all_tests", [False, True])
def test_verifier_manifest_and_full_runs_select_entire_library(tmp_path: Path, run_all_tests: bool) -> None:
    write(tmp_path, "lib/verifyit/tests/test_grade.py", "def test_grade(): ...\n")

    selection = select_changed_tests(
        [] if run_all_tests else ["lib/verifyit/pyproject.toml"], tmp_path, run_all_tests=run_all_tests
    )

    assert leg_paths(selection.matrix, "verifyit") == ["lib/verifyit/tests"]


def _verifier_members(verifier_source: str) -> str:
    if verifier_source == "workspace":
        return '"lib/levanter", "lib/haliax", "lib/verifyit"'
    return '"lib/levanter", "lib/haliax"'


def _tpu_lock(
    *,
    jax_version: str = "0.11.1",
    shared_version: str = "1",
    leaf_version: str = "1",
    dev_group_version: str = "1",
    verifier_source: str = "workspace",
    tpu_marker: str = "",
    jax_source: str = 'registry = "https://pypi.org/simple"',
) -> str:
    source = (
        'editable = "lib/verifyit"'
        if verifier_source == "workspace"
        else ('git = "https://github.com/marin-community/verifyit?rev=abc123"')
    )
    marker = f', marker = "{tpu_marker}"' if tpu_marker else ""
    return f"""\
    version = 1
    revision = 5
    requires-python = ">=3.12"
    [manifest]
    members = [{_verifier_members(verifier_source)}]
    [[package]]
    name = "marin-root"
    version = "0.1.0"
    source = {{ editable = "." }}
    dependencies = [{{ name = "marin-verifyit" }}]
    [[package]]
    name = "marin-verifyit"
    version = "0.1.0"
    source = {{ {source} }}
    [[package]]
    name = "marin-levanter"
    version = "0.2.0"
    source = {{ editable = "lib/levanter" }}
    dependencies = [{{ name = "marin-haliax" }}, {{ name = "shared" }}]
    [package.optional-dependencies]
    tpu = [{{ name = "jax", version = "{jax_version}"{marker} }}]
    [package.dev-dependencies]
    dev = [{{ name = "matplotlib" }}]
    test = [{{ name = "pytest" }}]
    [[package]]
    name = "marin-haliax"
    source = {{ editable = "lib/haliax" }}
    dependencies = [{{ name = "shared" }}]
    [[package]]
    name = "shared"
    version = "{shared_version}"
    source = {{ registry = "https://pypi.org/simple" }}
    dependencies = [{{ name = "leaf" }}]
    [[package]]
    name = "leaf"
    version = "{leaf_version}"
    source = {{ registry = "https://pypi.org/simple" }}
    [[package]]
    name = "jax"
    version = "{jax_version}"
    source = {{ {jax_source} }}
    [[package]]
    name = "pytest"
    version = "8.0.0"
    source = {{ registry = "https://pypi.org/simple" }}
    [[package]]
    name = "matplotlib"
    version = "{dev_group_version}"
    source = {{ registry = "https://pypi.org/simple" }}
    """


def _tpu_manifest(verifier_source: str = "workspace") -> str:
    source = (
        "{ workspace = true }"
        if verifier_source == "workspace"
        else ('{ git = "https://github.com/marin-community/verifyit", rev = "abc123" }')
    )
    return f"""\
    [project]
    name = "marin-root"
    requires-python = ">=3.12"
    dependencies = ["marin-verifyit"]
    [tool.uv.workspace]
    members = [{_verifier_members(verifier_source)}]
    [tool.uv.sources]
    marin-verifyit = {source}
    """


def _commit_base_tpu_workspace(tmp_path: Path, lock: str = _tpu_lock(), manifest: str = _tpu_manifest()) -> str:
    write(tmp_path, "uv.lock", lock)
    write(tmp_path, "pyproject.toml", manifest)
    write(
        tmp_path, "lib/levanter/tests/test_flash_attention.py", "@pytest.mark.tpu\ndef test_model():\n    assert True\n"
    )
    write(tmp_path, "lib/levanter/tests/test_torch.py", "@pytest.mark.torch\ndef test_torch():\n    assert True\n")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "base"],
        cwd=tmp_path,
        check=True,
    )
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True).strip()


def test_verifier_git_source_keeps_cpu_coverage_without_tpu(tmp_path: Path) -> None:
    base = _commit_base_tpu_workspace(tmp_path)
    write(tmp_path, "uv.lock", _tpu_lock(verifier_source="git"))
    write(tmp_path, "pyproject.toml", _tpu_manifest(verifier_source="git"))

    selection = select_changed_tests(["uv.lock", "pyproject.toml"], tmp_path, base_ref=base)

    assert selection.reason == "broad-trigger"
    assert "marin-levanter" in {leg.package for leg in selection.matrix}
    assert "levanter-tpu" not in selection.suites
    assert selection.suite_test_paths["levanter-torch"] == ["lib/levanter/tests/test_torch.py"]


@pytest.mark.parametrize(
    "lock_change",
    [
        {"jax_version": "0.11.2"},
        {"shared_version": "2"},
        {"leaf_version": "2"},
        {"dev_group_version": "2"},
        {"tpu_marker": "python_version >= '3.12'"},
        {"jax_source": 'git = "https://github.com/jax-ml/jax?rev=abc123"'},
    ],
)
def test_reachable_dependency_changes_select_tpu(tmp_path: Path, lock_change: dict[str, str]) -> None:
    base = _commit_base_tpu_workspace(tmp_path)
    write(tmp_path, "uv.lock", _tpu_lock(**lock_change))

    selection = select_changed_tests(["uv.lock"], tmp_path, base_ref=base)

    assert selection.suite_test_paths["levanter-tpu"] == ["lib/levanter/tests/test_flash_attention.py"]


@pytest.mark.parametrize("missing", [True, False])
def test_unavailable_or_invalid_dependency_graph_selects_tpu(tmp_path: Path, missing: bool) -> None:
    base = _commit_base_tpu_workspace(tmp_path)
    if missing:
        (tmp_path / "uv.lock").unlink()
    else:
        write(tmp_path, "uv.lock", "[[package]\n")

    selection = select_changed_tests(["uv.lock"], tmp_path, base_ref=base)

    assert "levanter-tpu" in selection.suites


def test_unrelated_change_to_repository_lock_skips_tpu(tmp_path: Path) -> None:
    # uv, not the fixtures above, decides the lockfile format. If the selector cannot read the
    # checked-in lock, every root manifest change silently selects the TPU lane.
    repo_root = Path(__file__).resolve().parents[3]
    lock = (repo_root / "uv.lock").read_text()
    base = _commit_base_tpu_workspace(tmp_path, lock, (repo_root / "pyproject.toml").read_text())
    # Nothing depends on an appended package, so the TPU install stays the same.
    unreferenced_package = (
        '\n[[package]]\nname = "unreferenced"\nversion = "1.0.0"\nsource = { registry = "https://pypi.org/simple" }\n'
    )
    write(tmp_path, "uv.lock", lock + unreferenced_package)

    selection = select_changed_tests(["uv.lock"], tmp_path, base_ref=base)

    assert "levanter-tpu" not in selection.suites


def test_scheduled_full_suite_still_selects_tpu(tmp_path: Path) -> None:
    write(
        tmp_path, "lib/levanter/tests/test_flash_attention.py", "@pytest.mark.tpu\ndef test_model():\n    assert True\n"
    )

    selection = select_all_tests(tmp_path)

    assert selection.reason == "run-all-tests"
    assert "shellbox-unit" in selection.suites
    assert selection.suite_test_paths["levanter-tpu"] == ["lib/levanter/tests/test_flash_attention.py"]


@pytest.mark.parametrize(
    "path",
    [
        "lib/levanter/src/levanter/model.py",
        "lib/haliax/src/haliax/core.py",
        "infra/ci/select_tests.py",
        ".github/workflows/unified-unit.yaml",
    ],
)
def test_source_and_ci_changes_still_select_tpu(tmp_path: Path, path: str) -> None:
    write(
        tmp_path, "lib/levanter/tests/test_flash_attention.py", "@pytest.mark.tpu\ndef test_model():\n    assert True\n"
    )
    selection = select_changed_tests([path], tmp_path, run_all_tests=True)

    assert "levanter-tpu" in selection.suites


@pytest.mark.parametrize("mode", ["diff", "scheduled", "manifest"])
def test_tpu_marker_keeps_accelerator_files_and_full_cpu_coverage(tmp_path: Path, mode: str) -> None:
    write(tmp_path, "lib/levanter/src/levanter/shared.py", "VALUE = 1\n")
    cpu_path = "lib/levanter/tests/test_tokenizers.py"
    kernel_path = "lib/levanter/tests/test_flash_attention.py"
    mixed_path = "lib/levanter/tests/test_checkpoint.py"
    torch_path = "lib/levanter/tests/test_torch.py"
    write(tmp_path, cpu_path, "from levanter.shared import VALUE\n\ndef test_tokenizer(): ...\n")
    write(
        tmp_path,
        kernel_path,
        "from levanter.shared import VALUE\n\npytestmark = pytest.mark.tpu\n\ndef test_kernel(): ...\n",
    )
    write(
        tmp_path,
        mixed_path,
        """\
        from levanter.shared import VALUE

        def test_checkpointer_temporal_policy(): ...
        @pytest.mark.tpu
        def test_mpmd_checkpoint_uses_standard_format_across_destination_shardings(): ...
        """,
    )
    write(
        tmp_path,
        torch_path,
        "from levanter.shared import VALUE\n\n@skip_if_no_torch\ndef test_torch(): ...\n",
    )

    if mode == "scheduled":
        selection = select_all_tests(tmp_path)
    else:
        changed = ["lib/levanter/src/levanter/shared.py"] if mode == "diff" else ["lib/levanter/pyproject.toml"]
        selection = select_changed_tests(changed, tmp_path)

    cpu_paths = leg_paths(selection.matrix, "levanter")
    assert cpu_paths == sorted([cpu_path, mixed_path, kernel_path, torch_path])
    assert selection.suite_test_paths["levanter-tpu"] == [
        mixed_path,
        kernel_path,
    ]
    assert selection.suite_test_paths["levanter-torch"] == [torch_path]


@pytest.mark.parametrize("changed", ["source", "test"])
def test_cpu_only_change_does_not_start_tpu_job(tmp_path: Path, changed: str) -> None:
    source_path = "lib/levanter/src/levanter/tokenizers.py"
    test_path = "lib/levanter/tests/test_tokenizers.py"
    write(tmp_path, source_path, "def tokenize(): ...\n")
    write(tmp_path, test_path, "from levanter.tokenizers import tokenize\n\ndef test_tokenize(): ...\n")
    write(tmp_path, "lib/levanter/tests/test_flash_attention.py", "def test_kernel(): ...\n")

    selection = select_changed_tests([source_path if changed == "source" else test_path], tmp_path)

    assert leg_paths(selection.matrix, "levanter") == [test_path]
    assert "levanter-tpu" not in selection.suites
    assert "levanter-tpu" not in selection.suite_test_paths


@pytest.mark.parametrize(
    "declaration",
    [
        "@pytest.mark.tpu\ndef test_accelerator(): ...\n",
        "pytestmark = [pytest.mark.tpu]\ndef test_accelerator(): ...\n",
        "@pytest.mark.tpu\nclass TestAccelerator:\n    def test_kernel(self): ...\n",
        "class TestAccelerator:\n    @pytest.mark.tpu\n    def test_kernel(self): ...\n",
        '@pytest.mark.parametrize("backend", [pytest.param("tpu", marks=pytest.mark.tpu), "cpu"])\n'
        "def test_accelerator(backend): ...\n",
    ],
    ids=["function", "module", "class", "method", "parameter"],
)
def test_tpu_marked_tests_enter_the_hardware_lane(tmp_path: Path, declaration: str) -> None:
    test_path = "lib/levanter/tests/test_new_kernel.py"
    write(tmp_path, test_path, "import pytest\n\n" + declaration)

    selection = select_changed_tests([test_path], tmp_path)

    assert leg_paths(selection.matrix, "levanter") == [test_path]
    assert selection.suite_test_paths["levanter-tpu"] == [test_path]


@pytest.mark.parametrize("marker", ["skipif(False)", "tpu"])
def test_generated_tests_preserve_torch_selection_and_opt_into_tpu(tmp_path: Path, marker: str) -> None:
    test_path = "lib/levanter/tests/test_generated.py"
    write(tmp_path, test_path, f"pytestmark = pytest.mark.{marker}\ntest_generated = make_test()\n")

    selection = select_all_tests(tmp_path)

    assert selection.suite_test_paths["levanter-torch"] == [test_path]
    assert ("levanter-tpu" in selection.suites) == (marker == "tpu")


def test_source_files_map_to_dotted_modules(tmp_path: Path) -> None:
    write(tmp_path, "lib/levanter/src/levanter/store/cache.py")
    assert classify(["lib/levanter/src/levanter/store/cache.py"], tmp_path).src_modules == {"levanter.store.cache"}

    write(tmp_path, "experiments/grug/moe/model.py")
    assert classify(["experiments/grug/moe/model.py"], tmp_path).src_modules == {"experiments.grug.moe.model"}


def test_evaldash_source_maps_to_dotted_module(tmp_path: Path) -> None:
    write(tmp_path, "infra/marina/apps/evaldash/metrics.py")
    assert classify(["infra/marina/apps/evaldash/metrics.py"], tmp_path).src_modules == {"evaldash.metrics"}


def test_deploy_change_selects_deploy_test(tmp_path: Path) -> None:
    write(tmp_path, "infra/deploy/src/marin_deploy/__init__.py")
    write(tmp_path, "infra/deploy/src/marin_deploy/cli.py", "def cli(): ...\n")
    write(
        tmp_path,
        "infra/deploy/tests/test_cli.py",
        "from marin_deploy.cli import cli\n\ndef test_cli(): ...\n",
    )

    matrix = select_matrix(["infra/deploy/src/marin_deploy/cli.py"], tmp_path)

    assert leg_paths(matrix, "deploy") == ["infra/deploy/tests/test_cli.py"]


def test_broad_trigger_does_not_source_build(tmp_path: Path) -> None:
    """A uv.lock bump reruns the full matrix but keeps every leg on the prebuilt wheel."""
    matrix = select_matrix(["uv.lock"], tmp_path)
    assert matrix, "broad trigger emits the full matrix"
    assert all(leg.setup == "" for leg in matrix)


def test_shards_spread_each_directory_across_runners() -> None:
    """A directory of neighbouring test files must not land on a single shard."""
    heavy = [f"experiments/grug/test_{index}.py" for index in range(6)]
    light = [f"tests/test_{index}.py" for index in range(9)]
    files = sorted(heavy + light)

    chunks = shard_files(files, 3)

    assert sorted(path for chunk in chunks for path in chunk) == files
    assert [sum(path in heavy for path in chunk) for chunk in chunks] == [2, 2, 2]
