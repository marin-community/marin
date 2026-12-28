# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Source tasks rejected after manual inspection of their public and grading contracts."""

from dataclasses import dataclass
from enum import StrEnum

MULTIFILE_SOURCE_ID = "DCAgent__exp_rpt_multifile-v3"
"""The TaskTrove multifile source whose hidden-test defects are recorded here."""


class TaskTroveExclusionReason(StrEnum):
    """The reason a task's conversion rejection records."""

    REVIEWED_DEFECT = "reviewed_defect"
    """Manual review found the public request or grading contract unsound."""

    ORACLE_FAILS_OFFLINE = "oracle_fails_offline"
    """The shipped ``solution/solve.sh`` runs, but its grade stays below one without network access."""

    REQUIRES_INTERNET = "requires_internet"
    """A test the grade names downloads something the offline grader never cached."""


@dataclass(frozen=True)
class SourceDefect:
    """One rejected source task: why it is rejected and the evidence recorded with the rejection."""

    reason: TaskTroveExclusionReason
    detail: str


def _reviewed(detail: str) -> SourceDefect:
    return SourceDefect(TaskTroveExclusionReason.REVIEWED_DEFECT, detail)


_REVIEWED_DEFECTS: dict[tuple[str, str], str] = {
    (
        "DCAgent__exp_rpt_curriculum-medium-v2",
        "curriculum-medium-0502",
    ): (
        "pytest parametrizes include_spaces and include_unicode but the test function accepts neither; "
        "collection fails before checking any solution"
    ),
    (
        "DCAgent__exp_rpt_e2egit-v2",
        "e2egit-0030",
    ): (
        "authentication instruction permits code anywhere under /app but hidden tests require "
        "register_user, login_user and get_current_user exports from the app module"
    ),
    (
        "DCAgent__exp_rpt_e2egit-v2",
        "e2egit-0057",
    ): (
        "to-do instruction permits classes anywhere under /app but hidden tests require "
        "Task and ToDoList exports from the app module"
    ),
    (
        "DCAgent__exp_rpt_e2egit-v2",
        "e2egit-0157",
    ): (
        "authentication tests require unstated app module exports and assume no active user after "
        "a previous test logs in, without resetting that session"
    ),
    (
        "DCAgent__exp_rpt_e2egit-v2",
        "e2egit-0314",
    ): (
        "registration endpoint instruction omits the app.register_user helper required by tests; "
        "tests do not exercise the requested HTTP endpoint or database integration"
    ),
    (
        "DCAgent__exp_rpt_e2egit-v2",
        "e2egit-0358",
    ): (
        "authentication tests require unstated app module exports and assert mutation of a "
        "users_db dictionary local to the test module"
    ),
    (
        "DCAgent__exp_rpt_e2egit-v2",
        "e2egit-0334",
    ): (
        "registration endpoint instruction omits the app.register_user helper required by tests; "
        "tests call that helper directly instead of exercising the requested HTTP endpoint"
    ),
    (
        "DCAgent2__nl2bash-tasks-cleaned-oracle-v2",
        "task_138",
    ): (
        "disk-usage request excludes demo/dirB but oracle capture requires that directory; "
        "precomputed allocation counts also disagree with the sparse fixture setup"
    ),
    (
        "DCAgent__exp_rpt_stack-pytest-v2",
        "stack-pytest-0249",
    ): "AlignGraph instruction exposes fixed test answers and leaves the rotation convention ambiguous",
    (
        "DCAgent__exp_rpt_stack-pytest-v2",
        "stack-pytest-0380",
    ): "fake Selenium tests accept empty country data and do not check zone details or back navigation",
    (
        "DCAgent__exp_rpt_stack-pytest-v2",
        "stack-pytest-0474",
    ): (
        "StreamFile tests require absent mitmproxy test helpers and use an invalid pytest.raises " "argument"
    ),
    (
        "DCAgent2__nl2bash-tasks-cleaned-oracle-v2",
        "task_1492",
    ): (
        "oracle passes reverse-numeric inputs to comm, whose lexicographic comparison produces the wrong "
        "file difference"
    ),
    (
        "DCAgent2__nl2bash-tasks-cleaned-oracle-v2",
        "task_3002",
    ): (
        "captured character dump fixes the oracle's chosen text although the instruction permits any " "small text file"
    ),
    (
        "DCAgent2__nl2bash-tasks-cleaned-oracle-v2",
        "task_9748",
    ): "shipped solve script does not write command_capture.txt",
    (
        "DCAgent__code-contests-noblock",
        "code_contests-4395",
    ): "constructive problem has multiple valid outputs but no special judge",
    (
        "DCAgent__code-contests-noblock",
        "code_contests-9694",
    ): "constructive problem has interchangeable witnesses but no special judge",
    (
        "DCAgent__exp_rpt_e2egit-v2",
        "e2egit-0289",
    ): "inventory tests impose an unstated underflow policy and omit required price checks",
    (
        "DCAgent__exp_rpt_e2egit-v2",
        "e2egit-0328",
    ): (
        "factorial instruction places student tests in the private verifier directory and grading omits "
        "required recursion and test coverage"
    ),
    (
        "DCAgent__exp_rpt_e2egit-v2",
        "e2egit-0359",
    ): (
        "calculator instruction omits the imported module path and grading omits required arithmetic and "
        "documentation checks"
    ),
    (
        "DCAgent__exp_rpt_e2egit-v2",
        "e2egit-0433",
    ): "instruction requires JavaScript or TypeScript but tests import Python and assume isolated state",
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0776",
    ): (
        "instruction places the modules at /app/core.py, /app/processor.py and /app/integration.py but states "
        "the package-qualified imports from app.core and from app.processor; the hidden fixture resolves /app "
        "at import through its parents[1] / 'app' candidate and imports the top-level core, processor and "
        "integration modules, so a submission that follows the stated import block fails collection with "
        "ModuleNotFoundError: No module named 'app'"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0133",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: RuntimeError: "
        "Could not locate the app directory containing core.py, processor.py, integration.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0348",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: ImportError: "
        "Could not import modules. Ensure app/core.py, app/processor.py, and app/integration.py exist or "
        "adjust PYTHONPATH to include the app/ directory."
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0433",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: RuntimeError: "
        "Cannot locate app/core.py directory"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0444",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: AttributeError: "
        "'str' object has no attribute 'resolve'"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0467",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: IndexError: "
        "pathlib parent walk on the test file path"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0475",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: RuntimeError: "
        "Could not locate app/core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0781",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: "
        "FileNotFoundError: [Errno 2] No such file or directory: '/app/core.py'"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0798",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: AssertionError: "
        "Could not locate the /app package folder containing core.py, processor.py, and integration.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0826",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: "
        "FileNotFoundError: [Errno 2] No such file or directory: '/app/core.py'"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0947",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: NameError: name "
        "'__APP_PATH' is not defined"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1020",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: RuntimeError: "
        "Could not locate the app directory containing core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1120",
    ): (
        "hidden tests/test_multifile.py imports h5py at module load, which the pinned grader environment does "
        "not provide; collection fails before grading any submission"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1214",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: NameError: name "
        "'List' is not defined"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1229",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: Failed: Could not "
        "import app modules: No module named 'app'"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1236",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: ImportError: "
        "Module import failed: No module named 'core'"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1291",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: RuntimeError: "
        "Could not locate app directory containing core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1428",
    ): (
        "hidden tests/test_multifile.py imports h5py at module load, which the pinned grader environment does "
        "not provide; collection fails before grading any submission"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1446",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: RuntimeError: "
        "Could not locate the /app directory containing core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1502",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: ImportError: "
        "Symbol QuotaRecord not found in core modules"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1641",
    ): (
        "hidden tests/test_multifile.py asserts at module import that a parent directory contains "
        "core.py; it searches for core.py directly rather than the /app package, so collection fails even "
        "for a correct submission"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1651",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: ImportError: "
        "Could not import any of: ['core', 'app.core']"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1770",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: NameError: name "
        "'__candidates' is not defined"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1924",
    ): (
        "hidden tests/test_multifile.py imports nbformat at module load, which the pinned grader environment "
        "does not provide; collection fails before grading any submission"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2130",
    ): (
        "hidden tests/test_multifile.py compiles an embedded core module at import and raises SyntaxError: "
        "unexpected character after line continuation character (core.py, line 6)"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2163",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: AssertionError: "
        "Could not locate app modules"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2249",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: RuntimeError: "
        "Could not locate /app directory for imports"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2521",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: AssertionError: "
        "Could not locate /app package directory containing core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2688",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: ImportError: "
        "Failed to import core module: No module named 'core'"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2715",
    ): (
        "hidden tests/test_multifile.py imports h5py at module load, which the pinned grader environment does "
        "not provide; collection fails before grading any submission"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2794",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: ImportError: "
        "Failed to import modules from app package: No module named 'core'"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2853",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: NameError: name "
        "'__app_dir' is not defined"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2861",
    ): (
        "hidden tests/test_multifile.py calls pytest.skip at module level without allow_module_level when "
        "/app modules are absent, so collection fails as trusted-code infra instead of scoring zero"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3219",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: RuntimeError: "
        "Could not locate the /app directory containing core.py, processor.py, integration.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3326",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: RuntimeError: "
        "Cannot locate app directory containing core.py, processor.py, integration.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3613",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: NameError: name "
        "'__APP_DIR' is not defined"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3809",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: RuntimeError: "
        "Could not locate the /app directory containing core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3849",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: RuntimeError: "
        "Could not locate /app directory containing core.py, processor.py, integration.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-4236",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: IndexError: "
        "pathlib parent walk on the test file path"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-4274",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: IndexError: "
        "pathlib parent walk on the test file path"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-4357",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: Failed: Failed to "
        "import core module: No module named 'core'"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-4398",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: IndexError: "
        "pathlib parent walk on the test file path"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-4415",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: AssertionError: "
        "Could not locate /app with core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-4581",
    ): (
        "hidden tests/test_multifile.py calls pytest.skip at module level without allow_module_level when "
        "/app modules are absent, so collection fails as trusted-code infra instead of scoring zero"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-4603",
    ): (
        "hidden tests/test_multifile.py calls pytest.skip at module level without allow_module_level when "
        "/app modules are absent, so collection fails as trusted-code infra instead of scoring zero"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-4863",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: RuntimeError: "
        "Could not locate the app package directory containing core.py, processor.py, and integration.py."
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-4901",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: IndexError: "
        "pathlib parent walk on the test file path"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-4903",
    ): (
        "hidden tests/test_multifile.py fails pytest collection on an empty /app workspace: NameError: name "
        "'_ensure_app' is not defined"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0131",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the /app directory containing core.py, processor.py, and integration.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0150",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "app package directory (with core.py)."
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0179",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the app directory containing core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0194",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the app/ directory containing core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0250",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "core.py module path on sys.path."
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0416",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "app directory containing core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0486",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 2"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0575",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 2"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0720",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "app/core.py for tests."
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0778",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the /app directory containing core.py, processor.py, integration.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-0976",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 2"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1007",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the app module directory containing core.py, processor.py, integration.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1037",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 2"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1053",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the app package (core.py) from tests."
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1513",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 2"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1778",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 2"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-1793",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the app directory containing core.py, processor.py, and integration.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2004",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 2"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2062",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 2"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2064",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "app directory containing core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2162",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Unable to locate "
        "app modules (core.py, processor.py, integration.py)."
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2228",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Failed to import "
        "app modules: No module named 'core'"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2328",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "/app directory containing core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2424",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate " "app dir"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2433",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "app directory with core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2502",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the app directory containing core.py, processor.py, integration.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2569",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the /app directory containing core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2591",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the app directory containing core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2710",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the /app directory containing core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2754",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the app directory containing core.py, processor.py, and integration.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2795",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "app directory containing core.py, ensure the tests run from a repo with /app"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2798",
    ): (
        "hidden tests/test_multifile.py fails pytest collection: AttributeError: 'NoneType' object has no "
        "attribute '__dict__'"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2914",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the /app directory containing core.py, processor.py, and integration.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-2916",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the /app package directory containing core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3002",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 2"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3105",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 2"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3118",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "app package (containing core.py)"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3127",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 2"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3245",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 1"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3309",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "/app directory containing core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3426",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the /app directory containing core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3488",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 2"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3491",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 1"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3517",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 2"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3601",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 2"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3614",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 2"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3653",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Module import "
        "failed: No module named 'core'"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3805",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the /app package for tests."
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3890",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the /app directory containing core.py, processor.py, and integration.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3934",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "app/ package path. Ensure tests run from project root with /app present."
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-3947",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the app/app directory containing core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-4195",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 2"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-4347",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Import failed: No "
        "module named 'core'"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-4380",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the app package directory containing core.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-4498",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "app/core.py, app/processor.py, and app/integration.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-4529",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the app directory containing core.py, processor.py, integration.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-4698",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "app/core.py to import modules."
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-4720",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at /tests: SystemExit: Could not locate "
        "the /app directory containing core.py, processor.py, integration.py"
    ),
    (
        MULTIFILE_SOURCE_ID,
        "multifile-4810",
    ): (
        "hidden tests/test_multifile.py fails pytest collection at the real /tests/test_multifile.py path "
        "depth: IndexError: 2"
    ),
    (
        "DCAgent__exp_rpt_pymethods2test-large-v2",
        "pymethods2test-2067",
    ): "tests require a recurrence that the instruction does not define",
    (
        "DCAgent__swe_rebench_v2_patched_oracle-v2",
        "pybamm-team__pybamm-809",
    ): "trusted tests do not exercise the requested porosity change",
    (
        "laion__exp_rpt_taco-v2",
        "taco-4675",
    ): "bundled expected output disagrees with the bundled golden solution",
    (
        "laion__nemotron-gym-competitive-coding-v2",
        "comp-coding-dd2a13b32896.tar.gz",
    ): "problem permits any valid witness but has no special judge",
    (
        "laion__nemotron-gym-knowledge-mcqa-v2",
        "Nemotron-RL-knowledge-mcqa-f7e357b86af7.tar.gz",
    ): "clinical vignette does not supply enough information for its gold option",
    (
        "laion__nemotron-gym-math-stack-overflow-v3",
        "Nemotron-RL-math-stack_overflow-75a68efb194b.tar.gz",
    ): "compound-interest question asks for an amount without supplying a principal",
    (
        "laion__nemotron-gym-structured-outputs-v4",
        "if-structured-v2-ae3d7b6f2860.tar.gz",
    ): "required schema fields are absent from the source document",
    (
        "laion__wizardlm-orca-v4",
        "wizardlm_orca-9163",
    ): "undated legal question requests facts that are not fixed by the prompt",
}

SOURCE_DEFECTS: dict[tuple[str, str], SourceDefect] = {
    key: _reviewed(detail) for key, detail in _REVIEWED_DEFECTS.items()
}
"""Every task a TaskTrove source rejects, keyed by its config and archive path.

Each entry is a ``SourceDefect``: the reviewed defects are ``REVIEWED_DEFECT``, and a task whose
official fix did not score one under the offline training grader carries that reason instead.
The conversion rejection records the entry's reason.
"""
