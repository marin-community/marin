# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Source tasks rejected after manual inspection of their public and grading contracts."""

SOURCE_DEFECTS: dict[tuple[str, str], str] = {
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
        "DCAgent__exp_rpt_multifile-v3",
        "multifile-0776",
    ): (
        "instruction places the modules at /app/core.py, /app/processor.py and /app/integration.py but states "
        "the package-qualified imports from app.core and from app.processor; the hidden fixture resolves /app "
        "at import through its parents[1] / 'app' candidate and imports the top-level core, processor and "
        "integration modules, so a submission that follows the stated import block fails collection with "
        "ModuleNotFoundError: No module named 'app'"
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
