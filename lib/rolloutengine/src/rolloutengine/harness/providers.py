# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Host tool providers registered on the standard ShellHarness."""

from typing import Any

from rolloutengine.harness.finance import FINANCE_SEC_SEARCH_INTERFACE, FinanceSecSearchToolProvider
from rolloutengine.harness.python_tool import STATEFUL_PYTHON_INTERFACE, StatefulPythonToolProvider
from rolloutengine.harness.shell import ToolProvider


def default_tool_providers(*, client: Any | None = None, model: str | None = None) -> dict[str, ToolProvider]:
    """Every host tool interface the seed-task runner can serve."""
    return {
        STATEFUL_PYTHON_INTERFACE: StatefulPythonToolProvider(),
        FINANCE_SEC_SEARCH_INTERFACE: FinanceSecSearchToolProvider(client=client, model=model),
    }
