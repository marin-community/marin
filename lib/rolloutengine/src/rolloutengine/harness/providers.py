# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Host tool providers registered on the standard ShellHarness."""

from typing import Any

from taskcompendium.openresearcher import OPENRESEARCHER_ACTION_INTERFACE

from rolloutengine.harness.finance import FINANCE_SEC_SEARCH_INTERFACE, FinanceSecSearchToolProvider
from rolloutengine.harness.openresearcher import (
    OPENRESEARCHER_COMMAND_TIMEOUT,
    OpenResearcherProvider,
)
from rolloutengine.harness.shell import ToolProvider


def default_tool_providers(*, client: Any | None = None, model: str | None = None) -> dict[str, ToolProvider]:
    """Every host tool interface the seed-task runner can serve."""
    return {
        FINANCE_SEC_SEARCH_INTERFACE: FinanceSecSearchToolProvider(client=client, model=model),
        OPENRESEARCHER_ACTION_INTERFACE: OpenResearcherProvider(command_timeout=OPENRESEARCHER_COMMAND_TIMEOUT),
    }
