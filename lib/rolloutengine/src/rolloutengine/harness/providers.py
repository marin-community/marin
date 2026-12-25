# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Host tool providers registered on the standard ``ShellHarness``."""

from collections.abc import Mapping
from types import MappingProxyType

from taskcompendium.fetch import FETCH_ACTION_INTERFACE

from rolloutengine.harness.desktop import DesktopProvider
from rolloutengine.harness.fetch import FetchProvider
from rolloutengine.harness.shell import ToolProvider
from rolloutengine.models import DESKTOP_ACTION_INTERFACE

DEFAULT_TOOL_PROVIDERS: Mapping[str, ToolProvider] = MappingProxyType(
    {
        FETCH_ACTION_INTERFACE: FetchProvider(),
        DESKTOP_ACTION_INTERFACE: DesktopProvider(),
    }
)
"""Host tool providers every standard ShellHarness deployment serves."""
