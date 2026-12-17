# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The task's ``ns_tools_simple_agent`` provider, imported from the vendored SkyRL gym.

The provider lives in ``vendor/skyrl/skyrl-gym``, which is a separate uv project, so this module puts
it on the import path before importing it. The Iris workspace bundle carries the sources.
"""

import sys
from pathlib import Path

SKYRL_GYM = Path(__file__).resolve().parents[2] / "vendor" / "skyrl" / "skyrl-gym"
if not SKYRL_GYM.is_dir():
    raise ImportError(f"The vendored SkyRL gym is missing: {SKYRL_GYM}")
if str(SKYRL_GYM) not in sys.path:
    sys.path.append(str(SKYRL_GYM))

from skyrl_gym.nemotron_python_tools import (  # noqa: E402 - the path is set above
    NEMOTRON_PYTHON_ACTION_INTERFACE,
    NemotronPythonProvider,
)

__all__ = ["NEMOTRON_PYTHON_ACTION_INTERFACE", "NemotronPythonProvider"]
