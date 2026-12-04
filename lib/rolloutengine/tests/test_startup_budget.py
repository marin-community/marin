# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The machine start deadline a task's declared startup budget produces."""

import pytest

from rolloutengine.models import MAX_DECLARED_STARTUP_TIMEOUT, honor_declared_startup
from rolloutengine.test_support import machine_runtime


def test_a_declared_minimum_raises_the_machine_start_deadline() -> None:
    runtime = machine_runtime(startup_timeout=600.0)
    assert honor_declared_startup(runtime, 900.0).startup_timeout == 900.0


def test_a_machine_default_above_the_declared_minimum_stays() -> None:
    runtime = machine_runtime(startup_timeout=120.0)
    assert honor_declared_startup(runtime, 30.0).startup_timeout == 120.0


def test_an_unset_declaration_keeps_the_machine_unchanged() -> None:
    runtime = machine_runtime(startup_timeout=600.0)
    assert honor_declared_startup(runtime, None) is runtime


def test_a_declaration_over_the_maximum_fails_plan_time() -> None:
    runtime = machine_runtime(startup_timeout=600.0)
    with pytest.raises(ValueError, match="exceeds the maximum"):
        honor_declared_startup(runtime, MAX_DECLARED_STARTUP_TIMEOUT + 1)
