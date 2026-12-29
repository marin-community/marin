# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Ensure the coverage extension cannot silently alter the frozen fitting search."""

import ast
import inspect

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    run_parallel_retention_starcoder_screen_20261028 as screen,
)
from experiments.domain_phase_mix.exploratory.two_phase_many import (
    run_parallel_retention_starcoder_smoke_20261028 as smoke,
)


def test_full_screen_preserves_the_frozen_smoke_fitter():
    candidate = inspect.getsource(screen.fit_task)
    candidate = candidate.replace(
        "def fit_task(cell: tuple[int, str]) -> None:\n    outer, task = cell\n",
        "def fit_task(task: str) -> None:\n",
    )
    candidate = candidate.replace('ROOT / "cells" / f"outer{outer}" / task', 'ROOT / "cells" / task')
    candidate = candidate.replace(
        'ROOT / "prepared" / f"outer{outer}" / f"{task}.json"', 'ROOT / "prepared" / f"{task}.json"'
    )
    assert ast.dump(ast.parse(candidate)) == ast.dump(ast.parse(inspect.getsource(smoke.fit_task)))
