# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The marin-2026-11-30 mini's evaluation documents resolve against the catalog."""

from pathlib import Path

import pytest
from evalrecords.records import PromptFormat

from experiments.evaluation.curated import load_evaluations, resolve_selection

MINI = Path(__file__).parent / "configs" / "mini_2026_11_30"


@pytest.mark.parametrize(("document", "count"), [("chat.yaml", 17), ("agent.yaml", 6)])
def test_every_mini_evaluation_resolves_in_the_catalog(document, count):
    selections = load_evaluations(MINI / document)
    assert len(selections) == count
    for selection in selections:
        resolve_selection(selection, PromptFormat.CHAT)
