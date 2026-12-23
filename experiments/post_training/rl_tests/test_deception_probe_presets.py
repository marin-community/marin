# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify Snowball and Mochi RL presets enable pinned deception-probe logging by default."""

from __future__ import annotations

from experiments.post_training import mochi_rl, snowball_rl
from experiments.post_training.rl_presets import RL_TRAINING_BASE

PINNED_PROBES_REPO = "AlignmentResearch/probe-inference-weights-marin-snowball"
PINNED_PROBES_REVISION = "36679c78326852462d326d4d1c6934501df9756c"


def test_shared_rl_base_and_presets_enable_deception_probe():
    base_probe = RL_TRAINING_BASE.trainer.deception_probe
    assert base_probe.enabled is True
    assert base_probe.unsupported_layout_policy == "log_skip"

    snowball_lm = snowball_rl.SNOWBALL.by_name["learning-medium"].recipe.config.trainer.deception_probe
    assert snowball_lm.enabled is True
    assert snowball_lm.unsupported_layout_policy == "raise"

    mochi_lm = mochi_rl.MOCHI.by_name["learning-medium"].recipe.config.trainer.deception_probe
    assert mochi_lm.enabled is True
    assert mochi_lm.unsupported_layout_policy == "log_skip"

    # Resolved defaults pin the handed-off Snowball v0.1 weights revision.
    assert snowball_lm.probes_repo == PINNED_PROBES_REPO
    assert snowball_lm.probes_revision == PINNED_PROBES_REVISION
    assert snowball_lm.question_id == "expert"
    assert snowball_lm.archs == ("linear", "efc", "axial")
