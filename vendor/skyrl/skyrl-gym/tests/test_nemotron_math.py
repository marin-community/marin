# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from skyrl_gym.envs.nemotron_ultra.math_with_judge import symbolic_math_reward


# SkyRL's lock resolves antlr 4.9.3, under which latex2sympy2_extended 1.11.0 from PyPI raises on every
# percent number, so the library reward rejected a correct decimal and left the answer to the judge.
# vendor/skyrl/pyproject.toml overrides it with a fixed build.
@pytest.mark.parametrize(("generated", "reward"), [(r"\boxed{0.2}", 1.0), (r"\boxed{0.25}", 0.0)])
def test_symbolic_reward_reads_percent_references(generated, reward):
    assert symbolic_math_reward(r"20\%", generated)[0] == reward


# latex2sympy2_extended 1.11.0 adds juxtaposed integer factors as if they were a mixed number, so a correct
# \boxed{2(3)} scored 0 against 6. vendor/skyrl/pyproject.toml overrides it with a build that multiplies them.
@pytest.mark.parametrize(
    ("expected", "generated", "reward"),
    [
        ("6", r"\boxed{2(3)}", 1.0),
        ("5", r"\boxed{2(3)}", 0.0),
        ("12", r"\boxed{2\binom{4}{2}}", 1.0),
        ("8", r"\boxed{2\binom{4}{2}}", 0.0),
        # POLARIS-53K's count of 13-card hands with all four suits.
        (r"\binom{52}{13}-4\binom{39}{13}+6\binom{26}{13}-4\binom{13}{13}", r"\boxed{602586261420}", 1.0),
        (r"\binom{52}{13}-4\binom{39}{13}+6\binom{26}{13}-4\binom{13}{13}", r"\boxed{626901534753}", 0.0),
        (r"1\frac{4}{5}", r"\boxed{\frac{9}{5}}", 1.0),
        (r"-159\frac{1}{2}", r"\boxed{-\frac{319}{2}}", 1.0),
    ],
)
def test_symbolic_reward_multiplies_juxtaposed_integers_and_adds_mixed_numbers(expected, generated, reward):
    assert symbolic_math_reward(expected, generated)[0] == reward
