# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""operator-optimizer (2026-12-06): an equal-wall-clock arm runs fewer steps with the whole recipe refitted to them, so
an hlw variant's head constant follows the run's horizon (hlw_law.training_c_at). No training: config arguments only.

* at each setting's own step count the constant, the recipe args and the logged value are bitwise as before;
* at another step count logit_mult is the closed form at that horizon (larger for a shorter run: smaller summed
  Adam LR), and nothing else in the recipe args changes except --num-steps;
* the speedrun variant (softcap-tld-hlw-speedrun) and the rung variants (softcap-tld-hlw-d512 / -d768) both follow it;
* variants without hlw are unchanged at any step count."""

import math

import pytest

from experiments.belay_loop import hlw_law
from experiments.belay_loop import speedrun_arm as sa

pytestmark = pytest.mark.timeout(1800)

# Values at 2026-12-06 (pure Python; the fitted fallback, as derived_passes() is False).
EXPECTED = {
    ("speedrun", 3030): 2.1797844739558334,
    ("speedrun", 2350): 2.2923639485099185,
    ("d512", 10767): 1.6955231892511016,
    ("d512", 8350): 1.783120441257372,
    ("d768", 30389): 1.4401696257710037,
    ("d768", 23580): 1.5144109826790422,
}


def test_training_c_at_values():
    assert not hlw_law.derived_passes()
    for (setting, steps), want in EXPECTED.items():
        assert math.isclose(hlw_law.training_c_at(setting, steps), want, rel_tol=1e-12), (setting, steps)
    for setting, (_, _, _, own) in hlw_law.SETTINGS.items():
        assert hlw_law.training_c_at(setting, own) == hlw_law.training_c(setting)
        assert hlw_law.training_c_at(setting, int(own * 0.8)) > hlw_law.training_c(setting)
    with pytest.raises(ValueError):
        hlw_law.training_c_at("d512", 0)


def _mult(args):
    sets = [args[i + 1] for i, a in enumerate(args) if a == "--model-set"]
    return [float(m.split("=", 1)[1]) for m in sets if m.startswith("logit_mult=")]


@pytest.mark.parametrize(("variant", "setting", "rung", "short"), [
    ("softcap-tld-hlw-speedrun", "speedrun", "d512", 2350),
    ("softcap-tld-hlw-d512", "d512", "d512", 8350),
    ("softcap-tld-hlw-d768", "d768", "d768", 23580),
])
def test_recipe_args_follow_the_horizon(variant, setting, rung, short):
    own = hlw_law.SETTINGS[setting][3]
    assert sa.hlw_setting(variant) == setting
    assert sa.hlw_model_sets(variant, own) == sa.VARIANTS[variant][1]  # unchanged at the setting's own steps
    full = sa.recipe_args(variant, 8, own, "x", rung)
    cut = sa.recipe_args(variant, 8, short, "x", rung)
    assert _mult(full) == [hlw_law.training_c(setting)]
    assert _mult(cut) == [EXPECTED[(setting, short)]]

    def rest(args):
        out = list(args)
        while "--num-steps" in out:  # belay_s7's recipe args carry the rung's own count, recipe_args appends the run's
            i = out.index("--num-steps")
            del out[i:i + 2]
        return [a for a in out if not a.startswith("logit_mult=")]

    assert rest(full) == rest(cut)


def test_variants_without_hlw_are_unchanged():
    for variant in ("softcap-tld", "control"):
        if variant in sa.VARIANTS:
            assert sa.hlw_setting(variant) is None
            assert sa.hlw_model_sets(variant, 1234) == sa.VARIANTS[variant][1]
