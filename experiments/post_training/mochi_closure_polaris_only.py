# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The #115 closure-compiler treatment trained on Polaris alone.

Everything except the batch mix is the #115 preset: the same initializer, layout,
seed, 50 updates and compiler weights. All 64 groups of each update come from
Polaris, so the selection passed with --tasks must hold only the polaris family.
"""

from dataclasses import replace
from fractions import Fraction

from experiments.post_training import rl
from experiments.post_training.mochi_closure_compiler import MOCHI_CLOSURE_COMPILER_TREATMENT
from experiments.post_training.rl_presets import BatchMix, ModelPresets

POLARIS_ONLY_BATCH_MIX = BatchMix({"polaris": Fraction(1)})

MOCHI_CLOSURE_POLARIS_ONLY = replace(
    MOCHI_CLOSURE_COMPILER_TREATMENT,
    name="mochi-closure-polaris-only",
    batch_mix=POLARIS_ONLY_BATCH_MIX,
    excluded_training_families=(),
)

MOCHI_CLOSURE_POLARIS = ModelPresets(
    model="mochi",
    presets=(MOCHI_CLOSURE_POLARIS_ONLY,),
    namespace="mochi-rl",
)


def main() -> int:
    return rl.main(MOCHI_CLOSURE_POLARIS)


if __name__ == "__main__":
    raise SystemExit(main())
