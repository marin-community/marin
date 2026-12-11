# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score Mochi EP8 rollout tokens in Megatron before adopting the serving layout."""

from dataclasses import replace

from skyrlrecipe import RecipePatch, sections
from skyrlrecipe.declared import EvaluationProfile
from skyrlrecipe.sampling import EvalSamplingParams

from experiments.post_training import rl
from experiments.post_training.mismatch_probe.launch import ProbeSettings, probe_patch
from experiments.post_training.mochi_combined_105_115 import MOCHI_COMBINED_CONTROL
from experiments.post_training.rl_presets import Evaluation, ModelPresets

_SETTINGS = ProbeSettings(
    seed=17,
    prompt_count=16,
    samples_per_prompt=2,
    updates=0,
    keep_fraction=1.0,
    cache_mode="off",
    reuse_probe=None,
    resume_path=None,
    extra_trainer_modes=("router_replay",),
)
_PROBE_DOCUMENT = probe_patch(_SETTINGS).to_skyrl()
# The artifact main derives checkpoint scheduling from the preset.
del _PROBE_DOCUMENT["trainer"]["ckpt_interval"]
del _PROBE_DOCUMENT["trainer"]["hf_save_interval"]
_PROBE = RecipePatch.from_document(_PROBE_DOCUMENT).merge(
    RecipePatch(
        trainer=sections.Trainer(rollout_buffer=sections.RolloutBuffer(max_staleness_steps=0)),
        generator=sections.Generator(enable_prefix_caching=True),
    )
)
_EVALUATION = Evaluation(
    name="mismatch",
    file="train",
    source="tasks",
    sample=_SETTINGS.prompt_count,
    profile=EvaluationProfile(sampling_params=EvalSamplingParams(temperature=1.0, top_p=1.0), n_samples_per_prompt=2),
)


def _probe(name: str, config: RecipePatch):
    layout = MOCHI_COMBINED_CONTROL.recipe.layout
    return replace(
        MOCHI_COMBINED_CONTROL,
        name=name,
        recipe=replace(
            MOCHI_COMBINED_CONTROL.recipe,
            config=config,
            layout=replace(
                layout, workload=replace(layout.workload, plan=replace(layout.workload.plan, entrypoint="standard"))
            ),
        ),
        speculative_decoding_model=None,
        updates=1,
        measured=range(1, 2),
        evaluations=(_EVALUATION,),
        checkpoints="none",
        export="none",
    )


_CONFIG = MOCHI_COMBINED_CONTROL.recipe.config.merge(_PROBE)
PROBES = ModelPresets(
    model="mochi",
    namespace="mochi-rl",
    presets=(
        _probe("combined-ep8-mismatch-plain", _CONFIG.with_settings(("generator.speculative_decoding=null",))),
        _probe("combined-ep8-mismatch-dspark2", _CONFIG),
    ),
)


def main() -> int:
    return rl.main(PROBES)


if __name__ == "__main__":
    raise SystemExit(main())
