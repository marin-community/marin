"""mvb-d2048 run 5b: run 5 with Inkling 2's ``1/sqrt(D)`` on the AttnRes source logits and the AttnRes query LR at
1x the Adam LR (run 5: no score scale, 0.05x). Everything else is run 5's recipe."""

import sys

from experiments.grug.fast_track import mvb_d2048, mvb_d2048_run5

RUN5B_MODEL_SETTINGS = ("attn_res_score_scale=true",)
RUN5B_OPT_SETTINGS = ("attn_res_query_lr_scale=1.0",)


def recipe_args() -> list[str]:
    """Launcher arguments for run 5b without the run id and ``--run``."""
    args = mvb_d2048_run5.recipe_args()
    for setting in RUN5B_MODEL_SETTINGS:
        args += ["--model-set", setting]
    for setting in RUN5B_OPT_SETTINGS:
        args += ["--opt-set", setting]
    return args


if __name__ == "__main__":
    mvb_d2048.launch_recipe(recipe_args(), sys.argv[1:])
