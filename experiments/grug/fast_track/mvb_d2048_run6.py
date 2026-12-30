"""mvb-d2048 run 6: run 5 with Inkling 2's ``1/sqrt(D)`` on the AttnRes source logits, the AttnRes query LR at 1x
the Adam LR (run 5: no score scale, 0.05x) and Adam betas 0.95 / 0.99 on the short-convolution kernels (run 5:
0.9 / 0.95). The queries take no weight decay (run 5: the Adam groups' rank >= 2 decay; at 1x LR it would pull them
with a time constant of ~15% of the run). Everything else is run 5's recipe."""

import sys

from experiments.grug.fast_track import mvb_d2048, mvb_d2048_run5

RUN6_MODEL_SETTINGS = ("attn_res_score_scale=true",)
RUN6_OPT_SETTINGS = (
    "attn_res_query_lr_scale=1.0",
    "attn_res_query_decay=false",
    "sconv_beta1=0.95",
    "sconv_beta2=0.99",
)


def recipe_args() -> list[str]:
    """Launcher arguments for run 6 without the run id and ``--run``."""
    args = mvb_d2048_run5.recipe_args()
    for setting in RUN6_MODEL_SETTINGS:
        args += ["--model-set", setting]
    for setting in RUN6_OPT_SETTINGS:
        args += ["--opt-set", setting]
    return args


if __name__ == "__main__":
    mvb_d2048.launch_recipe(recipe_args(), sys.argv[1:])
