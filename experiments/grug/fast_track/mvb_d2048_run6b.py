"""mvb-d2048 run 6b: run 6 with ``polar_express_safe`` Newton-Schulz coefficients (Polar Express with an extra 1.01
safety on every step but the last), initialized from run 6's step-14600 checkpoint after run 6 hit repeated
non-finite losses between steps 13.4k and 14.6k. Everything else is run 6's recipe."""

import sys

from experiments.grug.fast_track import mvb_d2048, mvb_d2048_run6

RUN6_CHECKPOINTS = "s3://marin-us-east-08a/tmp/ttl=14d/checkpoints-temp/marin-us-east-02a/marin/grug/mvb-d2048-6-sqrtd/checkpoints"


def recipe_args() -> list[str]:
    """Launcher arguments for run 6b without the run id and ``--run``."""
    return [
        *mvb_d2048_run6.recipe_args(),
        "--opt-set",
        "coefficient_type=polar_express_safe",
        "--resume-from",
        RUN6_CHECKPOINTS,
    ]


if __name__ == "__main__":
    mvb_d2048.launch_recipe(recipe_args(), sys.argv[1:])
