# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Install pinned reward-training additions into an Iris task's private GPU environment."""

import argparse
import os
import subprocess
import sys

TRAINING_ADDITIONS = ("accelerate==1.12.0", "flash-linear-attention==0.6.1", "fla-core==0.6.1")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", type=int, required=True)
    args, training_args = parser.parse_known_args()
    subprocess.run(["uv", "pip", "install", "--python", sys.executable, *TRAINING_ADDITIONS], check=True)
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node",
            str(args.processes),
            "--module",
            "experiments.post_training.loop_rubric_judge.reward_train",
            *training_args,
        ],
    )


if __name__ == "__main__":
    main()
