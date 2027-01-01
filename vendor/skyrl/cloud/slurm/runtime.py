# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the Iris task runtime on a Slurm node, with a cap on the CPUs Ray starts workers for.

Ray starts one worker process per CPU it detects, and it detects the whole host: 144 on a GB200 node, which exceeds a
per-user thread limit of 16,384 on some sites. ``ray start`` takes ``--num-cpus``, but the Iris runtime has no setting for
it, so this wrapper adds the flag to the arguments the runtime builds for ``ray start``. The cap comes from the
``slurm.ray_num_cpus`` setting, passed in ``RAY_NUM_CPUS_ENV``; without it this is exactly ``cloud/iris/task_runtime.py``.
"""

import os

from cloud.iris import task_runtime
from cloud.slurm.config import RAY_NUM_CPUS_ENV


def cap_ray_cpus(num_cpus: int) -> None:
    """Add ``--num-cpus`` to every ``ray start`` the runtime issues (head and workers share ``_ray_mem_flags``)."""
    if num_cpus <= 0:
        raise ValueError(f"{RAY_NUM_CPUS_ENV} must be positive, got {num_cpus}")
    shared_flags = task_runtime._ray_mem_flags  # noqa: SLF001 - the one place the runtime builds flags for both roles

    def flags_with_cpu_cap() -> list[str]:
        return [*shared_flags(), f"--num-cpus={num_cpus}"]

    task_runtime._ray_mem_flags = flags_with_cpu_cap  # noqa: SLF001


def main() -> None:
    if requested := os.environ.get(RAY_NUM_CPUS_ENV):
        cap_ray_cpus(int(requested))
    task_runtime.main()


if __name__ == "__main__":
    main()
