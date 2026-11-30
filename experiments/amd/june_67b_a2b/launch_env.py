# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate and log launch settings from ``vultr/launch_env.sh``.

On Vultr, cross-node all-reduce can read stale inputs without ``NCCL_PROTO=Simple``, doubling the loss.
XLA command buffers can corrupt device memory on this stack.
"""

import logging
import os
import resource

logger = logging.getLogger(__name__)

REQUIRED_NCCL_PROTO = "Simple"
COMMAND_BUFFER_FLAG = "--xla_gpu_enable_command_buffer"
COMMAND_BUFFERS_OFF = f"{COMMAND_BUFFER_FLAG}="
LOGGED_VARIABLES = (
    "NCCL_PROTO",
    "XLA_FLAGS",
    "HSA_NO_SCRATCH_RECLAIM",
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "NCCL_NET_PLUGIN",
    "RAGGED_DOT_IMPL",
)


def check_launch_env(num_processes: int) -> None:
    """Require NCCL_PROTO=Simple for multi-process runs and disabled command buffers for all runs.

    Log selected environment variables and the open-file limit after validation.
    """
    env = os.environ
    if num_processes > 1 and env.get("NCCL_PROTO") != REQUIRED_NCCL_PROTO:
        raise ValueError(
            f"NCCL_PROTO={env.get('NCCL_PROTO')!r}; multi-node runs need {REQUIRED_NCCL_PROTO!r} "
            "(source experiments/amd/june_67b_a2b/vultr/launch_env.sh)"
        )
    # XLA takes the last assignment of a flag.
    command_buffer_flags = [f for f in env.get("XLA_FLAGS", "").split() if f.startswith(COMMAND_BUFFER_FLAG)]
    if command_buffer_flags[-1:] != [COMMAND_BUFFERS_OFF]:
        raise ValueError(
            f"XLA_FLAGS must end its {COMMAND_BUFFER_FLAG} assignments with {COMMAND_BUFFERS_OFF} "
            "(XLA command buffers corrupt memory on ROCm)"
        )
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    settings = " ".join(f"{name}={env.get(name)!r}" for name in LOGGED_VARIABLES)
    logger.info("launch env: %s open-file limit %d (hard %d)", settings, soft, hard)
