# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 5 adapters for a wave whose machines run on the LOCAL backend inside its own pod.

LOCAL runs digest-pinned registry images and prepared images under bubblewrap and builds no
Dockerfile, and it allocates no disk quota until #14048 lands. These adapters therefore never build
an image and never request a disk: an environment that only needs a registry image is started and
timed by its own pull, and one that asks for a Dockerfile build is reported as a build failure rather
than passed off as ready.
"""

import time
from collections.abc import Callable

from shellbox.machine import Backend
from shellbox.task import MachineFactory

from experiments.post_training.atlas_v2.adapters.daytona_env import DaytonaStartProber
from experiments.post_training.atlas_v2.stages.build_env import EnvBuildResult, UniqueEnvSpec


class LocalEnvBuilder:
    """Report that the LOCAL backend cannot build a Dockerfile environment.

    A source whose tasks all name a digest-pinned registry image has no unique environment and never
    reaches this builder; one that asks for a build is a real Stage 5 exclusion on this backend.
    """

    def build_and_time(self, env: UniqueEnvSpec) -> EnvBuildResult:
        return EnvBuildResult(
            env_digest=env.env_digest,
            status="build_failed",
            build_seconds=0.0,
            startup_seconds=0.0,
            declared_startup_timeout=env.declared_startup_timeout,
            error="The LOCAL backend builds no Dockerfile; only pinned registry images run here",
        )


class LocalStartProber(DaytonaStartProber):
    """Start a real LOCAL machine at an admitted signature and run its setup inside this pod."""

    def __init__(self, factory: MachineFactory, *, clock: Callable[[], float] = time.monotonic) -> None:
        super().__init__(factory, backend=Backend.LOCAL, clock=clock)
