# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Managed disk caches for local SkyRL rollout actors."""

import os
import subprocess
import sys
from dataclasses import dataclass
from enum import StrEnum

from loguru import logger
from rigging.filesystem.vllm_cache import (
    VLLM_CACHE_ROOT_ENV,
    VLLM_COMPILE_CACHE_SAVE_FORMAT_ENV,
    VLLM_GPU_CACHE_PATHS,
    VllmCompilationCache,
    VllmCompilationCacheMode,
    VllmCompileIdentity,
)

from marinskyrl.environment_contract import VLLM_DISABLE_COMPILE_CACHE_ENV


class RolloutCompileCacheMode(StrEnum):
    DISABLED = "disabled"
    RESTORE = "restore"
    REBUILD = "rebuild"


_RAY_ENV_COPY = "VLLM_RAY_EXTRA_ENV_VARS_TO_COPY"


@dataclass(frozen=True)
class RolloutCompileCache:
    mode: RolloutCompileCacheMode
    model: str
    executor_backend: str
    engine_index: int
    data_parallel_rank: int

    def prepare(
        self,
        *,
        config_hash: str,
        vllm_version: str,
        vllm_source: str,
        torch_version: str,
        assets_cache: str,
    ) -> tuple[VllmCompilationCache, dict[str, str]] | None:
        """Prepare a managed rank workspace or fall back to compiling without persistence."""
        try:
            # The Ray executor's driver can have no visible CUDA devices. NVML
            # still identifies the GPU architecture and driver on its worker node.
            gpu_info = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
                text=True,
                timeout=5,
            )
            identity = VllmCompileIdentity(
                model_name_or_path=self.model,
                extra_cli_args=(
                    config_hash,
                    vllm_version,
                    vllm_source,
                    torch_version,
                    sys.implementation.cache_tag or "",
                    *sorted(set(gpu_info.splitlines())),
                    f"replica-{self.engine_index}",
                    f"dp-{self.data_parallel_rank}",
                ),
            )
            cache = VllmCompilationCache.prepare(
                launcher_identity=f"skyrl-rollout-{self.executor_backend}-non-aot-v1",
                compile_identity=identity,
                environment={},
                mode=(
                    VllmCompilationCacheMode.REBUILD
                    if self.mode is RolloutCompileCacheMode.REBUILD
                    else VllmCompilationCacheMode.MANAGED
                ),
            )
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            logger.warning("Starting rollout without a managed vLLM compilation cache: {}", error)
            return None

        environment = cache.environment()
        logger.info(
            "Prepared vLLM compiler cache for replica {} DP rank {} restored={} root={}",
            self.engine_index,
            self.data_parallel_rank,
            cache.restored,
            environment[VLLM_CACHE_ROOT_ENV],
        )
        extra_ray_env = {name.strip() for name in os.environ.get(_RAY_ENV_COPY, "").split(",") if name.strip()}
        # Ray already carries registered VLLM_* variables to its workers.
        extra_ray_env.update(VLLM_GPU_CACHE_PATHS.keys() - {VLLM_CACHE_ROOT_ENV})
        return cache, {
            **{key: environment[key] for key in VLLM_GPU_CACHE_PATHS},
            _RAY_ENV_COPY: ",".join(sorted(extra_ray_env)),
            VLLM_DISABLE_COMPILE_CACHE_ENV: "0",
            # Enable persistence on the existing non-AOT compiler path.
            "VLLM_USE_AOT_COMPILE": "0",
            "VLLM_USE_MEGA_AOT_ARTIFACT": "0",
            VLLM_COMPILE_CACHE_SAVE_FORMAT_ENV: environment[VLLM_COMPILE_CACHE_SAVE_FORMAT_ENV],
            "VLLM_ASSETS_CACHE": assets_cache,
        }
