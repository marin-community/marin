# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Managed disk caches for local SkyRL rollout actors."""

import os
import subprocess
import sys
from dataclasses import dataclass
from enum import StrEnum

from loguru import logger
from rigging.filesystem.vllm_cache import VllmCompilationCache, VllmCompileIdentity

from marinskyrl.environment_contract import VLLM_DISABLE_COMPILE_CACHE_ENV


class RolloutCompileCacheMode(StrEnum):
    DISABLED = "disabled"
    RESTORE = "restore"
    REBUILD = "rebuild"


_WORKER_CACHE_PATHS = ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH")
_RAY_ENV_COPY = "VLLM_RAY_EXTRA_ENV_VARS_TO_COPY"


@dataclass(frozen=True)
class RolloutCompileCache:
    mode: RolloutCompileCacheMode
    model: str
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
        """Restore a rank's cache locally and return the worker environment overrides."""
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
                launcher_identity="skyrl-rollout-non-aot-v1",
                compile_identity=identity,
                environment={},
                restore=self.mode is RolloutCompileCacheMode.RESTORE,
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
            environment["VLLM_CACHE_ROOT"],
        )
        extra_ray_env = {name.strip() for name in os.environ.get(_RAY_ENV_COPY, "").split(",") if name.strip()}
        return cache, {
            **{key: environment[key] for key in (*_WORKER_CACHE_PATHS, "VLLM_CACHE_ROOT")},
            _RAY_ENV_COPY: ",".join(sorted(extra_ray_env.union(_WORKER_CACHE_PATHS))),
            VLLM_DISABLE_COMPILE_CACHE_ENV: "0",
            # Enable persistence on the existing non-AOT compiler path.
            "VLLM_USE_AOT_COMPILE": "0",
            "VLLM_USE_MEGA_AOT_ARTIFACT": "0",
            "VLLM_COMPILE_CACHE_SAVE_FORMAT": environment["VLLM_COMPILE_CACHE_SAVE_FORMAT"],
            "VLLM_ASSETS_CACHE": assets_cache,
        }
