import atexit
import os
import sys

import ray
from loguru import logger

from marinskyrl.environment_contract import RAY_CLUSTER_OWNER_ENV


def ray_cluster_owner() -> str | None:
    """Return the external runtime responsible for reaping the Ray cluster."""
    return os.environ.get(RAY_CLUSTER_OWNER_ENV) or None


def shutdown_ray() -> None:
    owner = ray_cluster_owner()
    if not owner:
        ray.shutdown()
        return

    atexit.unregister(ray.shutdown)
    logger.info(f"Leaving Ray cluster teardown to {owner}")


def exit_without_ray_destructors(exit_code: int = 0) -> None:
    owner = ray_cluster_owner()
    if not owner:
        return

    logger.info(f"Exiting after handing Ray cluster teardown to {owner}")
    # os._exit intentionally skips interpreter teardown, including normal stream flushing.
    # Flush explicitly so the exception immediately preceding this call survives in task logs.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
