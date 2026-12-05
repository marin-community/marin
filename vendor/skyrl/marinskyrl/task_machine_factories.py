"""Shellbox backends shared by task workers and deployment preflight checks."""

import base64
import json
import os
import shutil
import tempfile
from pathlib import Path

from omegaconf import DictConfig, OmegaConf
from shellbox.backends.daytona.connection import DaytonaConnection
from shellbox.backends.daytona.machine import DaytonaAdmission, DaytonaImageBuild, DaytonaMachineFactory
from shellbox.backends.docker.machine import DockerMachineFactory
from shellbox.backends.local.cgroup import memory_limit_bytes
from shellbox.backends.local.images import IMAGE_CACHE_HOME_SUBDIR
from shellbox.backends.local.machine import LocalMachineFactory, admission_limit
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.machine import Backend, MachineFactory
from skyrlrecipe.declared import DAYTONA_EVAL_BACKEND


def _node_memory_mb() -> int:
    """Resolve this process's inherited memory bound, failing closed if unavailable."""
    return memory_limit_bytes() // (1024 * 1024)


def local_image_cache_root() -> Path:
    """The local backend's image-cache root: the OS temp filesystem, where clones reflink.

    The default ``$HOME`` location sits on the pod's container writable layer
    (overlayfs), while clone targets land under ``TMPDIR`` (a node-local disk
    filesystem in rollout pods): a cache-to-clone copy crosses filesystems, so
    ``cp --reflink=auto`` silently falls back to a full multi-GiB copy per
    machine start. Rooting the cache on the temp filesystem puts the digest
    trees and the clone bundles on one filesystem, making every clone a
    metadata-only reflink. Overlay-capable hosts are unaffected (no clone).
    """
    return Path(tempfile.gettempdir()) / IMAGE_CACHE_HOME_SUBDIR


def local_admission_limit(task_sessions: DictConfig) -> int:
    """The per-node concurrent local-machine cap derived from node memory and one machine's reservation.

    The rollout workers that share the local backend run as separate processes, so the cap is
    advisory: it bounds in-flight rootfs clones as well as live machines, preventing starts
    accumulating faster than timeouts and cleanup reclaim them. It is not a hard reservation. The
    node's inherited cgroup limit is read at worker start. An unresolved memory bound or
    machine reservation rejects the launch rather than disabling admission.
    """
    reservation_mb = OmegaConf.select(task_sessions, "task_spec.task_machine_by_backend.local.memory_mb")
    if reservation_mb is None or int(reservation_mb) <= 0:
        raise ValueError("Local admission requires a positive task-machine memory reservation")
    limit = admission_limit(_node_memory_mb(), int(reservation_mb))
    if limit is None:
        raise ValueError("Local admission could not determine a finite machine count")
    return limit


def _daytona_factory(
    api_key: str, ttl_minutes: int, image_build: DaytonaImageBuild, admission: DaytonaAdmission | None
) -> DaytonaMachineFactory:
    connection = DaytonaConnection(api_key=api_key)
    return DaytonaMachineFactory(
        client_factory=connection.client_factory(),
        ttl_minutes=ttl_minutes,
        image_build=image_build,
        admission=admission,
    )


def registry_authfile(pull_token: str) -> Path:
    """Write a private skopeo authfile for ghcr.io from a bare or ``user:token`` pull credential."""
    token = pull_token.strip()
    if not token:
        raise ValueError("The registry pull credential must be a nonempty token")
    pair = token if ":" in token else f"pull:{token}"
    descriptor, name = tempfile.mkstemp(prefix="skyrl-registry-", suffix=".json")
    authfile = Path(name)
    with os.fdopen(descriptor, "w") as handle:
        json.dump(
            {
                "auths": {"ghcr.io": {"auth": base64.b64encode(pair.encode()).decode()}},
                "credsStore": "",
            },
            handle,
        )
    authfile.chmod(0o600)
    return authfile


def task_machine_factories(
    task_sessions: DictConfig, *, daytona_admission: DaytonaAdmission | None = None
) -> dict[str, MachineFactory]:
    """Build the configured task backends, probing host capabilities immediately."""
    factories: dict[str, MachineFactory] = {"shellsim": ShellSimMachineFactory()}
    if task_sessions.get("local") is not None:
        authfile = None
        token_env = task_sessions.local.get("registry_pull_token_env")
        if token_env is not None:
            token = os.environ.get(str(token_env))
            if not token:
                raise ValueError(f"Missing credential environment variable: {token_env}")
            authfile = registry_authfile(token)
        # Fail closed on a full-copy layout only when prepared images are in
        # play: bare local runs (package verifier only, no registry images)
        # never clone a rootfs and must keep constructing on any host.
        raw_images = task_sessions.local.get("registry_images")
        registry_images = [str(image) for image in raw_images] if raw_images is not None else []
        machine_limit = local_admission_limit(task_sessions)
        package_share = task_sessions.local.get("package_machine_share")
        package_slots = None
        if package_share is not None:
            if not 0 < float(package_share) < 1:
                raise ValueError("The local package-machine share must be strictly between zero and one")
            package_slots = max(1, int(machine_limit * float(package_share)))
        factories[Backend.LOCAL] = LocalMachineFactory(
            authfile=authfile,
            max_concurrent_machines=machine_limit,
            package_machine_slots=package_slots,
            image_cache=local_image_cache_root(),
            reflink_required=bool(registry_images),
        )
    daytona = task_sessions.get("daytona")
    if daytona is not None:
        if daytona.get("capacity") is not None and daytona_admission is None:
            raise ValueError("Configured Daytona capacity requires the job-wide admission pool")
        api_key = os.environ[daytona.api_key_env]
        image_build = DaytonaImageBuild(daytona.get("image_build", DaytonaImageBuild.SNAPSHOT))
        factories[Backend.DAYTONA] = _daytona_factory(api_key, int(daytona.ttl_minutes), image_build, daytona_admission)
        evaluation_key_env = daytona.get("eval_api_key_env")
        if (
            evaluation_key_env
            or daytona.get("eval_image_build") is not None
            or daytona.get("eval_ttl_minutes") is not None
        ):
            evaluation_key = os.environ[evaluation_key_env] if evaluation_key_env else api_key
            factories[DAYTONA_EVAL_BACKEND] = _daytona_factory(
                evaluation_key,
                int(daytona.get("eval_ttl_minutes", daytona.ttl_minutes)),
                DaytonaImageBuild(daytona.get("eval_image_build", image_build)),
                daytona_admission if evaluation_key == api_key else None,
            )
    if shutil.which("docker") is not None:
        factories[Backend.DOCKER] = DockerMachineFactory()
    return factories
