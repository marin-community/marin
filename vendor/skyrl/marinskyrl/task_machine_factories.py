"""Shellbox backends shared by task workers and deployment preflight checks."""

import base64
import json
import os
import shutil
import tempfile
from pathlib import Path

from omegaconf import DictConfig
from shellbox.backends.daytona.connection import DaytonaConnection
from shellbox.backends.daytona.machine import DaytonaImageBuild, DaytonaMachineFactory
from shellbox.backends.docker.machine import DockerMachineFactory
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.machine import Backend, MachineFactory
from skyrlrecipe.declared import DAYTONA_EVAL_BACKEND


def _daytona_factory(api_key: str, ttl_minutes: int, image_build: DaytonaImageBuild) -> DaytonaMachineFactory:
    connection = DaytonaConnection(api_key=api_key)
    return DaytonaMachineFactory(
        client_factory=connection.client_factory(), ttl_minutes=ttl_minutes, image_build=image_build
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


def task_machine_factories(task_sessions: DictConfig) -> dict[str, MachineFactory]:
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
        factories[Backend.LOCAL] = LocalMachineFactory(authfile=authfile)
    daytona = task_sessions.get("daytona")
    if daytona is not None:
        api_key = os.environ[daytona.api_key_env]
        image_build = DaytonaImageBuild(daytona.get("image_build", DaytonaImageBuild.SNAPSHOT))
        factories[Backend.DAYTONA] = _daytona_factory(api_key, int(daytona.ttl_minutes), image_build)
        evaluation_key_env = daytona.get("eval_api_key_env")
        if (
            evaluation_key_env
            or daytona.get("eval_image_build") is not None
            or daytona.get("eval_ttl_minutes") is not None
        ):
            factories[DAYTONA_EVAL_BACKEND] = _daytona_factory(
                os.environ[evaluation_key_env] if evaluation_key_env else api_key,
                int(daytona.get("eval_ttl_minutes", daytona.ttl_minutes)),
                DaytonaImageBuild(daytona.get("eval_image_build", image_build)),
            )
    if shutil.which("docker") is not None:
        factories[Backend.DOCKER] = DockerMachineFactory()
    return factories
