import json
from taskcompendium.models import grader_environment, grades_in_agent_machine
from taskcompendium.pipeline.controls import control_machine_spec
from taskcompendium.pipeline.models import Controls
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.backends.shellsim.machine import ShellSimMachineFactory
from shellbox.backends.daytona.machine import DaytonaMachineFactory
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account, DaytonaConnection
from rigging.secrets import get_secret
from experiments.post_training.atlas_v2.models import TaskSpec
from experiments.post_training.atlas_v2.scripts.env_profiling_backfill import _tasks, _controls, _manifest
from experiments.post_training.atlas_v2.stages.env_profiling import (
    embedded_taskcompendium_spec, sandbox_environment, SandboxRole, SandboxSizing, ResourcePoint, stamp_sandbox_sizing,
)
from shellbox.machine import NetworkPolicy
from shellbox.requirements import machine_spec

manifest = _manifest("env-profile-manifest.json")
item = next(i for i in manifest if i["source_id"] == "CodeParrot:apps")
tasks = [TaskSpec.from_row(r) for r in _tasks(item["final_tasks_uri"], rows=2) if True] if False else None
from experiments.post_training.atlas_v2.scripts.env_profiling_backfill import _task_rows, _tasks as t2
tasks = t2(str(item["final_tasks_uri"]), rows=2)
controls = _controls("CodeParrot:apps")
print("controls", type(controls).__name__, flush=True)
sizing = SandboxSizing(resources=ResourcePoint(cpus=1, memory_mb=2048), network=NetworkPolicy.DENY, offline_after_setup=False, startup_timeout=1800.0, turn_timeout=1800.0)
stamped = stamp_sandbox_sizing(tasks[0], {SandboxRole.GRADER: sizing})
spec = embedded_taskcompendium_spec(stamped)
print("grader kind", type(spec.grader).__name__, getattr(spec.grader, "placement", None).__class__.__name__ if getattr(spec.grader, "placement", None) else None, flush=True)
env = sandbox_environment(spec, SandboxRole.GRADER)
print("grader env", env.model_dump(exclude_none=True) if env else None, flush=True)
request = control_machine_spec(env, controls)
print("request source", type(request.source).__name__, "cpus", request.cpus, "mem", request.memory_mb, "storage", request.storage_mb,
      "network", request.network, "caps", request.capabilities, "backend", request.required_backend, "user", request.required_command_user, flush=True)
factories = {
    "shellsim": ShellSimMachineFactory(),
    "local": LocalMachineFactory(),
    "daytona": DaytonaMachineFactory(client_factory=DaytonaConnection(api_key=get_secret(ACCOUNT_KEY_ENVS[Account.DATA])).client_factory()),
}
for name, factory in factories.items():
    try:
        print("factory", name, "matches", factory.matches(request), flush=True)
    except Exception as error:
        print("factory", name, "raised", type(error).__name__, str(error)[:200], flush=True)

from taskcompendium.pipeline.controls import _task_machine_environment  # noqa: PLC0415
from experiments.post_training.atlas_v2.stages.env_profiling import _probe_sizings  # noqa: PLC0415

agent_env = sandbox_environment(spec, SandboxRole.AGENT)
print("agent env", agent_env.model_dump(exclude_none=True) if agent_env else None, flush=True)
if agent_env is not None:
    task_request = control_machine_spec(agent_env, controls)
    print("task request source", type(task_request.source).__name__, "cpus", task_request.cpus, "mem", task_request.memory_mb,
          "storage", task_request.storage_mb, "network", task_request.network, "caps", task_request.capabilities,
          "backend", task_request.required_backend, "user", task_request.required_command_user, flush=True)
    for name, factory in factories.items():
        try:
            print("task factory", name, "matches", factory.matches(task_request), flush=True)
        except Exception as error:
            print("task factory", name, "raised", type(error).__name__, str(error)[:200], flush=True)
