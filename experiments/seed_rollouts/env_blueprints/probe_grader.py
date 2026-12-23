# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one pool row's staged grader by hand in its blueprint sandbox and report what it saw.

The runner grades a `ScriptGrader` in the agent's own machine: the runtime writes the extracted answer to
the grader's `answer_path` as root, then runs `argv` with the grader's environment. When a graded attempt
scores zero on an answer that should pass, this probe reproduces that sequence exactly — same image, same
argv, same environment, same staged file — and prints the machine's own view (`id`, the staged file's
permissions, the toolchain's path) beside the grader's stdout, stderr and exit status.

    uv run --no-sync python experiments/seed_rollouts/env_blueprints/probe_grader.py \
      --graders s3://.../env_blueprints/graders.parquet \
      --task-id piyushgupta53_english_to_latex_notation_sft:sftv2-absolute_value_as_cases-001-p1 \
      --answer-file /tmp/answer.tex --org rl
"""

import argparse
import asyncio
import base64
import json
import logging
import tempfile
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from marin.rollouts import shards as shard_driver
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend, Command, NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec, machine_spec

from experiments.seed_rollouts.env_blueprints.pilot import POOL
from experiments.seed_rollouts.modes import SOURCE_MODES, environment_document

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("probe-grader")

ORG_KEYS = {"data": "DAYTONA_DATA_API_KEY", "rl": "DAYTONA_RL_API_KEY"}
SANDBOX_CPUS = 4
SANDBOX_MEMORY_MB = 8192
SANDBOX_DISK_MB = 10 * 1024
BUILD_TIMEOUT = 5400
CONTEXT = "id -u; command -v pdflatex python3; uname -m"
DEFAULT_ANSWER = r"""\left|q-3\right| =
\begin{cases}
q-3, & \text{if } q-3 \ge 0, \\
-(q-3), & \text{if } q-3 < 0.
\end{cases}
"""


def grader_of(graders: str, task_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The serialized grader of one pool task and the row it belongs to."""
    with StoragePath(graders).open("rb") as stream:
        rows = pq.read_table(stream, filters=[("TASK_ID", "=", task_id)]).to_pylist()
    if not rows:
        raise KeyError(f"no grader row for {task_id}")
    return json.loads(rows[0]["GRADER"]), rows[0]


def environment_of(task_id: str) -> dict[str, Any]:
    """The blueprint's environment document for the source this task belongs to."""
    with StoragePath(POOL).open("rb") as stream:
        rows = pq.read_table(stream, filters=[("TASK_ID", "=", task_id)], columns=["SOURCE"]).to_pylist()
    decision = SOURCE_MODES[rows[0]["SOURCE"]]
    document = environment_document(decision)
    assert document is not None, f"{rows[0]['SOURCE']} binds no blueprint"
    return document


async def probe(environment: dict[str, Any], grader: dict[str, Any], answer: str, *, org: str) -> dict[str, Any]:
    """Stage the answer as the runtime does, run the grader, and report everything either side saw."""
    requirements = shard_driver.environment_requirements(json.dumps(environment), None, "/workspace")
    runtime = MachineRuntimeSpec(
        network=NetworkPolicy.ALLOW,
        cpus=SANDBOX_CPUS,
        memory_mb=SANDBOX_MEMORY_MB,
        storage_mb=SANDBOX_DISK_MB,
        gpus=0,
        startup_timeout=BUILD_TIMEOUT,
        cleanup_timeout=60,
    )
    config = ShellboxConfig(
        order=(Backend.DAYTONA,),
        options={Backend.DAYTONA: {"api_key_env": ORG_KEYS[org], "image_build": "declarative"}},
    )
    report: dict[str, Any] = {}
    started = time.monotonic()
    async with config.context(cleanup_timeout=60) as machines:
        machine = await machines.create_machine(machine_spec(requirements, runtime))
        try:
            report["build_seconds"] = round(time.monotonic() - started, 1)
            context = await machine.run(Command(argv=("sh", "-lc", CONTEXT), user="root", timeout=120))
            report["context"] = context.stdout.decode(errors="replace").strip()
            answer_path = grader["answer_path"] or json.loads(grader["env"]["VERIFY_TASK_CONFIG"])["answer_path"]
            staged_answer = Path(tempfile.mkstemp(prefix="probe-answer-")[1])
            staged_answer.write_text(answer)
            await machine.upload(staged_answer, answer_path)
            staged = await machine.run(
                Command(argv=("sh", "-lc", f"ls -l {answer_path}; wc -c {answer_path}"), user="root", timeout=60)
            )
            report["staged"] = staged.stdout.decode(errors="replace").strip()
            result = await machine.run(
                Command(
                    tuple(grader["argv"]),
                    cwd=grader.get("cwd"),
                    env=dict(grader.get("env") or {}),
                    timeout=float(grader.get("timeout") or 600),
                )
            )
            report["exit"] = result.exit_code
            report["reason"] = str(result.reason)
            report["stdout"] = result.stdout.decode(errors="replace")[-4000:]
            report["stderr"] = result.stderr.decode(errors="replace")[-4000:]
        finally:
            await machine.close()
    report["seconds"] = round(time.monotonic() - started, 1)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graders", required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--answer-file", help="Answer text to stage; defaults to a piecewise LaTeX expression.")
    parser.add_argument("--answer-base64", help="Base64 answer text, for a probe submitted from another host.")
    parser.add_argument("--org", default="rl", choices=sorted(ORG_KEYS))
    arguments = parser.parse_args()
    configure_coreweave_s3()
    grader, row = grader_of(arguments.graders, arguments.task_id)
    environment = environment_of(arguments.task_id)
    if arguments.answer_base64:
        answer = base64.b64decode(arguments.answer_base64).decode("utf-8")
    else:
        answer = Path(arguments.answer_file).read_text() if arguments.answer_file else DEFAULT_ANSWER
    report = asyncio.run(probe(environment, grader, answer, org=arguments.org))
    print(json.dumps({"task": arguments.task_id, "source": row["SOURCE"], **report}, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
