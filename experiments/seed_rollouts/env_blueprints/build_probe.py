# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build each environment blueprint on Daytona and run its own toolcheck inside the sandbox.

A blueprint is a base image plus a short Dockerfile, and its ``check`` command is the proof that the
toolchain the environment exists for actually runs there: ``pdflatex`` compiles a TikZ document, RDKit
canonicalizes a SMILES, CadQuery measures a solid, ``iverilog`` simulates, Lean compiles a Mathlib import,
three.js builds a scene under Node. This creates one machine per blueprint exactly as the shard driver
stages a pool row's ``ENVIRONMENT`` (declarative image build, no snapshot record), runs the check, and
reports the provider's own words when the build or the check fails.

    uv run --no-sync python experiments/seed_rollouts/env_blueprints/build_probe.py \
      --blueprint rdkit --blueprint python-svg --org rl \
      --out s3://marin-rno2a/.../env_blueprints/build_probe.json
"""

import argparse
import asyncio
import json
import logging
import time
from datetime import UTC, datetime
from typing import Any

from marin.rollouts import shards as shard_driver
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend, Command, NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec, machine_spec

from experiments.seed_rollouts.modes import BLUEPRINTS, SOURCE_MODES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("blueprint-build")

ORG_KEYS = {"data": "DAYTONA_DATA_API_KEY", "rl": "DAYTONA_RL_API_KEY"}
SANDBOX_CPUS = 4
SANDBOX_MEMORY_MB = 8192
SANDBOX_DISK_MB = 10 * 1024
BUILD_TIMEOUT = 5400
CHECK_TIMEOUT = 1800


def blueprint_sources() -> dict[str, list[str]]:
    """The held sources each blueprint is to serve, so a probe reports what it unblocks."""
    served: dict[str, list[str]] = {}
    for source, decision in SOURCE_MODES.items():
        if decision.blueprint is not None:
            served.setdefault(decision.blueprint, []).append(source)
    return served


def describe(error: BaseException) -> list[dict[str, str]]:
    """An exception and every cause behind it, which is where the provider's own words live."""
    chain = []
    current: BaseException | None = error
    while current is not None and len(chain) < 6:
        chain.append({"type": type(current).__name__, "error": str(current)[:1200]})
        current = current.__cause__ or current.__context__
    return chain


async def probe(
    key: str, *, org: str, backend: str = "daytona", image: str | None = None, check: str | None = None
) -> dict[str, Any]:
    """Build one blueprint's environment (or pull a pinned image), run its toolcheck, and report what happened."""
    blueprint = BLUEPRINTS.get(key)
    if blueprint is None and image and check:
        document = {"type": "image", "image": image}
        if backend == "local":
            # The local bwrap backend advertises isolated loopback, not general egress.
            document["network"] = "deny"
        environment = json.dumps(document)
        key = image
    else:
        assert blueprint is not None
        check = blueprint.check
        environment = json.dumps({"type": "dockerfile", "image": blueprint.image, "dockerfile": blueprint.dockerfile})
    requirements = shard_driver.environment_requirements(environment, None, "/workspace")
    runtime = MachineRuntimeSpec(
        network=NetworkPolicy.DENY if backend == "local" else NetworkPolicy.ALLOW,
        cpus=SANDBOX_CPUS,
        memory_mb=SANDBOX_MEMORY_MB,
        # The local bwrap backend does not quota disk; the Daytona one caps it at the provider maximum.
        storage_mb=None if backend == "local" else SANDBOX_DISK_MB,
        gpus=0,
        startup_timeout=BUILD_TIMEOUT,
        cleanup_timeout=60,
    )
    if backend == "local":
        config = ShellboxConfig(order=(Backend.LOCAL,))
    else:
        config = ShellboxConfig(
            order=(Backend.DAYTONA,),
            options={Backend.DAYTONA: {"api_key_env": ORG_KEYS[org], "image_build": "declarative"}},
        )
    report: dict[str, Any] = {"blueprint": key, "org": org, "sources": blueprint_sources().get(key, [])}
    started = time.monotonic()
    try:
        async with config.context(cleanup_timeout=60) as machines:
            machine = await machines.create_machine(machine_spec(requirements, runtime))
            report["build_seconds"] = round(time.monotonic() - started, 1)
            try:
                result = await machine.run(Command(argv=("sh", "-lc", check), user="root", timeout=CHECK_TIMEOUT))
                report["check_exit"] = result.exit_code
                report["check_reason"] = str(result.reason)
                report["check_stdout"] = result.stdout.decode(errors="replace")[-2000:]
                report["check_stderr"] = result.stderr.decode(errors="replace")[-2000:]
            finally:
                await machine.close()
    except Exception as error:
        report["failed"] = True
        report["chain"] = describe(error)
    report["seconds"] = round(time.monotonic() - started, 1)
    report["passed"] = report.get("check_exit") == 0 and not report.get("failed")
    return report


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", action="append", help="Blueprint key to probe; default every unproven one.")
    parser.add_argument("--image", help="Pin an existing image digest to pull instead of building a blueprint.")
    parser.add_argument("--check", help="Toolcheck command for --image.")
    parser.add_argument("--backend", default="daytona", choices=("daytona", "local"), help="Shellbox backend.")
    parser.add_argument("--org", default="rl", choices=sorted(ORG_KEYS), help="Daytona account to build in.")
    parser.add_argument("--out", required=True, help="Where to write the probe's report.")
    arguments = parser.parse_args()
    configure_coreweave_s3()
    if arguments.image:
        key = arguments.image
        logger.info("%s: pulling on %s", key, arguments.org)
        report = await probe(
            key, org=arguments.org, backend=arguments.backend, image=arguments.image, check=arguments.check
        )
        reports = [report]
        print(json.dumps(report, sort_keys=True), flush=True)
    else:
        keys = arguments.blueprint or [key for key, blueprint in BLUEPRINTS.items() if not blueprint.proven]
        reports = []
    for key in [] if arguments.image else keys:
        logger.info("%s: building on %s", key, arguments.org)
        report = await probe(key, org=arguments.org, backend=arguments.backend)
        logger.info("%s: %s in %.0f s", key, "passed" if report["passed"] else "FAILED", report["seconds"])
        reports.append(report)
        print(json.dumps(report, sort_keys=True), flush=True)
    summary = {
        "org": arguments.org,
        "probed_at": datetime.now(UTC).isoformat(),
        "blueprints": {report["blueprint"]: report for report in reports},
    }
    destination = StoragePath(arguments.out)
    destination.parent.mkdirs()
    destination.write_text(json.dumps(summary, indent=1, sort_keys=True))
    print(json.dumps({key: report["passed"] for key, report in summary["blueprints"].items()}, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(main())
