# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Plan, run, or verify a stage of the Hero row-location workflow."""

import argparse
import json
import sys
from importlib import import_module

from experiments.datakit.scripts.hero_row_locations import catalogue
from experiments.datakit.scripts.hero_row_locations.coverage import add_cli as add_coverage_cli

WORKFLOWS = {
    "selection": {
        "census": "metadata_cluster_census",
        "select": "metadata_cluster_selection",
        "verify": "metadata_cluster_verification",
        "seal": "hero_row_locations.selection_seal",
    },
    "replay": {"reconstruct": "metadata_cluster_reconstruction"},
    "stack-v3": {
        "requests": "hero_row_locations.stack_v3.prepare_requests",
        "config": "hero_row_locations.stack_v3.stage_config",
        "scan": "hero_row_locations.stack_v3.scan",
        "reduce": "hero_row_locations.stack_v3.reduce",
        "verify": "hero_row_locations.stack_v3.verify",
    },
    "nemotron-v21": {
        "uuid": "hero_row_locations.nemotron_v21.uuid_index",
        "uuid-stripe": "hero_row_locations.nemotron_v21.extract_stripe",
        "uuid-reduce": "hero_row_locations.nemotron_v21.reduce_uuid_index",
        "provider": "hero_row_locations.nemotron_v21.provider_locators",
        "verify": "hero_row_locations.nemotron_v21.verify",
    },
    "cc-code": {
        "project": "hero_row_locations.cc_code.projection",
        "index": "hero_row_locations.cc_code.index",
        "audit": "hero_row_locations.cc_code.audit",
    },
    "nemotron-code": {
        "prepare": "hero_row_locations.nemotron_code.prepare",
        "preflight": "hero_row_locations.nemotron_code.preflight",
        "canary": "hero_row_locations.nemotron_code.canary",
        "verify-canary": "hero_row_locations.nemotron_code.verify_canary",
        "identity": "hero_row_locations.nemotron_code.identity",
        "project": "hero_row_locations.nemotron_code.project",
        "join": "hero_row_locations.nemotron_code.join",
    },
    "original-rows": {
        "prepare": "hero_row_locations.original_rows_plan",
        "locate": "hero_row_locations.original_rows",
        "sidecars": "hero_row_locations.original_rows_sidecars",
    },
}
MODULE_ROOT = "experiments.datakit.scripts"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="List the stage modules in dependency order without executing them")
    plan.add_argument("workflow", nargs="?", choices=WORKFLOWS)
    run = commands.add_parser("run", help="Run one stage in the current process")
    run.add_argument("workflow", choices=WORKFLOWS)
    run.add_argument("stage")
    run.add_argument("args", nargs=argparse.REMAINDER, help="Arguments to the stage, including --help")
    catalogue.add_cli(commands)
    add_coverage_cli(commands)
    args = parser.parse_args()

    if args.command == "plan":
        workflows = {args.workflow: WORKFLOWS[args.workflow]} if args.workflow else WORKFLOWS
        for workflow, stages in workflows.items():
            print(workflow)
            for stage, module in stages.items():
                print(f"  {stage:<14} {MODULE_ROOT}.{module}")
    elif args.command == "run":
        stage = WORKFLOWS[args.workflow].get(args.stage)
        if stage is None:
            parser.error(f"Choose one of these {args.workflow} stages: {', '.join(WORKFLOWS[args.workflow])}")
        forwarded = args.args[1:] if args.args and args.args[0] == "--" else args.args
        sys.argv = [f"{parser.prog} run {args.workflow} {args.stage}", *forwarded]
        import_module(f"{MODULE_ROOT}.{stage}").main()
    else:
        result = args.handler(args)
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
