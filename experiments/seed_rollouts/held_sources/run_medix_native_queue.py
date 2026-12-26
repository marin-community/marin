# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one approved MediX chat queue through regional generation and native grading."""

import argparse
import json
import subprocess
from pathlib import Path

IRIS = ("uv", "run", "--no-sync", "iris", "--cluster=marin")


def phase_command(phase, manifest, slot, region):
    grade = phase == "grade"
    name = f"seedroll-chat-{slot}{'-grade' if grade else ''}"
    target = "cw-rno2a" if grade else region
    priority = "interactive" if target in {"cw-rno2a", "cw-us-east-02a"} else "batch"
    command = [
        *IRIS,
        "job",
        "run",
        "--target-cluster",
        target,
        "--enable-extra-resources",
        "--cpu",
        "8" if grade else "2",
        "--memory",
        "32GB" if grade else "12GB",
        "--disk",
        "40GB" if grade else "20GB",
        "--priority",
        priority,
        "--secret-behavior",
        "isolate",
        "--tracking-category",
        "evaluation",
        "--tracking-gh-issue",
        "https://github.com/marin-community/marin-logbooks/issues/155",
        "--description",
        f"MediX regional chat {phase}",
        "--job-name",
        name,
        "--no-wait",
        "--",
        "uv",
        "run",
        "--no-sync",
        "--with",
        "torch",
        "--with",
        "sentence-transformers",
        "python",
        "-m",
        "experiments.seed_rollouts.held_sources.medix_native_reward_reuse_proof",
        phase,
        manifest,
        slot,
    ]
    return name, command


def run_phase(phase, manifest, slot, region):
    name, command = phase_command(phase, manifest, slot, region)
    result = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
    root = result.stdout.rstrip().splitlines()[-1]
    if root != f"/benfeuer/{name}":
        raise ValueError(f"Unexpected native chat root {root!r}")
    print(
        json.dumps({"phase": phase, "root": root, "region": "cw-rno2a" if phase == "grade" else region, "slot": slot}),
        flush=True,
    )
    return subprocess.run([*IRIS, "job", "wait", root], check=False).returncode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("slot")
    parser.add_argument("region")
    parser.add_argument("endpoint")
    parser.add_argument("--notes-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    holds = json.loads((args.notes_dir / "cutover-dispatch-holds.json").read_text())
    if args.endpoint in holds:
        raise ValueError(f"Production dispatch is paused at {args.endpoint}")
    if args.dry_run:
        for phase in ("generate", "grade"):
            _, command = phase_command(phase, args.manifest, args.slot, args.region)
            print(json.dumps(command))
        return
    generated = run_phase("generate", args.manifest, args.slot, args.region)
    graded = run_phase("grade", args.manifest, args.slot, args.region)
    if generated or graded:
        raise SystemExit(graded or generated)


if __name__ == "__main__":
    main()
