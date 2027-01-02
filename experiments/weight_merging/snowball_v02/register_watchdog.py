# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Register campaign roots and validate them in a lane-only watchdog tick."""

import argparse
import fcntl
import os
import subprocess
import tempfile
from pathlib import Path

import yaml

WATCHDOG = Path.home() / "Documents/experiments/active/job-watchdog"
WATCHDOG_WORKTREE = Path.home() / "Documents/marin-worktrees/job-watchdog"
USER_PREFIX = "/benfeuer/"
LANE_PREFIX = "sv02m-"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+")
    parser.add_argument("--owner", required=True)
    args = parser.parse_args()
    if any(not root.startswith(USER_PREFIX + LANE_PREFIX) for root in args.roots):
        raise ValueError("Expected a Snowball v0.2 campaign root")
    registry = WATCHDOG / "registry.yaml"
    with (WATCHDOG / "registry.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        original = registry.read_text()
        data = yaml.safe_load(original)
        ids = {entry["id"] for entry in data["entries"]}
        additions = []
        for root in dict.fromkeys(args.roots):
            job_id = root.removeprefix(USER_PREFIX)
            if job_id in ids:
                continue
            source = {"cluster": "marin", "job": root}
            additions.append(
                {
                    "id": job_id,
                    "owner": args.owner,
                    "description": f"Snowball v0.2 merge campaign, {job_id.removeprefix(LANE_PREFIX)}",
                    "iris": source,
                    "probe": {"type": "iris_task_states", **source},
                }
            )
        if additions:
            updated = original.rstrip() + "\n" + yaml.safe_dump(additions, sort_keys=False)
            parsed = yaml.safe_load(updated)
            if parsed["entries"] != [*data["entries"], *additions]:
                raise ValueError("Registry append would alter existing entries")
            with tempfile.NamedTemporaryFile(dir=WATCHDOG, delete=False, mode="w") as stream:
                stream.write(updated)
                temporary = Path(stream.name)
            os.chmod(temporary, registry.stat().st_mode & 0o777)
            os.replace(temporary, registry)
            data = parsed

    with tempfile.TemporaryDirectory(prefix="snowball-v02-watchdog-") as directory:
        path = Path(directory)
        selected = {
            **data,
            "entries": [entry for entry in data["entries"] if entry["id"].startswith(LANE_PREFIX)],
        }
        scoped = path / "registry.yaml"
        scoped.write_text(yaml.safe_dump(selected))
        subprocess.run(
            [
                "uv",
                "run",
                "--no-sync",
                "python",
                "scripts/ops/job_watchdog.py",
                "--once",
                "--registry",
                str(scoped),
                "--state-dir",
                str(path / "state"),
                "--dashboard",
                str(path / "dashboard.html"),
                "--alerts",
                str(path / "alerts.jsonl"),
            ],
            cwd=WATCHDOG_WORKTREE,
            check=True,
        )


if __name__ == "__main__":
    main()
