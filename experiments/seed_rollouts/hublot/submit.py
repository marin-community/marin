# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit the #155 Hublot viewer using a local frontend build and a source index."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-sources", required=True, type=Path)
    parser.add_argument("--dist-dir", default=HERE / "dist", type=Path)
    parser.add_argument("--job-name", default="hublot-155")
    parser.add_argument("--endpoint-name", default="hublot-155")
    parser.add_argument("--refresh-interval", type=int, default=120)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    json.loads(args.shard_sources.read_text())
    if not (args.dist_dir / "index.html").is_file():
        parser.error(f"Build the Hublot frontend before submitting: missing {args.dist_dir / 'index.html'}")

    with TemporaryDirectory(prefix="hublot155-", dir=REPO) as directory:
        stage = Path(directory).relative_to(REPO)
        shutil.copy2(args.shard_sources, REPO / stage / "shard_sources.json")
        shutil.copytree(args.dist_dir, REPO / stage / "dist")
        cmd = [
            "uv",
            "run",
            "--no-sync",
            "iris",
            "--cluster=marin",
            "job",
            "run",
            "--no-wait",
            "--job-name",
            args.job_name,
            "--target-cluster",
            "cw-rno2a",
            "--priority",
            "interactive",
            "--secret-behavior",
            "isolate",
            "--enable-extra-resources",
            "--cpu",
            "2",
            "--memory",
            "16GB",
            "--disk",
            "12GB",
            "--timeout",
            "0",
            "--egress-policy",
            "egress_policy_cluster",
            "--tracking-category",
            "evaluation",
            "--tracking-gh-issue",
            "marin-community/marin-logbooks#155",
            "--description",
            "Hublot viewer for #155 seed-task rollouts",
            "--include",
            f"{stage}/**",
            "--",
            "uv",
            "run",
            "--no-sync",
            "python",
            "-m",
            "experiments.seed_rollouts.hublot.hublot_viewer",
            "--shard-sources",
            str(stage / "shard_sources.json"),
            "--dist-dir",
            str(stage / "dist"),
            "--endpoint-name",
            args.endpoint_name,
            "--refresh-interval",
            str(args.refresh_interval),
        ]
        if args.dry_run:
            print(json.dumps(cmd))
            return
        subprocess.run(cmd, cwd=REPO, check=True)


if __name__ == "__main__":
    main()
