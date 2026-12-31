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
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--memory", default="64GB")
    parser.add_argument("--disk", default="24GB")
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument(
        "--seed-sqlite", default=None, help="Optional S3 URL of SQLite index snapshot to restore on boot"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    json.loads(args.shard_sources.read_text())
    if not (args.dist_dir / "index.html").is_file():
        parser.error(f"Build the Hublot frontend before submitting: missing {args.dist_dir / 'index.html'}")

    with TemporaryDirectory(prefix="hublot155-", dir=REPO) as directory:
        stage = Path(directory).relative_to(REPO)
        shutil.copy2(args.shard_sources, REPO / stage / "shard_sources.json")
        # Stage under hublot_dist/ rather than dist/ so repo .gitignore rules for dist/ do not exclude the bundle.
        shutil.copytree(args.dist_dir, REPO / stage / "hublot_dist")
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
            str(args.cpu),
            "--memory",
            args.memory,
            "--disk",
            args.disk,
            "--timeout",
            "0",
            "--max-retries",
            str(args.max_retries),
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
        ]
        viewer_args = [
            "-m",
            "experiments.seed_rollouts.hublot.hublot_viewer",
            "--shard-sources",
            str(stage / "shard_sources.json"),
            "--dist-dir",
            str(stage / "hublot_dist"),
            "--endpoint-name",
            args.endpoint_name,
            "--refresh-interval",
            str(args.refresh_interval),
        ]
        if args.seed_sqlite:
            bootstrap = (
                "from contextlib import closing\n"
                "from pathlib import Path\n"
                "import os, sqlite3, sys\n"
                "from rigging.filesystem.factory import url_to_fs\n"
                "from rigging.filesystem.s3_compat import configure_coreweave_s3\n"
                "configure_coreweave_s3()\n"
                "target = Path('/tmp/hublot155_index.sqlite3')\n"
                "staging = target.with_suffix('.restoring')\n"
                f"fs, key = url_to_fs({args.seed_sqlite!r})\n"
                "fs.get_file(key, str(staging))\n"
                "with closing(sqlite3.connect(staging)) as conn:\n"
                "    assert conn.execute('PRAGMA quick_check').fetchone() == ('ok',)\n"
                "staging.replace(target)\n"
                "os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n"
            )
            cmd.extend(["uv", "run", "--no-sync", "python", "-c", bootstrap, *viewer_args])
        else:
            cmd.extend(["uv", "run", "--no-sync", "python", *viewer_args])
        if args.dry_run:
            print(json.dumps(cmd))
            return
        subprocess.run(cmd, cwd=REPO, check=True)


if __name__ == "__main__":
    main()
