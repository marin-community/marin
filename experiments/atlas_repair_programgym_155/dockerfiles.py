# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Third ProgramGym census: the two Dockerfiles of every package.

The environment image decides how many distinct sandbox images a re-ingest must build, and the tests
image decides whether grading installs anything at grade time. This job records both Dockerfiles and
summarizes their base images and instruction mix so the ingest can pick a shared-base setup overlay
instead of one image per package when that is faithful.
"""

import collections
import json
import re
from pathlib import Path

from huggingface_hub import snapshot_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

REPO = "ProgramGym/programgym-1648"
REVISION = "f5316a06083461745124f8e12b290b4733356402"
OUTPUT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/atlas-repair-programgym-155/20261231/dockerfiles.json"
FROM = re.compile(r"^\s*FROM\s+(\S+)(?:\s+AS\s+(\S+))?", re.IGNORECASE)
INSTRUCTION = re.compile(r"^\s*([A-Z]+)\b")


def instruction_mix(text: str) -> list[str]:
    return sorted({match[1].upper() for match in map(INSTRUCTION.match, text.splitlines()) if match})


def read(path: Path, limit: int = 8000) -> str:
    return path.read_text(errors="replace")[:limit] if path.is_file() else ""


def facts(directory: Path) -> dict:
    environment = read(directory / "environment" / "Dockerfile")
    tests = read(directory / "tests" / "Dockerfile")
    return {
        "name": directory.name,
        "environment_dockerfile": environment,
        "tests_dockerfile": tests,
        "environment_from": [match[1] for match in map(FROM.match, environment.splitlines()) if match],
        "tests_from": [match[1] for match in map(FROM.match, tests.splitlines()) if match],
        "environment_mix": instruction_mix(environment),
        "tests_mix": instruction_mix(tests),
    }


def summarize(rows: list[dict]) -> dict:
    bases = collections.Counter()
    stacks = collections.Counter()
    environment_mix = collections.Counter()
    tests_mix = collections.Counter()
    for row in rows:
        bases.update(row["environment_from"])
        stacks[json.dumps(row["environment_from"])] += 1
        environment_mix[" ".join(row["environment_mix"])] += 1
        tests_mix[" ".join(row["tests_mix"])] += 1
    return {
        "packages": len(rows),
        "distinct_environment_bases": len(bases),
        "environment_bases": dict(bases.most_common(40)),
        "distinct_environment_stacks": len(stacks),
        "environment_stacks": {key: value for key, value in stacks.most_common(20)},
        "environment_instruction_mix": dict(environment_mix.most_common(20)),
        "tests_instruction_mix": dict(tests_mix.most_common(20)),
        "distinct_environment_dockerfiles": len({row["environment_dockerfile"] for row in rows}),
        "distinct_tests_dockerfiles": len({row["tests_dockerfile"] for row in rows}),
    }


def main() -> None:
    configure_coreweave_s3()
    root = Path(
        snapshot_download(
            REPO,
            repo_type="dataset",
            revision=REVISION,
            local_dir="/tmp/programgym3",
            allow_patterns=["**/task.toml", "**/Dockerfile"],
        )
    )
    directories = sorted(path.parent for path in root.glob("**/task.toml"))
    rows = [facts(directory) for directory in directories]
    summary = summarize(rows)
    print(f"SUMMARY {json.dumps(summary, indent=1, sort_keys=True)}", flush=True)
    encoded = json.dumps({"repo": REPO, "revision": REVISION, "summary": summary, "packages": rows}, indent=1).encode()
    StoragePath(OUTPUT).write_bytes(encoded)
    print(f"OUTPUT {OUTPUT} BYTES {len(encoded)}", flush=True)
    for row in rows[:2]:
        print(f"ENV_DOCKERFILE {row['name']}\n{row['environment_dockerfile'][:1200]}", flush=True)
        print(f"TESTS_DOCKERFILE {row['name']}\n{row['tests_dockerfile'][:800]}", flush=True)


if __name__ == "__main__":
    main()
