# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Second ProgramGym census: what the agent is asked to do and whether grading needs the network.

The first census measured the declarations (all 1,648 packages: ``[environment].network_mode="public"``,
``[agent].network_mode="allowlist"`` with ``allowed_hosts=["api.anthropic.com","api.openai.com"]``, no
setup command, a separate verifier, and 468 Compose ``build`` mappings that carry only ``args``). This
job reads the pinned packages' text in region so the policy question is decided on what the agent is
asked to do and what the grader actually runs: every ``tests/test.sh``, every Dockerfile's ``ARG`` and
package-manager lines, and every instruction's own words.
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
COMPOSE_NAMES = ("docker-compose.yaml", "docker-compose.yml", "compose.yaml", "compose.yml")
OUTPUT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/atlas-repair-programgym-155/20261231/contents.json"
NETWORK_COMMANDS = (
    "pip install",
    "pip3 install",
    "uv pip",
    "uv add",
    "uv sync",
    "apt-get",
    "apt install",
    "apk add",
    "npm install",
    "npm ci",
    "yarn",
    "pnpm",
    "go get",
    "go install",
    "go mod download",
    "cargo fetch",
    "cargo install",
    "mvn",
    "gradle",
    "gem install",
    "curl ",
    "wget ",
    "git clone",
    "git fetch",
    "huggingface-cli",
    "hf download",
)
HOST_WORDS = ("api.openai.com", "api.anthropic.com", "openai", "anthropic", "gpt-", "claude")


def command_hits(text: str) -> list[str]:
    lowered = text.lower()
    return [command for command in NETWORK_COMMANDS if command in lowered]


def arg_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip().upper().startswith("ARG ")]


def read(path: Path, limit: int | None = None) -> str:
    if not path.is_file():
        return ""
    data = path.read_text(errors="replace")
    return data if limit is None else data[:limit]


def package_facts(directory: Path) -> dict:
    environment = directory / "environment"
    tests = directory / "tests"
    test_sh = read(tests / "test.sh")
    instruction = read(directory / "instruction.md")
    return {
        "name": directory.name,
        "instruction": instruction[:800],
        "instruction_hosts": sorted({word for word in HOST_WORDS if word in instruction.lower()}),
        "test_sh": test_sh[:6000],
        "test_sh_hits": command_hits(test_sh),
        "test_sh_lines": len(test_sh.splitlines()),
        "tests_dockerfile_args": arg_lines(read(tests / "Dockerfile")),
        "tests_dockerfile_hits": command_hits(read(tests / "Dockerfile")),
        "environment_dockerfile_args": arg_lines(read(environment / "Dockerfile")),
        "environment_dockerfile_hits": command_hits(read(environment / "Dockerfile")),
        "compose": [name for name in COMPOSE_NAMES if (environment / name).is_file()],
        "test_files": sorted(path.relative_to(tests).as_posix() for path in tests.rglob("*") if path.is_file())
        if tests.is_dir()
        else [],
    }


def keyed(counter: collections.Counter) -> dict[str, int]:
    """A Counter's counts with each key named, including tuple keys JSON cannot hold."""
    return {key if isinstance(key, str) else json.dumps(key): value for key, value in counter.most_common(10)}


def summarize(rows: list[dict]) -> dict:
    hits = collections.Counter()
    for row in rows:
        for command in row["test_sh_hits"]:
            hits[command] += 1
    tests_args = collections.Counter(tuple(row["tests_dockerfile_args"]) for row in rows)
    environment_args = collections.Counter(tuple(row["environment_dockerfile_args"]) for row in rows)
    arg_without_default = collections.Counter()
    arg_with_default = collections.Counter()
    for row in rows:
        for line in (*row["tests_dockerfile_args"], *row["environment_dockerfile_args"]):
            name = line.split(maxsplit=1)[-1].split("=", 1)[0]
            if name.startswith("PROGRAMGYM_"):
                (arg_with_default if "=" in line else arg_without_default)[name] += 1
    return {
        "packages": len(rows),
        "instruction_hosts": keyed(collections.Counter(tuple(row["instruction_hosts"]) for row in rows)),
        "test_sh_network_commands": dict(hits),
        "packages_with_network_tests": sum(1 for row in rows if row["test_sh_hits"]),
        "packages_with_network_test_image": sum(1 for row in rows if row["tests_dockerfile_hits"]),
        "packages_with_network_environment_image": sum(
            1 for row in rows if row["environment_dockerfile_hits"]
        ),
        "test_files": keyed(collections.Counter(tuple(row["test_files"]) for row in rows)),
        "tests_dockerfile_args": keyed(tests_args),
        "environment_dockerfile_args": keyed(environment_args),
        "programgym_args_with_default": dict(arg_with_default),
        "programgym_args_without_default": dict(arg_without_default),
        "test_sh_line_counts": keyed(
            collections.Counter("0" if row["test_sh_lines"] == 0 else str(row["test_sh_lines"] // 10 * 10) for row in rows)
        ),
    }


def main() -> None:
    configure_coreweave_s3()
    root = Path(
        snapshot_download(
            REPO,
            repo_type="dataset",
            revision=REVISION,
            local_dir="/tmp/programgym2",
            allow_patterns=[
                "**/task.toml",
                "**/instruction.md",
                "**/test.sh",
                "**/Dockerfile",
                *(f"**/{name}" for name in COMPOSE_NAMES),
            ],
        )
    )
    directories = sorted(path.parent for path in root.glob("**/task.toml"))
    print(f"PACKAGES {len(directories)}", flush=True)
    rows = []
    for index, directory in enumerate(directories):
        try:
            rows.append(package_facts(directory))
        except Exception as error:  # noqa: BLE001 - the failure class is the finding
            print(f"FAILURE {directory.name} {type(error).__name__}: {error}"[:300], flush=True)
        if index % 400 == 0:
            print(f"READ {index}/{len(directories)}", flush=True)
    summary = summarize(rows)
    print(f"SUMMARY {json.dumps(summary, indent=1, sort_keys=True, default=str)}", flush=True)
    payload = {"repo": REPO, "revision": REVISION, "summary": summary, "packages": rows}
    encoded = json.dumps(payload, indent=1, sort_keys=True, default=str).encode()
    StoragePath(OUTPUT).write_bytes(encoded)
    print(f"OUTPUT {OUTPUT}", flush=True)
    print(f"BYTES {len(encoded)}", flush=True)
    samples = sorted(rows, key=lambda row: row["name"])
    for row in samples[:2] + samples[-2:]:
        print(f"SAMPLE {row['name']} INSTRUCTION {row['instruction'][:400]!r}", flush=True)
        print(f"SAMPLE {row['name']} TEST {row['test_sh'][:800]!r}", flush=True)
        print(f"SAMPLE {row['name']} ENV_ARGS {row['environment_dockerfile_args']!r}", flush=True)


if __name__ == "__main__":
    main()
