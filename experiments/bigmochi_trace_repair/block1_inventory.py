# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the task inventory in-region before selecting Block 1 candidates."""

import argparse
import base64
import json
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.bigmochi_trace_repair import common

POOL_FILE = Path(__file__).with_name("pool.parquet")
MACHINE_FAMILIES = {"calibforge", "taskforge", "swe_rebench"}
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
DOCKER_FROM = re.compile(r"^\s*FROM\s+(?:--platform=\S+\s+)?(\S+)", re.I | re.M)


def pool_rows() -> list[dict]:
    """Read the frozen benchmark pool shared by both Block 1 lanes."""
    return pq.read_table(POOL_FILE).to_pylist() if POOL_FILE.exists() else common.read_table(common.POOL).to_pylist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--swe-images", action="store_true")
    parser.add_argument("--calibforge-only", action="store_true")
    args = parser.parse_args()
    configure_coreweave_s3()
    families = {row["task_id"]: row["family"] for row in pool_rows()}
    if args.swe_images:
        sources = Counter()
        for task_id, family in families.items():
            if family != "swe_rebench":
                continue
            environment = common.task_spec_blob(task_id)["environment_requirements"]
            for resource in (environment.get("docker_build") or {}).get("files", []):
                if resource["path"] == "Dockerfile":
                    dockerfile = base64.b64decode(resource["source"]["content_base64"]).decode()
                    for source in DOCKER_FROM.findall(dockerfile):
                        registry, _, rest = source.partition("/")
                        if "." not in registry:
                            registry, rest = "docker.io", source
                        namespace = rest.partition("/")[0] if "/" in rest else "library"
                        sources[f"{registry}/{namespace}"] += 1
        print("SWE_BASE_NAMESPACES", json.dumps(sources), flush=True)
        return
    keys = sorted(families)
    random.Random(29017).shuffle(keys)
    counts = dict.fromkeys(MACHINE_FAMILIES, 0)
    for task_id in keys:
        family = families[task_id]
        if args.calibforge_only and family != "calibforge":
            continue
        if family in {"if_calendar", "swe_rebench"}:
            continue
        if family == "calibforge" and ("security_" in task_id or (not args.calibforge_only and counts[family] >= 56)):
            continue
        try:
            spec = common.task_spec_blob(task_id)
        except KeyError:
            print("BLOCK1_SPEC_MISSING", family, task_id, flush=True)
            continue
        counts[family] = counts.get(family, 0) + 1
        messages = [event for event in spec["context"]["events"] if event.get("role") == "user"]
        prompt = "\n".join(str(event.get("content") or "") for event in messages)
        if family in {"polaris", "reasoning_gym", "structural"}:
            prompt = prompt[:280]
        environment = spec.get("environment_requirements") or {}
        build = environment.get("docker_build")
        paths = []
        if isinstance(build, dict):
            for item in build.get("files") or []:
                path = item.get("path") or ""
                paths.append(path)
        print(
            "BLOCK1_SCREEN",
            json.dumps(
                {
                    "task_id": task_id,
                    "family": family,
                    "prompt": EMAIL.sub("[email]", prompt),
                    "backend": environment.get("required_backend"),
                    "docker_build_paths": paths,
                    "docker_image": environment.get("docker_image"),
                    "environment_keys": sorted(environment),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
