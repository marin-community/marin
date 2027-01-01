# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Census the pinned ProgramGym 1,648-package release's network and Compose declarations.

The #155 diagnosis found `main` cannot lower this population because the packages declare
``[agent].network_mode = "allowlist"`` and a ``docker-compose`` ``build`` mapping. This job reads the
pinned repository in region and records, for every package, which network keys it declares (and any
host lists beside them) and the exact shape of its Compose services, so the repair can be decided from
measurement instead of a sample.
"""

import collections
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import HfApi, snapshot_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

REPO = "ProgramGym/programgym-1648"
REVISION = "f5316a06083461745124f8e12b290b4733356402"
TASK_CONFIG = "task.toml"
COMPOSE_NAMES = ("docker-compose.yaml", "docker-compose.yml", "compose.yaml", "compose.yml")
NETWORK_KEY = ("network", "host", "allow", "internet")
OUTPUT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/atlas-repair-programgym-155/20261231/census.json"


def network_keys(value: Any, path: str = "") -> dict[str, Any]:
    """Every declaration whose key names the network policy, wherever the package puts it."""
    found: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            here = f"{path}.{key}" if path else str(key)
            if any(token in str(key).lower() for token in NETWORK_KEY):
                found[here] = item if not isinstance(item, dict) else json.loads(json.dumps(item))
            if isinstance(item, (dict, list)):
                found.update(network_keys(item, here))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            if isinstance(item, (dict, list)):
                found.update(network_keys(item, f"{path}[{index}]"))
    return found


def compose_facts(directory: Path) -> dict[str, Any] | None:
    """The Compose file's services as declared, with each ``build`` entry's own shape."""
    environment = directory / "environment"
    names = [name for name in COMPOSE_NAMES if (environment / name).is_file()]
    if not names:
        return None
    document = yaml.safe_load((environment / names[0]).read_text())
    services = {}
    for name, service in ((document or {}).get("services") or {}).items():
        build = service.get("build")
        if isinstance(build, dict):
            build = {"kind": "mapping", "keys": sorted(build), "value": build}
        elif isinstance(build, str):
            build = {"kind": "string", "value": build}
        services[name] = {
            "keys": sorted(service),
            "build": build,
            "image": service.get("image"),
            "network_mode": service.get("network_mode"),
            "expose": service.get("expose"),
            "volumes": service.get("volumes"),
            "environment": service.get("environment"),
        }
    return {"file": names[0], "version": (document or {}).get("version"), "services": services}


def package_facts(directory: Path) -> dict[str, Any]:
    """One package's network declarations, Compose shape and shipped container files."""
    raw = tomllib.loads((directory / TASK_CONFIG).read_text())
    environment = raw.get("environment") or {}
    tests = directory / "tests"
    return {
        "name": directory.name,
        "schema_version": raw.get("version", raw.get("schema_version")),
        "network_keys": network_keys(raw),
        "agent": {key: value for key, value in (raw.get("agent") or {}).items() if key in ("network_mode", "timeout_sec")},
        "environment_network_mode": environment.get("network_mode"),
        "environment_allow_internet": environment.get("allow_internet"),
        "verifier_network_mode": (raw.get("verifier") or {}).get("network_mode"),
        "verifier_environment_network_mode": ((raw.get("verifier") or {}).get("environment") or {}).get("network_mode"),
        "verifier_mode": (raw.get("verifier") or {}).get("environment_mode"),
        "setup": environment.get("setup"),
        "cpus": environment.get("cpus"),
        "memory_mb": environment.get("memory_mb"),
        "storage_mb": environment.get("storage_mb"),
        "environment_dockerfile": (directory / "environment" / "Dockerfile").is_file(),
        "tests_dockerfile": (tests / "Dockerfile").is_file(),
        "compose": compose_facts(directory),
    }


def _summarize(rows: list[dict[str, Any]], repo_files: list[dict[str, Any]]) -> dict[str, Any]:
    agent_modes = collections.Counter(row["agent"].get("network_mode") for row in rows)
    environment_modes = collections.Counter(row["environment_network_mode"] for row in rows)
    verifier_modes = collections.Counter(row["verifier_network_mode"] for row in rows)
    verifier_environment_modes = collections.Counter(row["verifier_environment_network_mode"] for row in rows)
    key_shapes = collections.Counter()
    host_values = collections.Counter()
    for row in rows:
        for key, value in row["network_keys"].items():
            key_shapes[key] += 1
            if key.rsplit(".", 1)[-1] not in ("network_mode", "allow_internet"):
                host_values[json.dumps({key: value}, sort_keys=True)] += 1
    build_shapes = collections.Counter()
    build_keys = collections.Counter()
    build_contexts = collections.Counter()
    service_keys = collections.Counter()
    compose_files = collections.Counter()
    service_network_modes = collections.Counter()
    for row in rows:
        compose = row["compose"]
        if compose is None:
            build_shapes["no_compose"] += 1
            continue
        compose_files[compose["file"]] += 1
        for name, service in compose["services"].items():
            service_keys[json.dumps(service["keys"])] += 1
            service_network_modes[f"{name}:{service['network_mode']}"] += 1
            build = service["build"]
            if build is None:
                build_shapes[f"{name}:none"] += 1
            elif build["kind"] == "string":
                build_shapes[f"{name}:string"] += 1
                build_contexts[build["value"]] += 1
            else:
                build_shapes[f"{name}:mapping"] += 1
                build_keys[",".join(build["keys"])] += 1
                build_contexts[json.dumps(build["value"], sort_keys=True)] += 1
    return {
        "packages": len(rows),
        "agent_network_mode": dict(agent_modes),
        "environment_network_mode": dict(environment_modes),
        "verifier_network_mode": dict(verifier_modes),
        "verifier_environment_network_mode": dict(verifier_environment_modes),
        "network_key_shapes": dict(key_shapes),
        "network_host_values": dict(host_values.most_common(30)),
        "compose_files": dict(compose_files),
        "build_shapes": dict(build_shapes),
        "build_mapping_keys": dict(build_keys.most_common(20)),
        "build_values": dict(build_contexts.most_common(20)),
        "service_keys": dict(service_keys.most_common(20)),
        "service_network_modes": dict(service_network_modes.most_common(20)),
        "schema_versions": dict(collections.Counter(row["schema_version"] for row in rows)),
        "setup": dict(
            collections.Counter("none" if row["setup"] is None else json.dumps(sorted(row["setup"])) for row in rows)
        ),
        "environment_dockerfile": dict(collections.Counter(row["environment_dockerfile"] for row in rows)),
        "tests_dockerfile": dict(collections.Counter(row["tests_dockerfile"] for row in rows)),
        "verifier_mode": dict(collections.Counter(row["verifier_mode"] for row in rows)),
        "sizes": dict(
            collections.Counter(
                json.dumps([row["cpus"], row["memory_mb"], row["storage_mb"]]) for row in rows
            )
        ),
        "repo_files": len(repo_files),
        "repo_bytes": sum(int(file.get("size") or 0) for file in repo_files),
        "repo_top_level": dict(
            collections.Counter(file["path"].split("/")[0] if "/" in file["path"] else "<root>" for file in repo_files)
        ),
        "repo_suffixes": dict(
            collections.Counter(Path(file["path"]).suffix or "<none>" for file in repo_files).most_common(20)
        ),
    }


def main() -> None:
    configure_coreweave_s3()
    api = HfApi()
    try:
        repo_files = [
            {"path": entry.path, "size": getattr(entry, "size", None)}
            for entry in api.list_repo_tree(REPO, repo_type="dataset", revision=REVISION)
        ]
    except Exception as error:  # noqa: BLE001 - the listing is context, not the measurement
        print(f"REPO_LISTING_FAILED {type(error).__name__}: {error}"[:300], flush=True)
        repo_files = []
    print(f"REPO_FILES {len(repo_files)} bytes={sum(int(file['size'] or 0) for file in repo_files)}", flush=True)

    patterns = [
        f"**/{TASK_CONFIG}",
        *(f"**/{name}" for name in COMPOSE_NAMES),
        "**/Dockerfile",
    ]
    root = Path(
        snapshot_download(
            REPO, repo_type="dataset", revision=REVISION, local_dir="/tmp/programgym", allow_patterns=patterns
        )
    )
    directories = sorted(path.parent for path in root.glob(f"**/{TASK_CONFIG}"))
    print(f"PROGRAMGYM_PACKAGES {len(directories)}", flush=True)
    rows = []
    for index, directory in enumerate(directories):
        try:
            row = package_facts(directory)
        except Exception as error:  # noqa: BLE001 - the parse failure class is the finding
            row = {"name": directory.name, "parse_error": f"{type(error).__name__}: {error}"[:300]}
            print(f"PARSE_FAILURE {row['parse_error']}", flush=True)
        rows.append(row)
        if index % 200 == 0:
            print(f"READ {index}/{len(directories)}", flush=True)

    summary = _summarize([row for row in rows if "parse_error" not in row], repo_files)
    payload = {"repo": REPO, "revision": REVISION, "summary": summary, "packages": rows}
    encoded = json.dumps(payload, indent=1, sort_keys=True).encode()
    StoragePath(OUTPUT).write_bytes(encoded)
    print(f"SUMMARY {json.dumps(summary, indent=1, sort_keys=True)}", flush=True)
    print(f"OUTPUT {OUTPUT}", flush=True)
    print(f"BYTES {len(encoded)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
