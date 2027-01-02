#!/usr/bin/env python3
"""In-region: inspect the Datakit decontamination keys and item-table prefixes."""

from __future__ import annotations

import json

import fsspec


def main() -> None:
    out: dict = {}
    keys_root = "s3://marin-us-east-02a/marin/datakit/decontam"
    fs, root = fsspec.core.url_to_fs(keys_root)
    entries = [str(entry) for entry in fs.ls(root, detail=False)]
    out["keys_artifacts"] = {}
    for entry in sorted(entries):
        name = entry.rstrip("/").split("/")[-1]
        if not name.startswith("_keys_"):
            continue
        artifact_path = f"marin-us-east-02a/marin/datakit/decontam/{name}/.artifact.json"
        try:
            artifact = json.loads(fs.cat(artifact_path).decode("utf-8"))
            out["keys_artifacts"][name] = {
                "items_dir": (artifact.get("result") or {}).get("items_dir"),
                "counters": (artifact.get("result") or {}).get("counters"),
                "width": (artifact.get("result") or {}).get("width"),
                "deps_items": [dep for dep in artifact.get("deps", []) if "items" in dep],
            }
        except Exception as error:  # noqa: BLE001
            out["keys_artifacts"][name] = f"{type(error).__name__}: {error}"
    items_root = "s3://marin-us-east-02a/marin/datakit/decontam/items"
    fs, items_path = fsspec.core.url_to_fs(items_root)
    items = {}
    for entry in sorted(str(e) for e in fs.ls(items_path, detail=False)):
        try:
            inner = sorted(str(e) for e in fs.ls(entry, detail=False))
            items[entry.rstrip("/").split("/")[-1]] = [p.rstrip("/").split("/")[-1] for p in inner][:20]
        except Exception as error:  # noqa: BLE001
            items[entry] = f"{type(error).__name__}: {error}"
    out["items_dirs"] = items
    print("DECON-INSPECT2-BEGIN", flush=True)
    print(json.dumps(out, indent=1, sort_keys=True), flush=True)
    print("DECON-INSPECT2-END", flush=True)


if __name__ == "__main__":
    main()
