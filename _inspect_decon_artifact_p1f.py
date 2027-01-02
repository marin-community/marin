#!/usr/bin/env python3
"""In-region: inspect the Datakit decontamination keys and item-table prefixes."""

from __future__ import annotations

import json

import fsspec


def main() -> None:
    out = {}
    for prefix in (
        "s3://marin-us-east-02a/marin/datakit/decontam",
        "s3://marin-us-east-02a/marin/datakit/decontam/items",
        "s3://marin-us-east-02a/marin/datakit/decontam/_keys_28c60fc2",
    ):
        fs, path = fsspec.core.url_to_fs(prefix)
        try:
            entries = fs.ls(path, detail=False)
            out[prefix] = sorted(str(entry) for entry in entries)[:200]
        except Exception as error:  # noqa: BLE001
            out[prefix] = f"{type(error).__name__}: {error}"
    for item in out.get("s3://marin-us-east-02a/marin/datakit/decontam/items", []):
        if isinstance(item, str) and item.endswith("items"):
            try:
                fs, path = fsspec.core.url_to_fs(item)
                out[item] = sorted(str(entry) for entry in fs.ls(path, detail=False))[:10]
            except Exception as error:  # noqa: BLE001
                out[item] = f"{type(error).__name__}: {error}"
    keys_prefix = "s3://marin-us-east-02a/marin/datakit/decontam/_keys_28c60fc2"
    try:
        fs, path = fsspec.core.url_to_fs(keys_prefix)
        for name in ("manifest.json", "keys.json", "artifact.json"):
            candidate = f"{path.rstrip('/')}/{name}"
            if fs.exists(candidate):
                out[f"keys/{name}"] = fs.cat(candidate).decode("utf-8", errors="replace")[:3000]
        files = fs.ls(path, detail=False)
        for file in files:
            if str(file).lower().endswith(".json"):
                out[f"file:{file}"] = fs.cat(file).decode("utf-8", errors="replace")[:3000]
    except Exception as error:  # noqa: BLE001
        out["keys_error"] = f"{type(error).__name__}: {error}"
    print("DECON-INSPECT-BEGIN", flush=True)
    print(json.dumps(out, indent=1, sort_keys=True), flush=True)
    print("DECON-INSPECT-END", flush=True)


if __name__ == "__main__":
    main()
