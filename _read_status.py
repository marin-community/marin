#!/usr/bin/env python3
"""Print a wave's `status.json` failure entries, including the traceback the worker recorded."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import fsspec

PREFIX = "s3://marin-us-east-02a/marin/scratch/atlas-manager/pending-lineage-73"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--waves", nargs="+", required=True)
    args = parser.parse_args()

    for wave in args.waves:
        uri = f"{PREFIX}/results-{wave}/{wave}/status.json"
        fs, path = fsspec.core.url_to_fs(uri)
        with fs.open(path, "rb") as reader:
            state = json.loads(reader.read())
        print(f"=== {wave}: total={state.get('total')} done={len(state.get('done', {}))} "
              f"failed={len(state.get('failed', {}))} in_flight={state.get('in_flight')}", flush=True)
        for sid, entry in state.get("failed", {}).items():
            print(f"  FAILED {sid} ({entry.get('elapsed_seconds')}s): {entry.get('error')}", flush=True)
            traceback_text = entry.get("traceback") or ""
            print(f"    last: {traceback_text.strip().splitlines()[-1] if traceback_text.strip() else '(none)'}", flush=True)
        for sid, entry in state.get("done", {}).items():
            print(f"  done {sid} -> {entry.get('status')} ({entry.get('elapsed_seconds')}s)", flush=True)


if __name__ == "__main__":
    main()
