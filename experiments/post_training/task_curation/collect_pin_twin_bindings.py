# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Join the twin builds' bindings against the release inventories into the mapping doc.

Each build job prints ``<context-digest> <package>@sha256:<amd64-digest>`` binding
lines at job end; this collector joins them against the plan (context -> arm64
pin) and writes the arm64-to-amd64 mapping the control stage consumes. The
mapping keys and values are FULL image references (``pkg@sha256:...``) — the
stage looks rows' images up by full reference and substitutes the twin verbatim.
"""

import argparse
import json
import re
from pathlib import Path

BINDING_LINE = re.compile(r"^([0-9a-f]{64}) (ghcr\.io/\S+@sha256:[0-9a-f]{64})$")


def parse_bindings(paths: list[Path]) -> dict[str, str]:
    bindings: dict[str, str] = {}
    for path in paths:
        for line in path.read_text().splitlines():
            match = BINDING_LINE.match(line.strip())
            if match is None:
                continue
            context, image = match.groups()
            if context in bindings and bindings[context] != image:
                raise ValueError(f"Conflicting bindings for context {context[:12]}: {bindings[context]} vs {image}")
            bindings[context] = image
    return bindings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, help="The build plan JSON (context, arm64_digest, package).")
    parser.add_argument("--bindings", nargs="+", required=True, help="The jobs' binding-line dumps.")
    parser.add_argument("--output", required=True, help="The mapping document path (full-reference keys).")
    args = parser.parse_args()

    plan = json.loads(Path(args.plan).read_text())
    bindings = parse_bindings([Path(p) for p in args.bindings])
    mapping: dict[str, str] = {}
    missing = []
    for entry in plan:
        amd64 = bindings.get(entry["context"])
        if amd64 is None:
            missing.append(entry["context"][:12])
            continue
        if not amd64.startswith(entry["package"] + "@"):
            raise ValueError(f"Package mismatch for {entry['context'][:12]}: plan {entry['package']}, binding {amd64}")
        arm64_ref = f"{entry['package']}@sha256:{entry['arm64_digest']}"
        mapping[arm64_ref] = amd64
    if missing:
        raise SystemExit(f"{len(missing)} context(s) without bindings: {missing}")
    Path(args.output).write_text(json.dumps(mapping, indent=2, sort_keys=True) + "\n")
    print(f"mapping written: {args.output} ({len(mapping)} entries)")


if __name__ == "__main__":
    main()
