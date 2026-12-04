"""Regrade Beam's sweep counting bash calls that its server parser routed into the reasoning field (scratch).

In about a quarter of Beam's rollouts the reply's tool call arrives as raw markup inside ``reasoning``
(``... to=bash ... <rfl:parameter name="command">CMD</rfl:parameter>``) with no parsed ``tool_calls``. The native-parser
score counts those as no call. This writes a second CSV, labelled api_beam_salvaged, that reads the command from
that markup when no call was parsed, so the size of the artifact is visible.

Usage: python -m scratch_nap.beam_salvage <completions.jsonl (local or s3)> <requests_messages.json.gz> <out.csv>
"""

import csv
import gzip
import json
import re
import sys

import fsspec
from rigging.filesystem.s3_compat import configure_coreweave_s3

from scratch_nap import grade

COMMAND = re.compile(r'to=bash.*?<rfl:parameter name="command">\n?(.*?)(?:\n?</rfl:parameter>|\Z)', re.S)


def command_of(calls: list[dict], reasoning: str | None) -> tuple[bool, str | None]:
    """(parsed, command): the native parsed call if any, else the call found in the reasoning markup."""
    if calls:
        if calls[0]["name"] != "bash":
            return True, None
        try:
            command = json.loads(calls[0]["arguments"]).get("command")
        except (json.JSONDecodeError, AttributeError):
            command = None
        return True, command if isinstance(command, str) else None
    match = COMMAND.search(reasoning or "")
    return (True, match.group(1)) if match else (False, None)


def main() -> None:
    completions, requests_path, out = sys.argv[1:4]
    configure_coreweave_s3()
    requests = {(r["method"], round(float(r["hint"]), 2), r["item_id"]): r for r in json.load(gzip.open(requests_path))}
    salvaged = total = 0
    with fsspec.open(completions, "r") as source, open(out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "method", "hint", "item_id", "episode", "position", "passed", "f1", "tool_ok",
                         "truncated", "parsed", "name_ok"])
        for line in source:
            record = json.loads(line)
            request = requests[(record["method"], round(float(record["hint"]), 2), record["item_id"])]
            results = [command_of(c, r) for c, r in zip(record["tool_calls"], record["reasoning"], strict=True)]
            salvaged += sum(1 for c, (parsed, _) in zip(record["tool_calls"], results, strict=True) if parsed and not c)
            total += len(results)
            scores = [grade.score(request["target"], command) for _, command in results]
            n = len(results)
            ok = sum(1 for _, command in results if command is not None) / n
            writer.writerow(["api_beam_salvaged", record["method"], record["hint"], record["item_id"], request["episode"],
                             request["position"], "".join("1" if s.exact else "0" for s in scores),
                             f"{sum(s.f1 for s in scores) / n:.4f}", f"{ok:.4f}",
                             sum(1 for f in record["finish"] if f == "length"),
                             f"{sum(1 for parsed, _ in results if parsed) / n:.4f}", f"{ok:.4f}"])
    print(f"salvaged {salvaged} of {total} rollouts")


if __name__ == "__main__":
    main()
