"""Regrade saved next-action completions with the current parser and grader (scratch).

Usage: python -m scratch_nap.regrade <format> <requests.json.gz> <completions.jsonl> <label> <out.csv>

Adds per-row fractions of rollouts with a parseable tool call (`parsed`, any name) and with the right tool name
(`name_ok`, always ``bash`` in this probe; unparsed counts as wrong).
"""

import csv
import gzip
import json
import sys

from scratch_nap import grade, parse
from scratch_nap.sample import predicted


def main() -> None:
    fmt, requests_path, completions_path, label, out = sys.argv[1:6]
    requests = {(r["method"], round(float(r["hint"]), 2), r["item_id"]): r
                for r in json.loads(gzip.decompress(open(requests_path, "rb").read()))}
    with open(out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "method", "hint", "item_id", "episode", "position", "passed", "f1", "tool_ok", "truncated", "parsed", "name_ok"])
        for line in open(completions_path):
            record = json.loads(line)
            request = requests[(record["method"], round(float(record["hint"]), 2), record["item_id"])]
            parsed = [predicted(fmt, text) for text in record["completions"]]
            names = [parse.chat_call(text)[0] if fmt == "chat" else "bash" for text in record["completions"]]
            scores = [grade.score(request["target"], command) for _, command in parsed]
            writer.writerow([label, record["method"], record["hint"], record["item_id"], request["episode"],
                             request["position"], "".join("1" if s.exact else "0" for s in scores),
                             f"{sum(s.f1 for s in scores) / len(scores):.4f}",
                             f"{sum(1 for ok, _ in parsed if ok) / len(parsed):.4f}",
                             sum(1 for reason in record["finish"] if reason == "length"),
                             f"{sum(1 for n in names if n is not None) / len(names):.4f}",
                             f"{sum(1 for n in names if n == 'bash') / len(names):.4f}"])


if __name__ == "__main__":
    main()
