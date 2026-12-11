# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import os
import pathlib
import sys

# `::warning::` is read from stdout; the summary is a file. One stream loses the other.
with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
    log, cluster = sys.argv[1], sys.argv[2]

    marker = "NIGHTLY_TELEMETRY_READINESS"
    if not pathlib.Path(log).exists():
        print("The lane failed before producing a training log.", file=summary)
        raise SystemExit(0)

    lines = [line for line in pathlib.Path(log).read_text(errors="replace").splitlines() if marker in line]
    if not lines:
        print("The dashboard readiness report is unavailable.", file=summary)
        raise SystemExit(0)

    report = json.loads(lines[-1].split(marker, 1)[1])
    run_id = report["run_id"]
    url = f"https://grafana.oa.dev/d/marin-rl-runs?var-cluster={cluster}&var-run={run_id}&from=now-24h&to=now"
    print(f"### RL run view\n\n[{run_id}]({url})\n", file=summary)
    if "error" in report:
        print(f"Readiness could not be checked: `{report['error']}`", file=summary)
        raise SystemExit(0)

    print("| signal | records | panel |", file=summary)
    print("| --- | --- | --- |", file=summary)
    for signal in report["signals"]:
        mark = "" if signal["records"] else " :warning:"
        print(f"| {signal['key']}{mark} | {signal['records']} | {signal['panel']} |", file=summary)

for key in report["missing"]:
    print(f"::warning::no telemetry for {key}; its panel will be empty")
