"""Per-arm median step time, MFU and step-by-step loss comparison for a hill-climb job's JSON logs.

    python analyse.py LOGDIR [REFERENCE_ARM] [--first 3] [--last 14]

LOGDIR holds jsonlogs-<arm>/ directories. Every arm is compared with REFERENCE_ARM (default: the first arm).
"""

import argparse
import glob
import json
import os
import re
import statistics


def load(arm_dir: str) -> dict[int, dict[str, float]]:
    steps: dict[int, dict[str, float]] = {}
    for path in glob.glob(os.path.join(arm_dir, "*.log")):
        for line in open(path, errors="replace"):
            m = re.search(r'(\{"tracker": "json_logger", "event": "log".*\})\s*$', line)
            if not m:
                continue
            event = json.loads(m.group(1))
            steps.setdefault(event["step"], {}).update(event["metrics"])
    return steps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("logdir")
    parser.add_argument("reference", nargs="?")
    parser.add_argument("--first", type=int, default=3)
    parser.add_argument("--last", type=int, default=14)
    args = parser.parse_args()
    arm_dirs = sorted(glob.glob(os.path.join(args.logdir, "jsonlogs-*")), key=lambda d: int(re.findall(r"\d+$", d)[0]))
    arms = {os.path.basename(d).removeprefix("jsonlogs-"): load(d) for d in arm_dirs}
    ref_name = args.reference or next(iter(arms))
    ref = arms[ref_name]
    print(f"reference {ref_name}; timing over steps {args.first}-{args.last}")
    print("| arm | steps | median s/step | MFU % | peak GiB | first step differing | max |dloss| steps 0-8 | max |dloss| all |")
    print("|---|---|---|---|---|---|---|---|")
    for name, steps in arms.items():
        timed = [s for s in range(args.first, args.last + 1) if "throughput/duration" in steps.get(s, {})]
        dur = statistics.median(steps[s]["throughput/duration"] for s in timed) if timed else float("nan")
        mfu = statistics.median(steps[s]["throughput/mfu"] for s in timed) if timed else float("nan")
        peak = max((m.get("memory/peak_gib_max", 0) for m in steps.values()), default=0)
        common = sorted(s for s in steps if "train/loss" in steps[s] and "train/loss" in ref.get(s, {}))
        diffs = {s: abs(steps[s]["train/loss"] - ref[s]["train/loss"]) for s in common}
        first = next((s for s in common if diffs[s] != 0), None)
        early = max((diffs[s] for s in common if s <= 8), default=float("nan"))
        allmax = max(diffs.values(), default=float("nan"))
        print(f"| {name} | {len(common)} | {dur:.2f} | {mfu:.2f} | {peak:.1f} | {first} | {early:.1e} | {allmax:.1e} |")
    for name, steps in arms.items():
        if name == ref_name:
            continue
        common = sorted(s for s in steps if "train/loss" in steps[s] and "train/loss" in ref.get(s, {}))
        print(name, " ".join(f"{abs(steps[s]['train/loss'] - ref[s]['train/loss']):.1e}" for s in common))


if __name__ == "__main__":
    main()
