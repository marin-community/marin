"""Print the last logged throughput/total_gflops (and step) from each run's tracker_metrics.jsonl.

Usage: python logged_flops.py <tracker_metrics.jsonl URL> ...
"""

import json
import sys

import fsspec
from rigging.filesystem.s3_compat import configure_coreweave_s3

configure_coreweave_s3()
for url in sys.argv[1:]:
    last = None
    with fsspec.open(url, "r") as f:
        for line in f:
            rec = json.loads(line)
            flat = rec.get("summary", rec)
            if isinstance(flat, dict) and "throughput/total_gflops" in json.dumps(flat):
                last = rec
    if last is None:
        print(url, "no total_gflops")
        continue
    text = json.dumps(last)
    def grab(key):
        i = text.find(f'"{key}"')
        return text[i : i + 60] if i >= 0 else None
    print(url.split("/grug/")[1], grab("throughput/total_gflops"), grab("global_step") or grab("_step"))
