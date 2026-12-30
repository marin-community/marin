# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import statistics
import sys
import time

import wandb

api = wandb.Api()
for n in sys.argv[1:]:
    rs = api.runs("marin-community/marin_moe", {"display_name": n})
    if not len(rs):
        print(f"{n:18s} no wandb yet")
    for r in rs:
        s = r.summary
        unc = [
            v
            for k, v in s.items()
            if k.startswith("eval/uncheatable_eval/") and k.endswith("/loss") and isinstance(v, (int, float))
        ]
        um = round(statistics.mean(unc), 4) if unc else None
        pal = s.get("eval/paloma/macro_loss")
        print(
            f"{n:18s} {r.state:9s} step {s.get('global_step')} loss {round(s.get('train/loss') or 0,3)} paloma {round(pal,4) if pal else None} unc {um} age {int(time.time() - s.get('_timestamp', time.time()))}s"
        )
