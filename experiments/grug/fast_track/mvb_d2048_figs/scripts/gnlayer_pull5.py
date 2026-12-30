# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-layer routed-expert gradient norms of mvb-d2048 runs 1-5 over run 5's steps so far -> gn5.npz."""

import sys

import numpy as np
import wandb

api = wandb.Api(timeout=120)
RUNS = ["mvb-d2048-1-mochi", "mvb-d2048-2-mxfp8", "mvb-d2048-3-belayarch", "mvb-d2048-4-belayopt", "mvb-d2048-5-simple"]
GLOBAL, KDA = (3, 7, 11, 15, 19, 23, 27, 31), tuple(i for i in range(32) if i % 4 != 3)
MAX_STEP = int(sys.argv[1])
out = {}
for name in RUNS:
    r = api.runs("marin-community/marin_moe", filters={"display_name": name})[0]
    if name.endswith(("mochi", "mxfp8")):
        layer_keys = {
            i: [f"grad/norm/stacked_blocks.{i}.mlp.expert_mlp.{m}" for m in ("w_gate", "w_up", "w_down")]
            for i in range(32)
        }
    else:
        layer_keys = {
            i: [f"grad/norm/stacked_blocks.{j}.mlp.expert_mlp.{m}" for m in ("w_up", "w_down")]
            for j, i in enumerate(GLOBAL)
        }
        layer_keys |= {
            i: [f"grad/norm/kda_blocks.{j}.mlp.expert_mlp.{m}" for m in ("w_up", "w_down")] for j, i in enumerate(KDA)
        }
    keys = sorted({k for v in layer_keys.values() for k in v})
    rows = [
        x
        for x in r.scan_history(keys=["_step", *keys], page_size=2000, max_step=MAX_STEP + 1)
        if all(x.get(k) is not None for k in keys)
    ]
    steps = np.array([x["_step"] for x in rows])
    gn = np.stack([np.sqrt(sum(np.array([x[k] for x in rows]) ** 2 for k in layer_keys[i])) for i in range(32)])
    out[f"{name}/steps"], out[f"{name}/gn"] = steps, gn
    print(name, gn.shape, steps.min(), steps.max())
np.savez("/private/tmp/claude-501/s/462385201261/scratchpad/gnlayer/gn5.npz", **out)
