# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-layer routed-expert gradient norms of mvb-d2048 runs 1-4 from W&B -> gn.npz."""

import numpy as np
import wandb

api = wandb.Api()
RUNS = ["mvb-d2048-1-mochi", "mvb-d2048-2-mxfp8", "mvb-d2048-3-belayarch", "mvb-d2048-4-belayopt"]
GLOBAL, KDA = (3, 7, 11, 15, 19, 23, 27, 31), (
    0,
    1,
    2,
    4,
    5,
    6,
    8,
    9,
    10,
    12,
    13,
    14,
    16,
    17,
    18,
    20,
    21,
    22,
    24,
    25,
    26,
    28,
    29,
    30,
)
out = {}
for name in RUNS:
    r = api.runs("marin-community/marin_moe", filters={"display_name": name})[0]
    if name.endswith(("mochi", "mxfp8")):
        layer_keys = {
            i: [f"grad/norm/stacked_blocks.{i}.mlp.expert_mlp.{m}" for m in ("w_gate", "w_up", "w_down")]
            for i in range(32)
        }
    else:
        layer_keys = {}
        for j, i in enumerate(GLOBAL):
            layer_keys[i] = [f"grad/norm/stacked_blocks.{j}.mlp.expert_mlp.{m}" for m in ("w_up", "w_down")]
        for j, i in enumerate(KDA):
            layer_keys[i] = [f"grad/norm/kda_blocks.{j}.mlp.expert_mlp.{m}" for m in ("w_up", "w_down")]
    keys = sorted({k for v in layer_keys.values() for k in v})
    h = r.history(keys=["global_step", *keys], samples=600, pandas=True).dropna().sort_values("global_step")
    steps = h["global_step"].to_numpy()
    gn = np.stack([np.sqrt(sum(h[k].to_numpy() ** 2 for k in layer_keys[i])) for i in range(32)])  # [32, T]
    out[f"{name}/steps"], out[f"{name}/gn"] = steps, gn
    print(
        name,
        gn.shape,
        f"steps {steps.min()}..{steps.max()}",
        "median",
        np.round(np.median(gn, axis=1)[[0, 3, 15, 31]], 4),
    )
np.savez("/private/tmp/claude-501/s/462385201261/scratchpad/gnlayer/gn.npz", **out)
