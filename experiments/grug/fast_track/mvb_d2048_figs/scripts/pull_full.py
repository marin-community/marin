# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import wandb

api = wandb.Api(timeout=180)
out = {}
for n in [
    "mvb-d2048-1-mochi",
    "mvb-d2048-2-mxfp8",
    "mvb-d2048-3-belayarch",
    "mvb-d2048-4-belayopt",
    "mvb-d2048-5-simple",
]:
    r = [x for x in api.runs("marin-community/marin_moe", filters={"display_name": n})][0]
    L = {int(x["_step"]): x["train/loss"] for x in r.scan_history(keys=["_step", "train/loss"], page_size=5000)}
    G = {
        int(x["_step"]): x["grad/norm/total"] for x in r.scan_history(keys=["_step", "grad/norm/total"], page_size=5000)
    }
    out[n + "/loss"] = np.array(sorted(L.items()), dtype=float)
    out[n + "/grad"] = np.array(sorted(G.items()), dtype=float)
    print(n, len(L), len(G), flush=True)
np.savez("full_step.npz", **out)
