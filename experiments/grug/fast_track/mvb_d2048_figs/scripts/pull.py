# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Full-resolution train CE, total grad norm and eval curves of mvb-d2048 runs 1-5 from W&B -> hist.npz."""

import numpy as np
import wandb

api = wandb.Api(timeout=120)
RUNS = ["mvb-d2048-1-mochi", "mvb-d2048-2-mxfp8", "mvb-d2048-3-belayarch", "mvb-d2048-4-belayopt", "mvb-d2048-5-simple"]
out = {}
for name in RUNS:
    r = api.runs("marin-community/marin_moe", filters={"display_name": name})[0]
    rows = [
        (x["global_step"], x["train/cross_entropy_loss"], x["grad/norm/total"])
        for x in r.scan_history(keys=["global_step", "train/cross_entropy_loss", "grad/norm/total"], page_size=20000)
    ]
    a = np.array(sorted({int(s): (s, l, g) for s, l, g in rows}.values()), dtype=np.float64)
    out[f"{name}/train"] = a
    pre = "eval_dropless" if name.endswith(("mochi", "mxfp8")) else "eval"
    ev = [
        (x["global_step"], x[f"{pre}/paloma/macro_loss"], x[f"{pre}/uncheatable_eval/macro_loss"])
        for x in r.scan_history(keys=["global_step", f"{pre}/paloma/macro_loss", f"{pre}/uncheatable_eval/macro_loss"])
    ]
    out[f"{name}/eval"] = np.array(sorted(ev), dtype=np.float64)
    print(name, a.shape, out[f"{name}/eval"].shape, flush=True)
np.savez("hist.npz", **out)
