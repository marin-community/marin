"""Final AttnRes readout query of runs 5, 6 and 6b: param/grad norm, logged (effective) norm, readout entropy and
weights per source -> final_query.npz."""
import numpy as np, wandb
api = wandb.Api(timeout=180)
K = ["params/norm/attn_res_query_final", "grad/norm/attn_res_query_final", "train/attn_res/query_norm_g64",
     "train/attn_res/final_entropy", "train/attn_res/final_max_weight",
     *[f"train/attn_res/w_g64_b{i:02d}" for i in range(8)], "train/attn_res/w_g64_p"]
out = {}
for n in ["mvb-d2048-5-simple", "mvb-d2048-6-sqrtd", "mvb-d2048-6b-pesafe"]:
    r = api.runs("marin-community/marin_moe", filters={"display_name": n})[0]
    rows = {}
    for x in r.scan_history(keys=["_step", *K], page_size=5000):
        rows[int(x["_step"])] = [x[k] for k in K]
    a = np.array([[s, *v] for s, v in sorted(rows.items())], dtype=float)
    out[n] = a
    print(n, a.shape, a[-1, :6].round(4))
np.savez("/private/tmp/claude-501/s/462385201261/scratchpad/mvbfigs/final_query.npz", keys=np.array(K), **out)
