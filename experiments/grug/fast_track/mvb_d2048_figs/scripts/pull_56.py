"""Every-step train/loss + grad norm and eval curves of runs 5, 6 and 6b; merged into full_step.npz / hist.npz.
Run 6 is stitched: run 6 through step 14,600 (the checkpoint 6b starts from), 6b after."""
import numpy as np, wandb
D = "/private/tmp/claude-501/s/462385201261/scratchpad/mvbfigs/"
api = wandb.Api(timeout=180)
def run(n): return [x for x in api.runs("marin-community/marin_moe", filters={"display_name": n})][0]
def every_step(r, key):
    return {int(x["_step"]): x[key] for x in r.scan_history(keys=["_step", key], page_size=5000)}
def hist(r):
    rows = r.scan_history(keys=["global_step", "train/cross_entropy_loss", "grad/norm/total"], page_size=20000)
    t = {int(x["global_step"]): (x["global_step"], x["train/cross_entropy_loss"], x["grad/norm/total"]) for x in rows}
    ev = {int(x["global_step"]): (x["global_step"], x["eval/paloma/macro_loss"], x["eval/uncheatable_eval/macro_loss"])
          for x in r.scan_history(keys=["global_step", "eval/paloma/macro_loss", "eval/uncheatable_eval/macro_loss"])}
    return t, ev
full, h = dict(np.load(D + "full_step.npz")), dict(np.load(D + "hist.npz"))
CUT = 14600
parts = {}
for n in ["mvb-d2048-5-simple", "mvb-d2048-6-sqrtd", "mvb-d2048-6b-pesafe"]:
    r = run(n)
    parts[n] = (every_step(r, "train/loss"), every_step(r, "grad/norm/total"), *hist(r))
    print(n, {k: len(v) for k, v in zip(("L", "G", "T", "E"), parts[n])}, flush=True)
def put(name, L, G, T, E):
    full[name + "/loss"] = np.array(sorted(L.items()), dtype=float)
    full[name + "/grad"] = np.array(sorted(G.items()), dtype=float)
    h[name + "/train"] = np.array(sorted(T.values()), dtype=float)
    h[name + "/eval"] = np.array(sorted(E.values()), dtype=float)
put("mvb-d2048-5-simple", *parts["mvb-d2048-5-simple"])
a, b = parts["mvb-d2048-6-sqrtd"], parts["mvb-d2048-6b-pesafe"]
put("mvb-d2048-6-sqrtd", *[{**{k: v for k, v in x.items() if k <= CUT}, **{k: v for k, v in y.items() if k > CUT}} for x, y in zip(a, b)])
np.savez(D + "full_step.npz", **full); np.savez(D + "hist.npz", **h)
for n in ["mvb-d2048-5-simple", "mvb-d2048-6-sqrtd"]:
    print(n, full[n + "/loss"][-1], h[n + "/eval"][-3:].round(4).tolist())
