"""Single-tray, full-schedule checkpoint continuity for the GB200 AdamW experiment."""
import hashlib
import json
import os

import jax
import numpy as np
from experiments.belay_loop.speedrun_arm import read_json, write_json, store, run_dir


def fingerprint(tree):
    h = hashlib.sha256()
    for leaf in jax.tree.leaves(tree):
        a = np.asarray(jax.device_get(leaf))
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def location(name):
    return store() + "/keep/radial-" + name + ".json"


def check_start(state, run_id, seed, steps):
    step = int(state.step)
    required = read_json(location("saved"))
    identity = dict(seed=seed, steps=steps, source=os.environ["LOOP_SOURCE_COMMIT"],
                    decay=os.environ["RADIAL_ADAMW_DECAY"], key=os.environ["LOOP_RUN_ID"])
    if os.getenv("MUONHT"):
        identity["muonht"] = os.environ["MUONHT"]
    if required and (identity != required["identity"] or step < required["step"]):
        raise RuntimeError("Required compatible training checkpoint was not restored")
    if "RA19_RESUME_PARENT" in os.environ:
        lineage = read_json(location("migration"))
        if (not lineage or lineage["parent"] != os.environ["RA19_RESUME_PARENT"]
                or (not required and step != lineage["step"]) or step < lineage["step"]):
            raise RuntimeError("Migration did not restore required checkpoint")
        if not required:
            os.environ["RA19_SAVE_AFTER_RESTORE"] = str(step + 1)
    proof = read_json(location("reference"))
    passed = read_json(location("passed"))
    if proof and not passed and (step != 4 or fingerprint(state) != proof["at4"]):
        raise RuntimeError("Step 4 checkpoint did not reproduce the complete reference state")
    record = dict(run=run_id, restored_step=step, identity=identity,
                  previous=read_json(location("latest")))
    write_json(location("attempt-"+run_id), record)
    write_json(location("latest"),dict(run=run_id, start=step))
    print("RA19_ATTEMPT", json.dumps(record),flush=True)
    return identity, proof, passed


def request_rolling(checkpointer):
    # The replay save must be synchronous, but force=True would pin it permanently.
    from levanter.checkpoint import CheckpointRetention

    checkpointer.request_checkpoint(CheckpointRetention.TEMPORARY)


def after_step(context, state, checkpointer, batch, loss, run_id):
    identity, proof, passed = context
    step = int(state.step)
    verify = os.environ.get("RA19_VERIFY") == "1" and not passed
    if step == 4 or step == int(os.environ.get("RA19_SAVE_AFTER_RESTORE", "-1")):
        request_rolling(checkpointer)
        checkpointer.on_step(tree=state, step=step)
        checkpointer.wait_until_finished()
        marker = dict(identity=identity, step=step, run=run_id)
        if step == 4 and verify:
            marker["at4"] = fingerprint(state)
        write_json(location("saved"),marker)
        print("RA19_SAVED", step, flush=True)
    elif step != 5 or not verify:
        checkpointer.on_step(tree=state, step=step)
        if checkpointer._last_save_step == step:
            checkpointer.wait_until_finished()
            write_json(location("saved"), dict(identity=identity, step=step, run=run_id))
            print("RA19_SAVED", step, flush=True)
    if step != 5 or not verify:
        return False
    at4 = read_json(location("saved"))["at4"]
    receipt = dict(at4=at4, at5=fingerprint(state), batch=fingerprint(batch), loss=loss)
    if proof and any(proof[k]!=receipt[k] for k in ("at4","batch","loss")):
        raise RuntimeError("Restoration, next batch or loss mismatch")
    write_json(location("step5-"+run_id),receipt)
    receipt["control"]=compare_control(state,loss)
    if proof is None:
        write_json(location("reference"),receipt)
        print("RA19_REFERENCE",receipt,flush=True)
        return True
    receipt["bitwise_next"]=proof["at5"]==receipt["at5"]
    if any(proof[k]!=receipt[k] for k in ("at4","batch","loss")):
        raise RuntimeError(f"Resume divergence {proof} vs {receipt}")
    write_json(location("passed"),dict(receipt, run=run_id))
    (run_dir()/"continuation.json").write_text(json.dumps(receipt))
    print("RA19_VERIFIED",receipt,flush=True)
    return False

# The checkpoint itself, data and loss must match exactly. Bound roundoff on
# the NEXT execution by controls run without restoring or changing the inputs.
def snapshot(leaves):
    return [np.array(x,copy=True) for x in jax.device_get(leaves)]


def distance(a,b):
    if a.dtype!=b.dtype or a.shape!=b.shape:
        raise RuntimeError("Mismatch in replay leaf type")
    if a.dtype.kind in "iub":
        if not np.array_equal(a,b):
            raise RuntimeError("Integer state mismatch")
        return [0.,0.]
    if np.array_equal(a,b) and np.isfinite(a).all():
        return [0.,0.]
    a=a.astype(np.float64)
    delta=a-b.astype(np.float64)
    if not np.isfinite(delta).all():
        raise RuntimeError("Nonfinite replay difference")
    return [float(np.sqrt(np.sum(delta**2)/max(np.sum(a*a),1.e-60))),float(np.max(np.abs(delta)))]


def repeat_controls(train_step,leaves,batch):
    import fsspec
    # Run identical inputs through the SAME executable. Copies are donated,
    # never the original state. Leave the actual training trajectory untouched.
    bound=None
    for i in range(16):
        out,metrics,_=train_step(jax.tree.map(lambda x:x.copy(), leaves),batch)
        value=float(jax.device_get(metrics["train/loss"]))
        other=snapshot(out)
        if i==0:
            ref=other
            loss=value
            bound=np.zeros((len(ref),2))
        else:
            if value!=loss:
                raise RuntimeError("Control forward pass was not deterministic")
            bound=np.maximum(bound,[distance(x,y) for x,y in zip(ref,other,strict=True)])
        del other,out,metrics
        if (i+1)%4==0:
            print("RA19_CONTROL_SAMPLES",i+1,bound.max(axis=0),flush=True)
    with fsspec.open(store()+"/keep/radial-control.bin","wb") as f:
        for x in ref:
            f.write(x.tobytes())
    info=dict(bound=bound.tolist(),loss=loss,control=fingerprint(ref))
    write_json(location("control"),info)
    print("RA19_CONTROL",bound.max(axis=0),flush=True)


def compare_control(state,loss):
    import fsspec
    info=read_json(location("control"))
    if loss!=info["loss"]:
        raise RuntimeError("Replayed loss differs from control")
    bound=np.array(info["bound"])
    data=snapshot(jax.tree.leaves(state))
    ref=[]
    with fsspec.open(store()+"/keep/radial-control.bin","rb") as f:
        for x in data:
            ref.append(np.frombuffer(f.read(x.nbytes),dtype=x.dtype).reshape(x.shape))
    if fingerprint(ref)!=info["control"]:
        raise RuntimeError("Damaged reference")
    diff=np.asarray([distance(a,b) for a,b in zip(ref,data,strict=True)])
    # Each tensor must be within 3x worst same-process variability in
    # BOTH relative L2 and L-infinity. Also cap relative L2 independently.
    bad=np.flatnonzero(np.any(diff>3*bound,axis=1) | (diff[:,0]>0.01))
    result=dict(max_rel=float(diff[:,0].max()),max_abs=float(diff[:,1].max()),
                control_max=bound.max(axis=0).tolist(),mismatches=int(len(bad)),
                varying=int(np.sum(diff[:,0]>0)),leaves=len(diff))
    write_json(location("comparison-"+str(os.getpid())+"-"+fingerprint(data)[:16]),
               dict(result=result,per_tensor=diff.tolist(),bad=bad.tolist()))
    print("RA19_COMPARE",result,flush=True)
    if len(bad):
        print("RA19_BAD",[(int(j),data[j].shape,bound[j].tolist(),diff[j].tolist()) for j in bad[:10]],flush=True)
        raise RuntimeError("Next state outside same-process GPU control envelope")
    return result


def logging_migration(sub, seed, steps):
    """Only these three old-code d768 arms can seed an independent batched-logging run."""
    parent = os.environ["RA19_RESUME_PARENT"]
    wd = os.environ["RADIAL_ADAMW_DECAY"]
    parents = {"0.3": "r14434", "0.03": "r14435", "0.1": "r14436"}
    label = f"d768-nonsi-tld-hlw-d768-m1-r1-i2.82843-tair-02fe675f-el4-raw{wd}-s0"
    if (parents.get(wd) != parent or sub != label or (seed, steps) != (0, 30389)
            or os.environ["RA19_VERIFY"] != "0"):
        raise RuntimeError("Unexpected logging migration recipe")
    previous = read_json(location("migration"))
    if read_json(location("saved")):
        if not previous or previous["parent"] != parent:
            raise RuntimeError("Missing migration lineage")
        return previous, None
    prefix = "s3://marin-us-east-04a/kaiyuew/research-loop/rloop-f3bf988a-" + parent
    receipt = read_json(prefix+"/keep/radial-saved.json")
    expected = dict(seed=seed, steps=steps, source="92618ed9d790e3c12fcb47124a5d7918281f4983",
                    decay=wd, key=parent)
    if not receipt or receipt["identity"] != expected or not receipt["run"].startswith("ra"+parent):
        raise RuntimeError("Missing or incompatible parent checkpoint")
    step = receipt["step"]
    if not (15000 <= step < steps) or (previous and step < previous["step"]):
        raise RuntimeError("Parent step missing or regressed")
    root = f"{prefix}/{sub}"
    path = f"{root}/checkpoints-tmp/step-{step}"
    meta = read_json(path+"/metadata.json")
    if not meta or meta["step"] != step or not meta["is_temporary"]:
        raise RuntimeError("Missing completed parent checkpoint")
    migration = dict(parent=parent, step=step, checkpoint=path, receipt=receipt, metadata=meta)
    write_json(location("migration"),migration)
    write_json(location("migration-"+str(step)),migration)
    print("RA19_MIGRATE",json.dumps(migration),flush=True)
    return migration, root
