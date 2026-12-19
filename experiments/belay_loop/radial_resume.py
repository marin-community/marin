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
    if required and (identity != required["identity"] or step < required["step"]):
        raise RuntimeError("Required compatible training checkpoint was not restored")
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


def after_step(context, state, checkpointer, batch, loss, run_id):
    identity, proof, passed = context
    step = int(state.step)
    verify = os.environ.get("RA19_VERIFY") == "1" and not passed
    if step == 4:
        checkpointer.on_step(tree=state, step=step, force=True)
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
    if proof is None:
        write_json(location("reference"),receipt)
        print("RA19_REFERENCE",receipt,flush=True)
        return True
    if proof != receipt:
        raise RuntimeError(f"Resume divergence {proof} vs {receipt}")
    write_json(location("passed"),dict(receipt, run=run_id))
    (run_dir()/"continuation.json").write_text(json.dumps(receipt))
    print("RA19_VERIFIED",receipt,flush=True)
    return False
