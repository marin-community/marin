"""Four-tray radial AdamW. No rank may train past a failed replay."""
import hashlib
import os

import jax
from jax.experimental import multihost_utils as multi
import numpy as np

from experiments.belay_loop.speedrun_arm import read_json, write_json, store, primary, task_index
from experiments.belay_loop.radial_resume import location, request_rolling
from experiments.grug.checkpointing import restore_grug_state_from_checkpoint

PARENTS = {
    "r14443": (20023, "0e691ccaf83ad10502820b93fd906575ec4ceeb3"),
    "r14445": (35568, "1152e2786eb70dcb96a3bdf2785fc38cbb151cfc"),
}


def install_ids():
    # The trainer initializes JAX immediately before picking its run ID. The
    # launcher generates a fresh UUID per process; share rank zero's UUID.
    from levanter.trainer import TrainerConfig
    original = TrainerConfig._maybe_set_id

    def common_id(self):
        local_id = original(self)
        if jax.process_count() != 4 or jax.device_count() != 16 or jax.process_index() != task_index():
            raise RuntimeError("Unexpected JAX rank or topology on GB200")
        shared = multi.broadcast_one_to_all(np.frombuffer(local_id.encode(), dtype=np.uint8).copy())
        self.id = np.asarray(shared).tobytes().decode()
        return self.id

    TrainerConfig._maybe_set_id = common_id


def source_info(parent, tag, seed, steps):
    n, commit = PARENTS[parent]
    if (steps, seed, os.environ["RADIAL_ADAMW_DECAY"]) != (n, 0, "0.1"):
        raise RuntimeError("Unexpected source configuration")
    base = "s3://marin-us-east-04a/kaiyuew/research-loop/rloop-f3bf988a-" + parent
    receipt = read_json(base + "/keep/radial-saved.json")
    identity = dict(seed=seed, steps=n, source=commit, decay="0.1", key=parent)
    if (not receipt or receipt["identity"] != identity or not receipt["run"].startswith("ra" + parent)
            or not 0 < receipt["step"] < n - 2):
        raise RuntimeError("Required source checkpoint absent, incompatible, or already completing")
    step = receipt["step"]
    for name in ("checkpoints-tmp", "checkpoints"):
        path = f"{base}/{tag}/{name}/step-{step}"
        meta = read_json(path + "/metadata.json")
        if meta and meta.get("step") == step:
            return dict(parent=parent, step=step, checkpoint=path, receipt=receipt, metadata=meta)
    raise RuntimeError("Missing committed source metadata")


def prepare(trainer, run_id):
    parent = os.environ.get("RA19_TRAY_PARENT")
    tag = os.environ["RA19_GANG_TAG"]
    if primary():
        own = read_json(location("saved"))
        old = read_json(location("migration"))
        if parent:
            if not own:
                new = source_info(parent, tag, trainer.seed, trainer.num_train_steps)
                if old and new["step"] < old["step"]:
                    raise RuntimeError("Regressed source step")
                write_json(location("migration-" + run_id), new)
                write_json(location("migration"), new)
            elif not old or old["parent"] != parent:
                raise RuntimeError("Lost source lineage")
        elif old or not (
            trainer.num_train_steps == 35568
            or (trainer.num_train_steps == 20023 and os.getenv("ADAM_ALIGN") == "muonc")
        ):
            raise RuntimeError("Original D1280 requires a parent. Fresh gangs must have their own lineage.")
    multi.sync_global_devices("radial-source-selected")
    source = read_json(location("migration")) if parent else None
    saved = read_json(location("saved"))
    paths = trainer.checkpoint_search_paths(run_id)
    if parent and not saved:
        paths = [*paths, source["checkpoint"]]
    return paths, True if saved or parent else None, source


def start(state, run_id, trainer, source):
    step = int(state.step)
    parent_step = source["step"] if source else 0
    identity = dict(seed=trainer.seed, steps=trainer.num_train_steps, source=os.environ["LOOP_SOURCE_COMMIT"],
                    decay=os.environ["RADIAL_ADAMW_DECAY"], key=os.environ["LOOP_RUN_ID"], tasks=4)
    saved = read_json(location("saved"))
    if step < parent_step or (saved and (saved["identity"] != identity or step < saved["step"])):
        raise RuntimeError("Incomplete or incompatible gang restore")
    passed = read_json(location("gang-passed"))
    if passed and (passed["identity"] != identity or step < passed["checkpoint_step"]):
        raise RuntimeError("Stale gang replay receipt")
    if primary():
        record = dict(run=run_id, restored_step=step, identity=identity, previous=read_json(location("latest")),
                      parent_step=parent_step)
        write_json(location("attempt-" + run_id), record)
        write_json(location("latest"), dict(run=run_id, start=step))
        print("RA19_GANG_START", record, flush=True)
    multi.sync_global_devices("radial-start")
    return dict(identity=identity, run=run_id, start=step, verify=not passed, parent_step=parent_step)


def save(audit, state, checkpointer):
    step = int(state.step)
    if audit["verify"] and step == audit["start"] + 1:
        request_rolling(checkpointer)
    checkpointer.on_step(tree=state, step=step)
    if checkpointer._last_save_step == step:
        checkpointer.wait_until_finished()
        multi.sync_global_devices(f"radial-saved-{step}")
        if primary():
            write_json(location("saved"), dict(identity=audit["identity"], step=step, run=audit["run"]))
            print("RA19_GANG_SAVED", step, flush=True)
        multi.sync_global_devices(f"radial-receipt-{step}")


def digest(tree):
    """Visit all local shards, including every replica. Never materialize a global model on a host."""
    h = hashlib.sha256()
    for leaf in jax.tree.leaves(tree):
        if isinstance(leaf, jax.Array):
            for shard in leaf.addressable_shards:
                a = np.asarray(shard.data)
                h.update(str((a.shape, a.dtype, shard.index)).encode())
                h.update(np.ascontiguousarray(a).view(np.uint8))
        else:
            h.update(str(leaf).encode())
    return h.hexdigest()


def replay(audit, state, step_fn, batch, loader, trainer, mesh):
    """Take the uninterrupted next step, discard it, then reload the full state and data cursor."""
    step = int(state.step)
    before, batch_hash = digest(state), digest(batch)
    # The compiled executable donates its inputs. Build only a shape template here.
    shapes = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=a.sharding) if isinstance(a, jax.Array) else a, state)
    reference, metrics, watches = step_fn(jax.tree.leaves(state), batch)
    expected = float(jax.device_get(metrics["train/loss"]))
    jax.block_until_ready(reference)
    del reference, metrics, watches
    path = f"{trainer.checkpointer.temporary_base_path}/step-{step}"
    restored = restore_grug_state_from_checkpoint(
        shapes, checkpoint_search_paths=[path], load_checkpoint_setting=True, allow_partial=False, mesh=mesh)
    if digest(restored) != before or int(restored.step) != step:
        raise RuntimeError("Gang checkpoint failed shard-by-shard state replay")
    fresh_iterator = loader.iter_from_step(step)
    fresh = next(fresh_iterator)
    if digest(fresh) != batch_hash or not np.isfinite(expected):
        raise RuntimeError("Gang data replay or control loss failed")
    del fresh_iterator
    audit["replay"] = dict(checkpoint_step=step, state_hash=before, batch_hash=batch_hash, control_loss=expected)
    return restored, fresh


def check_loss(audit, metrics):
    proof = audit.pop("replay")
    actual = float(jax.device_get(metrics["train/loss"]))
    if not np.isfinite(actual) or abs(proof["control_loss"] - actual) > 1e-5:
        raise RuntimeError("Gang next loss differed from uninterrupted continuation")
    proof.update(replayed_loss=actual, process=jax.process_index(), run=audit["run"])
    write_json(location(f"gang-replay-{audit['run']}-{jax.process_index()}"), proof)
    multi.sync_global_devices("radial-replayed")
    if primary():
        write_json(location("gang-passed"), dict(proof, identity=audit["identity"], parent_step=audit["parent_step"]))
        print("RA19_GANG_VERIFIED", proof, flush=True)
    audit["verify"] = False
    multi.sync_global_devices("radial-qualified")

