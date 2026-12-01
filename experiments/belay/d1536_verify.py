"""Online tracking and durable receipts for the d1536 pair."""

import json
import math
import os
from pathlib import Path

import fsspec
import jax
import wandb
from levanter.tracker.wandb import WandbTracker

_final = {}


def write(path, obj):
    with fsspec.open(os.environ["BELAY_PAIR_STORE"] + "/" + path, "w") as f:
        json.dump(obj, f)


def require_bounded_allocator():
    """Refuse a preloaded jemalloc that never returns freed pages: it kept every save's staging buffers, so host RSS grew
    ~28 GiB per save and the d1536 arms were OOMKilled at the 1 TiB pod limit after ~37 saves (probes r13827-r13830)."""
    with open("/proc/self/maps") as f:
        jemalloc = any("jemalloc" in line for line in f)
    with open("/proc/self/environ", "rb") as f:  # the environment at exec, which jemalloc read
        env = dict(kv.split("=", 1) for kv in f.read().decode(errors="replace").split("\0") if "=" in kv)
    conf = env.get("MALLOC_CONF", "")
    if jemalloc and ("dirty_decay_ms:-1" in conf or "muzzy_decay_ms:-1" in conf):
        raise RuntimeError(f"jemalloc keeps freed pages forever (MALLOC_CONF={conf}); host RSS would grow every save")


def require_online(config):
    require_bounded_allocator()
    if jax.process_count() != 4 or jax.device_count() != 32 or any("H100" not in d.device_kind for d in jax.devices()):
        raise RuntimeError("Expected four processes and 32 H100 GPUs")
    if jax.process_index() == 0:
        r = wandb.run
        if r is None or r.settings.mode != "online" or not r.url:
            raise RuntimeError("Online W&B required before training")
        r.config.update(
            {
                "issue_url": os.environ["BELAY_PAIR_ISSUE"],
                "task_revision": os.environ["BELAY_PAIR_REVISION"],
                "recipe": os.environ["BELAY_PAIR_VARIANT"],
                "seed": 0,
                "resolved_steps": config.trainer.trainer.num_train_steps,
            }
        )
        r.log({"preflight/online": 1}, step=0)
        _final["tracking_url"] = r.url
        write(
            f"attempts/{r.id}.json",
            {
                "tracking_url": r.url,
                "iris_task": os.environ.get("IRIS_TASK_ID"),
                "variant": os.environ["BELAY_PAIR_VARIANT"],
                "historical_reference": "r13788",
            },
        )
        print("ONLINE_TRACKING", r.url, flush=True)


def restored_receipt(step):
    if jax.process_index() == 0:
        step = int(step)
        if os.environ.get("BELAY_HISTORICAL_RESTORE_EXPECTED") and step < 1:
            raise RuntimeError("Expected a nonzero checkpoint from this run")
        write(
            f"attempts/{wandb.run.id}-restore.json",
            {"step": step, "fresh": step == 0, "data_start_step": step, "seed": 0},
        )
        print("TRAINING_START_STEP", step, flush=True)


def install_logging():

    orig = WandbTracker.log

    def record(self, metrics, *, step, commit=None):
        orig(self, metrics, step=step, commit=commit)
        if jax.process_index() != 0 or step is None:
            return
        root = Path(os.environ["LOOP_RUN_DIR"])
        if "train/loss" in metrics:
            i = int(step)
            loss = float(metrics["train/loss"])
            with (root / "loss.jsonl").open("a") as f:
                print(json.dumps({"step": i, "loss": loss, "wandb_id": self.run.id}), file=f)
            if i < 5 or i % 100 == 0:
                with (root / "progress.jsonl").open("a") as f:
                    print(
                        json.dumps(
                            {
                                "fraction": (i + 1) / 35568,
                                "metrics": {"step": i, "train_loss": loss, "tracking_url": self.run.url},
                            }
                        ),
                        file=f,
                    )
                print(f"TRAIN_LOSS step={i} loss={loss} url={self.run.url}", flush=True)
        if "eval/paloma/macro_loss" in metrics:
            _final["validation_loss"] = float(metrics["eval/paloma/macro_loss"])

    WandbTracker.log = record


def result():
    if not math.isfinite(_final.get("validation_loss", math.nan)):
        raise RuntimeError("Missing final Paloma macro loss")
    receipt = {
        "done": True,
        "metrics": {"validation_loss": _final["validation_loss"], "seed": 0, "train_steps": 35568},
        "tracking_url": _final["tracking_url"],
    }
    write("paired-final.json", receipt)
    (Path(os.environ["LOOP_RUN_DIR"]) / "result.json").write_text(json.dumps(receipt))
