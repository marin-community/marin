"""Levanter W&B transport. A new online run on the authenticated controller for each process."""
import json
import os
import time
from pathlib import Path
import fsspec

ROOT = "s3://marin-us-east-04a/kaiyuew/research-loop/ra19-events"

class Updates:
    def __init__(self, parent, kind):
        self.parent, self.kind = parent, kind

    def update(self, data, **kwargs):
        if self.kind == "summary" and "throughput/mfu_sample_count" in data and all(
            k.startswith("throughput/") for k in data
        ):
            # MFU is a rolling summary emitted on every step. Keep every snapshot
            # in the durable event stream, refresh W&B with the last one per batch.
            self.parent.mfu.append(dict(data))
            if len(self.parent.mfu) >= 26:
                self.parent.flush()
            return
        self.parent.emit({self.kind: data})

class OnlineRun:
    offline = False

    def __init__(self, uid, config):
        self.id, self.i, self.step, self.buffer = uid, 0, 0, {}
        self.mfu = []
        self.config, self.summary = Updates(self,"config"), Updates(self,"summary")
        self.fs, self.key = fsspec.core.url_to_fs(f"{ROOT}/{uid}/")
        self.key = self.key.rstrip("/") + "/"
        self.local = Path(os.environ["LOOP_RUN_DIR"],uid+".jsonl")
        self.emit({"init":dict(config,source=os.environ["LOOP_SOURCE_COMMIT"],arm=os.environ["LOOP_RUN_ID"],
                                attempt=os.getenv("IRIS_ATTEMPT_UID"),issue="marin-community/marin#11785")})
        self.url = self.ack("ready")["url"]
        print("W&B online:", self.url, flush=True)

    def ack(self, label):
        while True:
            try:
                msg=json.loads(self.fs.cat(self.key+label))
                if msg["id"] != self.id or msg.get("error"):
                    raise RuntimeError("online W&B relay failed")
                return msg
            except FileNotFoundError:
                time.sleep(0.25 if label.startswith("confirmed-") else 3)

    def emit(self, obj):
        row=json.dumps(obj,default=str)
        with self.local.open("a") as f:
            f.write(row+"\n")
        self.fs.pipe(self.key+f"{self.i:07d}",row.encode())
        self.i+=1
        if self.i%10==0:
            self.ack(f"confirmed-{self.i}")

    def log(self, data, step=None, commit=None):
        step=self.step if step is None else int(step)
        for k,v in data.items():
            try:
                self.buffer.setdefault(step,{})[k]=float(v)
            except (TypeError, ValueError):
                continue
        self.step=step
        if len(self.buffer)>=26 or (step<6 and "train/loss" in data) or any(k.startswith("eval/") for k in data):
            self.flush()

    def flush(self):
        if self.buffer or self.mfu:
            event = {"rows": self.buffer}
            if self.mfu:
                event.update(summary=self.mfu[-1], mfu_summaries=self.mfu)
            self.emit(event)
            self.buffer = {}
            self.mfu = []

    def log_artifact(self,path,**kwargs):
        if Path(path).suffix not in (".yaml",".yml"):
            raise ValueError("Only trainer YAML supported")
        self.emit({"yaml":Path(path).read_text()})

    def finish(self):
        self.flush()
        self.emit({"end":True})
        self.ack("done")

def install(config):
    from levanter.tracker.wandb import WandbConfig, WandbTracker
    gang = os.getenv("RA19_GANG") == "1"
    if gang:
        from experiments.belay_loop.radial_gang import install_ids
        install_ids()

    def start(self,run_id):
        if gang:
            import jax
            from levanter.tracker.tracker import NoopTracker
            if jax.process_index() != 0:
                # The single global tracker is owned by process zero.
                return NoopTracker()
        return WandbTracker(OnlineRun(run_id, config))
    WandbConfig.init=start
