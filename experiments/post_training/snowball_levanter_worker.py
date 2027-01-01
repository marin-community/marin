# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Snowball learner entry point for SkyRL expert-block transfers, one process per device.

Set LearnerProcess.runtime_module to experiments.post_training.snowball_levanter_worker
in the native environment with Torch and skyrl_train available. Only the schedule and
per-rank reports cross the control pipe. Torch reads the learner shards in this process.
"""

from marin.rl.levanter_worker_runtime import NativePolicyRuntime, run_learner_process

from experiments.post_training.mochi_levanter.transfer import SnowballSender


class PublishingSnowballRuntime(NativePolicyRuntime):
    def __init__(self):
        super().__init__()
        self.sender: SnowballSender | None = None

    def _shutdown_sender(self) -> dict:
        if self.sender is None:
            return {}
        sender, self.sender = self.sender, None
        (report,) = sender.shutdown()
        return report

    def close(self) -> None:
        try:
            self._shutdown_sender()
        finally:
            super().close()

    def dispatch(self, method: str, payload: dict):
        if method == "publication":
            return self.publish(payload["method"], payload["args"])
        # A restore can replace the weights without changing the numeric version.
        if method in ("train", "load_checkpoint") and self.sender is not None:
            self.sender.sent_version = None
        return super().dispatch(method, payload)

    def publish(self, method: str, args: list) -> dict:
        """Perform one collective against the current policy and return this rank's reply."""
        if method == "shutdown":
            return self._shutdown_sender()
        if self.trainer is None or self.state is None:
            raise RuntimeError("Initialize the learner before publication")
        if self.sender is None:
            self.sender = SnowballSender(self.state.model, self.trainer.device_mesh)
        match method:
            case "inventory":
                (report,) = self.sender.inventory()
            case "trainer_init":
                (report,) = self.sender.trainer_init(*args)
            case "send_weights":
                (report,) = self.sender.send_weights(*args, model=self.state.model, version=self.version)
            case "verify":
                (report,) = self.sender.verify(*args, model=self.state.model, version=self.version)
            case _:
                raise ValueError(f"Unknown expert-block operation {method}")
        return report


if __name__ == "__main__":
    run_learner_process(PublishingSnowballRuntime())
