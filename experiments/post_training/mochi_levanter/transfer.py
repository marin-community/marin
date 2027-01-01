# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish a native Hero or Snowball learner through SkyRL's expert-block groups, one process per GPU."""

import logging
import math
import time
from collections import defaultdict, deque
from dataclasses import asdict
from importlib.metadata import version

import jax
import torch
import torch.distributed as dist
from jax.sharding import Mesh
from levanter.models.snowball import SnowballLMHeadModel
from skyrl_train.weight_sync.expert_block.groups import Rendezvous, create_groups, destroy_groups, warm_groups
from skyrl_train.weight_sync.expert_block.nccl_runtime import nccl_runtime
from skyrl_train.weight_sync.expert_block.schedule import (
    WIRE_DTYPE_BYTES,
    DenseBroadcast,
    DenseSlice,
    ExpertBroadcast,
    ExpertEntry,
    Schedule,
    TrainerRank,
    from_wire,
)
from skyrl_train.weight_sync.expert_block.stream import InstallReport
from skyrl_train.weight_sync.expert_block.verify_weights import ReplayReport, ReplicaReport

from experiments.grug.moe_hero_ep.model import Transformer
from experiments.post_training.mochi_levanter.publication import (
    MAX_WIRE_BYTES,
    Projection,
    PublicationModel,
    expert_hidden_size,
    publication_arrays,
    publication_plan,
)


def _expert_entries(stage: Projection, rows: range) -> list[ExpertEntry]:
    matrix_bytes = math.prod(stage.shape[1:]) * WIRE_DTYPE_BYTES[stage.dtype]
    if matrix_bytes > MAX_WIRE_BYTES:
        raise ValueError(f"{stage.name} has an expert matrix larger than the publication budget")
    layer = stage.expert_layer
    assert layer is not None
    projection = stage.name.rsplit(".", 1)[1]
    return [ExpertEntry(f"{stage.name}.expert{i}", layer, 0, i, projection, matrix_bytes) for i in sorted(rows, key=str)]


def _dense_slices(stage: Projection, rows: range) -> list[DenseSlice]:
    width = math.prod(stage.shape[1:])
    limit = MAX_WIRE_BYTES // WIRE_DTYPE_BYTES[stage.dtype]
    size = len(rows) * width
    return [
        DenseSlice(
            stage.name, rows.start * width + offset, min(limit, size - offset), stage.dtype, stage.name, offset, 0
        )
        for offset in range(0, size, limit)
    ]


def _torch_device(device: jax.Device) -> torch.device:
    if device.platform == "cpu":
        return torch.device("cpu")
    if device.platform != "gpu":
        raise ValueError(f"Unsupported publication device: {device}")
    runtime = nccl_runtime(expected_version=version("nvidia-nccl-cu13"))
    logging.getLogger(__name__).info("Native rank %d loaded NCCL %s", jax.process_index(), runtime)
    return torch.device("cuda", device.local_hardware_id)


class _Sender[Model: PublicationModel]:
    """Send the authoritative Transformer with any pending query bias already applied.

    SkyRL pauses rollout, calls send_weights and verify with the same completed version,
    then resumes rollout. Each projection has one publication owner per slice, so there
    are no interchangeable data-parallel roots for the replica comparison.
    """

    def __init__(self, model: Model, mesh: Mesh):
        if len({device.process_index for device in mesh.devices.flat}) != mesh.size:
            raise ValueError("DLPack publication requires one learner process per device")
        self.mesh = mesh
        self.config = model.config
        self.plan = publication_plan(model, mesh)
        (self.rank,) = (i for i, device in enumerate(mesh.devices.flat) if device.process_index == jax.process_index())
        self.device = _torch_device(mesh.devices.flat[self.rank])
        self.experts: list[ExpertEntry] = []
        self.dense: list[DenseSlice] = []
        for stage in self.plan:
            rows = stage.local_rows(self.rank, mesh.size)
            if stage.expert:
                self.experts.extend(_expert_entries(stage, rows))
            else:
                self.dense.extend(_dense_slices(stage, rows))
        self.groups: dict[str, dist.ProcessGroup] = {}
        self.transfers: dict[str, list[ExpertBroadcast | DenseBroadcast]] = defaultdict(list)
        self.sent_version: int | None = None

    def inventory(self) -> tuple[dict]:
        """Describe this rank's canonical slices for SkyRL's schedule builder."""
        cfg = self.config
        row = {
            "trainer": asdict(TrainerRank(self.rank, 0, 0, self.rank)),
            "expert_parallel_size": self.mesh.size,
            "layers": list(range(cfg.num_layers)),
            "model": {
                "num_experts": cfg.num_experts,
                "hidden_size": cfg.hidden_dim,
                "expert_hidden_size": expert_hidden_size(cfg),
                "intermediate_size": cfg.intermediate_dim,
            },
            "experts": [asdict(entry) for entry in self.experts],
            "dense": [asdict(item) for item in self.dense],
        }
        return (row,)

    def trainer_init(self, init_info: dict) -> tuple[dict]:
        """Bind the same ordered transfer groups as the vLLM receiver."""
        if self.groups:
            raise RuntimeError("Publication is already prepared")
        plan = from_wire(Schedule, init_info["schedule"])
        experts = [item for item in plan.experts if item.root == self.rank]
        dense = [item for item in plan.dense if item.root == self.rank]
        if (
            plan.trainer_count != self.mesh.size
            or [item.entry for item in experts] != self.experts
            or list(dict.fromkeys(item.source for item in dense)) != self.dense
        ):
            raise ValueError("Scheduled sources differ from the local publication inventory")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        rendezvous = Rendezvous(**init_info["rendezvous"])
        self.groups = create_groups(self.rank, plan.groups, rendezvous, backend=init_info["backend"])
        try:
            warmup = warm_groups(self.rank, plan.groups, self.groups, self.device)
            for item in experts:
                self.transfers[item.entry.name.rsplit(".", 1)[0]].append(item)
            for item in dense:
                self.transfers[item.source.hf_name].append(item)
        except BaseException:
            self.shutdown()
            raise
        return ({"participant": self.rank, "warmup_seconds": warmup},)

    def send_weights(self, update_info: dict, *, model: Model, version: int) -> tuple[dict]:
        self.sent_version = None
        report = self._send(update_info["version"], model, version)
        self.sent_version = version
        return (asdict(report),)

    def verify(self, update_info: dict, *, model: Model, version: int) -> tuple[dict]:
        """Repeat every transfer for the receiver's full installed-byte comparison."""
        if self.sent_version != version:
            raise ValueError(f"Last sent version {self.sent_version} differs from learner {version}")
        return self.compare_loaded(update_info, model=model, version=version)

    def compare_loaded(self, update_info: dict, *, model: Model, version: int) -> tuple[dict]:
        """Compare a loaded export or a completed transfer against the current native policy."""
        self._send(update_info["version"], model, version)
        # Count each local source once, regardless of how many receivers it feeds.
        source_bytes = sum(entry.nbytes for entry in self.experts) + sum(item.nbytes for item in self.dense)
        return (
            {
                "replay": asdict(ReplayReport(self.rank, version, 0, 0, 0)),
                "replicas": asdict(ReplicaReport(self.rank, version, 0, 0, source_bytes=source_bytes)),
            },
        )

    @torch.no_grad()
    def _send(self, requested: int, model: Model, version: int) -> InstallReport:
        if not self.groups:
            raise RuntimeError("Prepare the publication groups before syncing")
        if requested != version or model.config != self.config:
            raise ValueError(f"Expected the prepared model at version {requested}, got learner version {version}")
        started = time.perf_counter()
        experts_done = None
        wire_bytes = 0
        # External DLPack memory is owned by JAX. Hold each view until Torch's stream
        # has passed the NCCL read, while allowing the next JAX projection to overlap.
        pending: deque[tuple[torch.cuda.Event, torch.Tensor]] = deque()
        try:
            for stage, array in publication_arrays(model, self.mesh, self.plan):
                if not stage.expert and experts_done is None:
                    while pending:
                        pending[0][0].synchronize()
                        pending.popleft()
                    experts_done = time.perf_counter()
                items = self.transfers.get(stage.name)
                if not items:
                    continue
                (shard,) = array.addressable_shards
                alias = torch.from_dlpack(shard.data)
                if alias.device != self.device:
                    raise RuntimeError(f"Invalid DLPack storage for {stage.name} on {self.device}")
                data = alias.contiguous()
                first = stage.local_rows(self.rank, self.mesh.size).start
                for item in items:
                    if isinstance(item, ExpertBroadcast):
                        wire = data[item.entry.expert - first].view(-1)
                    else:
                        wire = data.view(-1).narrow(0, item.source.source_offset, item.source.numel)
                    dist.broadcast(wire, src=0, group=self.groups[item.group])
                    wire_bytes += wire.nbytes
                if self.device.type == "cuda":
                    pending.append((torch.cuda.current_stream(self.device).record_event(), alias))
                    if len(pending) == 2:
                        pending[0][0].synchronize()
                        pending.popleft()
        finally:
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
        finished = time.perf_counter()
        assert experts_done is not None
        return InstallReport(
            self.rank,
            version,
            len(self.experts),
            wire_bytes,
            finished - started,
            experts_done - started,
            finished - experts_done,
        )

    def shutdown(self) -> tuple[dict]:
        destroy_groups(self.groups)
        self.transfers.clear()
        self.sent_version = None
        return ({"participant": self.rank},)


class HeroSender(_Sender[Transformer]):
    """Publish Hero projections, including optional latent experts and convolution weights."""


class SnowballSender(_Sender[SnowballLMHeadModel]):
    """Publish the learner's Snowball parameters with FP32 routing weights and bias."""
