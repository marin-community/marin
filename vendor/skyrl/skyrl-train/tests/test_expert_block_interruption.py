"""Exercise partial in-place publication through the trainer, driver and receiver on CPU."""

import asyncio
from dataclasses import asdict

import pytest
import torch
from loguru import logger
from omegaconf import open_dict

from skyrl_train.config.utils import get_default_config
from skyrl_train.group_admission import GroupAdvantageInvariant
from skyrl_train.inference_engines.inference_engine_client import InferenceEngineClient
from skyrl_train.trainer import RayPPOTrainer
from skyrl_train.weight_sync.expert_block.driver import ExpertBlockSync
from skyrl_train.weight_sync.expert_block.receiver import ExpertBlockReceiver
from skyrl_train.weight_sync.expert_block.schedule import DenseBroadcast, DenseSlice, Group, Schedule
from skyrl_train.weight_sync.expert_block.stream import Stream, storage_identity
from skyrl_train.weight_sync.expert_block.verify_weights import ReplicaReport

_CPU = torch.device("cpu")
_LOCAL = Group("local-0-0", (1, 2))
_PLAN = Schedule(
    trainer_count=1,
    groups=(_LOCAL, Group("root", (0, 1))),
    experts=(),
    dense=tuple(
        DenseBroadcast(DenseSlice("weight", i, 1, "bfloat16", "weight", i, 0), "root", 0, (1,), (_LOCAL.name,))
        for i in range(2)
    ),
    receiver_bytes=((1, 4), (2, 4)),
    receiver_experts=((1, 0), (2, 0)),
)


class _Policy(Stream):
    """The two receiver streams pull directly from CPU memory instead of NCCL."""

    def __init__(self):
        self.weights = torch.zeros(2, dtype=torch.bfloat16)
        super().__init__(0, _PLAN, {}, sources={"weight": self.weights}, device=_CPU)

    def send(self, item):
        return item.source.nbytes

    def async_run_ray_method(self, dispatch, rpc, *args):
        if rpc == "barrier_all":
            return []
        return [self._rpc(*args)]

    async def _rpc(self, method, update=None):
        if method == "shutdown":
            return None
        version = update["version"]
        if method == "verify":
            return {"replicas": asdict(ReplicaReport(0, version, 0, 0))}
        assert method == "send_weights"
        return asdict(self.run(version))


class _ReceivingStream(Stream):
    fault = None

    def __init__(self, rank, policy, parameters):
        self.policy = policy
        super().__init__(rank, _PLAN, {}, parameters=parameters, device=_CPU)

    def receive(self, item, tensor):
        if item.source.hf_offset == 1 and self.fault:
            # Drop the last slice once. A silent omission must fail the replay.
            fault, self.fault = self.fault, None
            if fault == "interrupt":
                raise ConnectionError("lost broadcast")
        else:
            tensor.copy_(self.policy.source_view(item))
        return item.source.nbytes


class _Engine:
    def __init__(self, rank, policy):
        model = torch.nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
        self.receiver = ExpertBlockReceiver(
            None, _CPU, model, ep_rank=rank - 1, ep_size=2, pp_rank=0, pp_size=1, gpu_uuid=str(rank)
        )
        parameters = dict(model.named_parameters())
        self.receiver.identity = storage_identity(parameters)
        self.receiver.stream = _ReceivingStream(rank, policy, parameters)
        self.paused = False
        self.policy_step = None

    @property
    def weights(self):
        return self.receiver.model.weight.flatten().tolist()

    async def pause_generation(self):
        self.paused = True

    async def resume_generation(self, policy_step):
        self.policy_step = policy_step
        self.paused = False

    async def generate(self, batch):
        assert not self.paused
        with torch.no_grad():
            logits = self.receiver.model(torch.tensor(batch["prompt_token_ids"], dtype=torch.bfloat16))
        return {
            "responses": [""],
            "response_ids": logits.long().tolist(),
            "response_policy_steps": [[self.policy_step]],
            "stop_reasons": ["stop"],
        }

    async def expert_block_rpc(self, method, *args):
        assert self.paused
        return [getattr(self.receiver, method)(*args)]


def _trainer(*, verify=True):
    cfg = get_default_config()
    cfg.trainer.batch_builder = "driver"
    with open_dict(cfg):
        cfg.trainer.placement.colocate_all = False
        cfg.trainer.offload_optimizer_during_rollouts = False
        cfg.trainer.training_metrics = False
        cfg.trainer.algorithm.resolved_group_advantage = GroupAdvantageInvariant.minimum_baseline_eligible(
            physical_group_size=2, minimum_group_size=2
        ).to_config()
        cfg.generator.enable_http_endpoint = False
        cfg.generator.weight_sync_transport = "expert_block"
        cfg.generator.expert_block_sync.verify = verify
    policy = _Policy()
    client = InferenceEngineClient([_Engine(1, policy), _Engine(2, policy)], None, cfg)
    trainer = RayPPOTrainer(cfg, None, None, range(cfg.trainer.train_batch_size), client, None, None, callbacks=[])
    trainer.policy_model = policy
    sync = ExpertBlockSync(policy_model=policy, inference_engine_client=client, timeout_seconds=10)
    sync.schedule = _PLAN
    sync.root_bytes = {0: 4}
    trainer._expert_block_sync = sync
    return trainer


@pytest.mark.asyncio
async def test_initial_export_can_be_verified_before_any_install():
    trainer = _trainer()
    client = trainer.inference_engine_client
    with torch.no_grad():
        for engine in client.engines:
            engine.receiver.model.weight.copy_(trainer.policy_model.weights)
    await client.pause_generation()
    await trainer._expert_block_sync.verify(0)
    await client.resume_generation(policy_step=1)
    output = await client.generate({"prompt_token_ids": [[1, 1], [1, 1]]})
    assert output["response_ids"] == [[0], [0]]
    assert output["response_policy_steps"] == [[1], [1]]


@pytest.mark.asyncio
@pytest.mark.parametrize("fault,error", [("interrupt", ConnectionError), ("silent", RuntimeError)])
async def test_partial_install_stays_paused_and_never_publishes(fault, error):
    trainer = _trainer()
    client = trainer.inference_engine_client
    first, second = client.engines
    batch = {"prompt_token_ids": [[1, 1], [1, 1]]}
    await trainer._sync_policy_for_rollouts(reason="initial")
    assert (await client.generate(batch))["response_ids"] == [[0], [0]]
    trainer.global_step = trainer._policy_version_step = 1
    trainer.policy_model.weights.fill_(1)
    second.receiver.stream.fault = fault
    with pytest.raises(error, match="lost broadcast|replayed bytes differ"):
        await trainer._sync_policy_for_rollouts(reason="training_step")

    assert first.weights == [1, 1]
    assert second.weights == [1, 0]
    assert trainer._inference_policy_step == 0
    assert client.generation_paused_event.is_set()
    assert first.paused and second.paused
    assert first.policy_step == second.policy_step == 1
    with pytest.raises(RuntimeError, match="pause_generation"):
        await client.generate(batch)

    sync = trainer._expert_block_sync
    with pytest.raises(RuntimeError, match="incomplete expert-block"):
        await client.resume_generation(policy_step=2)
    with pytest.raises(RuntimeError, match="reinstall"):
        await sync.verify(1)

    # No scheduler may run between a full reinstall and its successful replay.
    await sync.sync(1)
    with pytest.raises(RuntimeError, match="incomplete expert-block"):
        await client.resume_generation(policy_step=2)
    with pytest.raises(RuntimeError, match="installed version"):
        await sync.verify(0)
    await sync.verify(1)
    await sync.close()
    await client.resume_generation(policy_step=2)
    output = await client.generate(batch)
    assert output["response_ids"] == [[2], [2]]
    assert output["response_policy_steps"] == [[2], [2]]


@pytest.mark.asyncio
async def test_shutdown_does_not_clear_failed_install():
    trainer = _trainer(verify=False)
    client = trainer.inference_engine_client
    await trainer._sync_policy_for_rollouts(reason="initial")
    await client.pause_generation()
    trainer.policy_model.weights.fill_(1)
    client.engines[1].receiver.stream.fault = "interrupt"
    sync = trainer._expert_block_sync
    with pytest.raises(ConnectionError):
        await sync.sync(1)
    await sync.close()
    with pytest.raises(RuntimeError, match="incomplete expert-block"):
        await client.resume_generation(policy_step=2)
    assert all(engine.paused and engine.receiver.stream is None for engine in client.engines)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["drain", "cancel"])
async def test_failed_transfer_waits_for_other_receivers_before_repair(outcome):
    trainer = _trainer(verify=False)
    client = trainer.inference_engine_client
    await trainer._sync_policy_for_rollouts(reason="initial")
    await client.pause_generation()
    trainer.policy_model.weights.fill_(1)
    started = asyncio.Event()
    release = asyncio.Event()

    class DelayedEngine(_Engine):
        async def expert_block_rpc(self, method, *args):
            started.set()
            await release.wait()
            return await super().expert_block_rpc(method, *args)

    client.engines[0].receiver.stream.fault = "interrupt"
    client.engines[1] = DelayedEngine(2, trainer.policy_model)
    await client.engines[1].pause_generation()
    sync = trainer._expert_block_sync
    async with asyncio.timeout(5):
        failure_logged = asyncio.Event()
        sink = logger.add(
            lambda _: failure_logged.set(), level="ERROR", filter=lambda msg: "lost broadcast" in msg["message"]
        )
        install = asyncio.create_task(sync.sync(1))
        try:
            await started.wait()
            await failure_logged.wait()
            assert not install.done()
            with pytest.raises(RuntimeError, match="incomplete expert-block"):
                await client.resume_generation(policy_step=2)
            with pytest.raises(RuntimeError, match="still be in flight"):
                await sync.sync(1)
            with pytest.raises(RuntimeError, match="still be in flight"):
                await sync.close()
            assert all(engine.receiver.stream is not None for engine in client.engines)
            if outcome == "cancel":
                install.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await install
                with pytest.raises(RuntimeError, match="still be in flight"):
                    await sync.close()
                with pytest.raises(RuntimeError, match="incomplete expert-block"):
                    await client.resume_generation(policy_step=2)
                with pytest.raises(RuntimeError, match="still be in flight"):
                    await sync.sync(1)
                return
        finally:
            logger.remove(sink)
            release.set()
        with pytest.raises(ConnectionError):
            await install
        assert client.engines[1].weights == [1, 1]
        await sync.sync(1)
        with pytest.raises(RuntimeError, match="incomplete expert-block"):
            await client.resume_generation(policy_step=2)
        await sync.verify(1)
        await client.resume_generation(policy_step=2)
