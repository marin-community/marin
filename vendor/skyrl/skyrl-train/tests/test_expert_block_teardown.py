"""Exercise expert-block shutdown with real client pause and resume barriers."""

import asyncio

import pytest

from skyrl_train.config.utils import get_default_config
from skyrl_train.inference_engines.inference_engine_client import InferenceEngineClient
from skyrl_train.weight_sync.expert_block.driver import ExpertBlockSync
from skyrl_train.weight_sync.expert_block.schedule import Schedule


@pytest.fixture
def transport():
    paused = set()
    closed = set()

    class Engine:
        async def pause_generation(self):
            if self is engines[1]:
                # A DP padding batch keeps one scheduler active for another loop turn.
                await asyncio.sleep(0)
            paused.add(self)

        async def resume_generation(self, policy_step):
            paused.remove(self)

        async def expert_block_rpc(self, method):
            assert method == "shutdown"
            assert paused == set(engines)
            closed.add(self)
            return [None]

    class Policy:
        def async_run_ray_method(self, dispatch, rpc, method):
            assert method == "shutdown"
            assert paused == set(engines)
            closed.add(self)
            return []

    engines = [Engine(), Engine()]
    cfg = get_default_config()
    cfg.generator.enable_http_endpoint = False
    client = InferenceEngineClient(engines, None, cfg)
    sync = ExpertBlockSync(policy_model=Policy(), inference_engine_client=client, timeout_seconds=30)
    sync.schedule = Schedule(1, (), (), (), (), ())
    return sync, closed


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["running", "paused", "pausing", "resume_during_shutdown"])
async def test_shutdown_requires_every_scheduler_to_pause(transport, state):
    sync, closed = transport
    client = sync.client
    if state == "pausing":
        await asyncio.gather(client.pause_generation(), sync.close())
    elif state == "resume_during_shutdown":
        await client.pause_generation()
        await asyncio.gather(sync.close(), client.resume_generation(policy_step=1))
    else:
        await client.pause_generation()
        if state == "running":
            await client.resume_generation(policy_step=1)
        await sync.close()
    assert closed == {*client.engines, sync.policy_model}
    assert sync.schedule is None


@pytest.mark.asyncio
async def test_install_and_replay_require_scheduler_acknowledgments(transport):
    sync, closed = transport
    started = asyncio.Event()
    release = asyncio.Event()
    engine = sync.client.engines[1]
    pause = engine.pause_generation

    async def delayed_pause():
        started.set()
        await release.wait()
        await pause()

    engine.pause_generation = delayed_pause
    async with asyncio.timeout(5):
        pausing = asyncio.create_task(sync.client.pause_generation())
        try:
            await started.wait()
            with pytest.raises(RuntimeError, match="generation transition"):
                await sync.sync(1)
            with pytest.raises(RuntimeError, match="generation transition"):
                await sync.verify(1)
        finally:
            release.set()
            await pausing
        await sync.close()
    assert closed == {*sync.client.engines, sync.policy_model}


@pytest.mark.asyncio
async def test_failed_pause_does_not_permit_group_destruction(transport):
    sync, closed = transport

    async def fail():
        raise RuntimeError("scheduler failed")

    sync.client.engines[1].pause_generation = fail
    with pytest.raises(RuntimeError, match="scheduler failed"):
        await sync.client.pause_generation()
    with pytest.raises(RuntimeError, match="failed generation transition"):
        await sync.close()
    assert not closed


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["trainer", "receiver"])
async def test_failed_shutdown_blocks_queued_and_later_resumes(transport, failure):
    sync, closed = transport
    client = sync.client
    receiver, delayed = client.engines
    started = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    shutdown = delayed.expert_block_rpc

    async def delayed_shutdown(method):
        started.set()
        await release.wait()
        try:
            return await shutdown(method)
        finally:
            finished.set()

    async def fail(method):
        await started.wait()
        raise ConnectionError(f"{failure} {method} failed")

    delayed.expert_block_rpc = delayed_shutdown
    if failure == "trainer":
        sync.policy_model.async_run_ray_method = lambda dispatch, rpc, method: [fail(method)]
    else:
        receiver.expert_block_rpc = fail

    await client.pause_generation()
    async with asyncio.timeout(5):
        try:
            error, resume = await asyncio.gather(
                sync.close(), client.resume_generation(policy_step=1), return_exceptions=True
            )
            assert isinstance(error, ConnectionError)
            assert isinstance(resume, RuntimeError)
        finally:
            release.set()
            await finished.wait()
    assert delayed in closed
    with pytest.raises(RuntimeError, match="shutdown"):
        await client.resume_generation(policy_step=2)
