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


@pytest.mark.asyncio
async def test_failed_pause_does_not_permit_group_destruction(transport):
    sync, closed = transport

    async def fail():
        raise RuntimeError("scheduler failed")

    sync.client.engines[1].pause_generation = fail
    with pytest.raises(RuntimeError, match="scheduler failed"):
        await sync.client.pause_generation()
    with pytest.raises(RuntimeError, match="did not acknowledge"):
        await sync.close()
    assert not closed
