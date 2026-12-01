# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest
from marin.rollouts.attempt_watch import AttemptWatch


@pytest.mark.asyncio
async def test_report_names_an_old_attempt_and_the_coroutine_it_waits_in():
    async def stuck_sandbox_close():
        await asyncio.Future()

    async def attempt():
        with watch.running("task-7 trial 2"):
            await stuck_sandbox_close()

    watch = AttemptWatch(age=0.0)
    running = asyncio.create_task(attempt())
    await asyncio.sleep(0)

    report = watch.report()
    running.cancel()
    await asyncio.gather(running, return_exceptions=True)

    assert "task-7 trial 2" in report and "attempt" in report and "stuck_sandbox_close" in report
    assert watch.report() is None
