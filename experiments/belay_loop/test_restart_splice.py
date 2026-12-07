"""A restarted arm's records and W&B run come from one trajectory (no training; dict and string checks only).

r14007 (2026-12-06): attempt 1 stopped at step 2270 with no checkpoint, attempt 3 retrained from step 0 on a different
H100 trajectory, and the arm restored attempt 1's step records and resumed its W&B run, so its curve was attempt 1's
steps 0-2250 glued to the rerun's 2251-3030 (operator 19:45).
"""

import types

from experiments.belay_loop import speedrun_arm as sa
from experiments.grug.fast_track import train as fast_train

PRIOR = {s: 10.0 - s / 1000 for s in range(2251)}  # attempt 1: steps 0-2250


class _Tracker:
    run = types.SimpleNamespace(url=None)


def _recorder():
    r = sa.Recorder()
    r.prior_loss = dict(PRIOR)
    r.prior_duration = {s: 0.2 for s in PRIOR}
    return r


def test_from_scratch_restart_drops_every_earlier_record():
    r = _recorder()
    r.record(_Tracker(), {"train/loss": 11.5, "throughput/duration": 0.19}, 0)
    assert r.first_step == 0
    assert r.prior_loss == {} and r.prior_duration == {}
    r.record(_Tracker(), {"train/loss": 9.0}, 2500)
    assert r.all_loss() == {0: 11.5, 2500: 9.0}


def test_checkpoint_restore_keeps_records_below_the_restored_step():
    r = _recorder()
    r.record(_Tracker(), {"train/loss": 8.6}, 1500)
    assert r.first_step == 1500
    assert sorted(r.prior_loss) == list(range(1500))
    assert max(r.prior_duration) == 1499
    loss = r.all_loss()
    assert loss[1499] == PRIOR[1499] and loss[1500] == 8.6 and 2250 not in loss


def test_first_step_is_fixed_by_the_first_train_loss():
    r = _recorder()
    r.record(_Tracker(), {"train/loss": 8.6}, 1500)
    r.record(_Tracker(), {"train/loss": 8.5}, 1501)
    r.record(_Tracker(), {"train/loss": 8.4}, 1502)
    assert r.first_step == 1500 and max(r.prior_loss) == 1499


def test_a_restart_opens_a_new_wandb_run():
    # non-gang: a new stamp per process attempt
    assert sa.wandb_run_id("r14007", "t", "1206155012") != sa.wandb_run_id("r14007", "t", "1206171500")
    # gang: the same on every tray, new once an earlier attempt left records
    assert sa.gang_attempt({}) == "gang"
    assert sa.gang_attempt(PRIOR) == "gang-s2250"
    assert sa.wandb_run_id("r1", "t", sa.gang_attempt(PRIOR)) != sa.wandb_run_id("r1", "t", sa.gang_attempt({}))


def test_speedrun_saves_a_temporary_checkpoint_every_500_steps():
    assert sa.temporary_save_every(3030, env={}) == 500
    assert sa.temporary_save_every(2939, env={}) == 500
    assert sa.temporary_save_every(10767, env={}) is None  # d512: the 20-minute interval saves
    assert sa.temporary_save_every(10767, env={"LOOP_SAVE_EVERY_STEPS": "1000"}) == 1000
    assert sa.temporary_save_every(3030, env={"LOOP_SAVE_EVERY_STEPS": "0"}) is None


def test_temporary_save_due_steps():
    due = [s for s in range(3031) if fast_train.temporary_save_due(s, 500, 3030)]
    assert due == [500, 1000, 1500, 2000, 2500, 3000]
    assert not fast_train.temporary_save_due(3000, 500, 3000)  # the last step is the forced final save
    assert not any(fast_train.temporary_save_due(s, None, 3030) for s in range(3031))
