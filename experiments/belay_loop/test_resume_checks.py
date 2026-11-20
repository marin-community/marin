# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Infra j7267: a ladder arm's end checks accept a resumed run (psn r2028: preempted after its last checkpoint, the resumed
process restored step 3030, logged its final eval and no step, and failed 'no 5+ step durations were logged')."""

import pytest

from experiments.belay_loop import speedrun_arm as sa

N = 3030  # d512 speedrun steps; the last trained step is N - 1


def recorder(loss_steps=(), eval_step=N, prior=None):
    r = sa.Recorder()
    for s in loss_steps:
        r.loss[s] = 3.0
        r.duration[s] = 0.16
    if eval_step is not None:
        r.eval[sa.PALOMA_MACRO] = 3.03
        r.eval_step = eval_step
    if prior:
        r.prior_loss = {s: 3.1 for s in prior}
        r.prior_duration = {s: 0.158 for s in prior}
    return r


def check(r):
    return sa.check_end(r, "d512-test", N - 1, sa.TIMING_FROM_STEP, None)


def test_an_uninterrupted_run_passes():
    durations, _, s_step, resumed = check(recorder(range(N)))
    assert (s_step, resumed, len(durations)) == (0.16, False, N - sa.TIMING_FROM_STEP)


def test_a_run_resumed_at_its_last_checkpoint_keeps_its_earlier_record():
    r = recorder((), prior=range(N))
    durations, _, s_step, resumed = check(r)
    assert resumed and s_step == 0.158 and max(r.loss) == N - 1  # the summary gets the whole run's training record


def test_a_run_resumed_at_the_end_with_no_records_kept_reports_no_step_time():
    _, _, s_step, resumed = check(recorder(()))  # earlier attempts ran code that kept no records (r2028)
    assert resumed and s_step is None


def test_a_missing_final_eval_still_fails():
    with pytest.raises(RuntimeError, match="macro_loss"):
        check(recorder((), eval_step=None, prior=range(N)))


def test_a_run_that_stopped_early_still_fails():
    with pytest.raises(RuntimeError, match="stopped early"):
        check(recorder(range(2000)))
    with pytest.raises(RuntimeError, match="stopped early"):  # resumed, with only a mid-run eval
        check(recorder(range(1500, 2000), eval_step=1000, prior=range(1500)))


def test_the_records_kept_in_the_store_merge_every_attempt(monkeypatch):
    written = {}
    monkeypatch.setattr(sa, "write_json", lambda url, value: written.update({url: value}))
    r = recorder(range(10, 12), prior=range(10))
    r.records_url = "s3://store/sub/step_records.json"
    r.save_records()
    kept = written["s3://store/sub/step_records.json"]
    assert sorted(int(s) for s in kept["loss"]) == list(range(12)) and kept["duration"]["11"] == 0.16
