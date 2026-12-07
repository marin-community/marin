"""wbread.history takes each W&B run's start step from the train/loss rows it has just read (no extra W&B scan)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import wbread  # noqa: E402


class FakeRun:
    def __init__(self, path, rows):
        self.path, self.rows, self.scans = path, rows, []

    def scan_history(self, keys, page_size):
        self.scans.append(page_size)
        return [r for r in self.rows if all(k in r for k in keys)]


def test_history_reads_run_start_from_its_own_rows(monkeypatch):
    # attempt 1 logs steps 0-29 (loss 1.0); the restart from step 10 logs 10-39 (loss 2.0)
    a = FakeRun(("e", "p", "a"), [{"_step": s, "train/loss": 1.0} for s in range(30)])
    b = FakeRun(("e", "p", "b"), [{"_step": s, "train/loss": 2.0} for s in range(10, 40)])
    monkeypatch.setattr(wbread, "spliced_ranges", lambda rid: [])
    monkeypatch.setattr(wbread, "_START", {})
    h = wbread.history("rX", ["train/loss"], [a, b])
    assert [h[s]["train/loss"] for s in (0, 9, 10, 39)] == [1.0, 1.0, 2.0, 2.0]  # b replaces a from its start, step 10
    assert a.scans == [10000] and b.scans == [10000]  # one full scan per run, no page_size=1 start scan


def test_history_of_other_keys_still_finds_run_start(monkeypatch):
    a = FakeRun(("e", "p", "a"), [{"_step": s, "train/loss": 1.0, "x": 1.0} for s in range(30)])
    b = FakeRun(("e", "p", "b"), [{"_step": s, "train/loss": 2.0, "x": 2.0} for s in range(10, 40)])
    monkeypatch.setattr(wbread, "spliced_ranges", lambda rid: [])
    monkeypatch.setattr(wbread, "_START", {})
    h = wbread.history("rX", ["x"], [a, b])
    assert [h[s]["x"] for s in (9, 10)] == [1.0, 2.0]
    # the oldest run's start is never needed; b's comes from run_start, in step pages of 10000 (scan_history pages by
    # step range, so page_size=1 costs one request per step before the run's first row)
    assert a.scans == [10000] and b.scans == [10000, 10000]


def test_single_run_history_does_no_start_scan(monkeypatch):
    a = FakeRun(("e", "p", "a"), [{"_step": s, "grad/norm/total": 1.0} for s in range(0, 30, 10)])
    monkeypatch.setattr(wbread, "spliced_ranges", lambda rid: [])
    monkeypatch.setattr(wbread, "_START", {})
    h = wbread.history("rX", ["grad/norm/total"], [a])
    assert sorted(h) == [0, 10, 20] and a.scans == [10000]
