"""wandb_copy finds every source run of an arm, including d1536-harness names that start with the run id."""

import re

from experiments.belay_loop.opt_instrument.wbread import dedupe_copies
from experiments.belay_loop.wandb_copy import source_filter


def _match(rid, name):
    return re.search(source_filter(rid)["display_name"]["$regex"], name) is not None


def test_filter_matches_loop_and_d1536_names():
    assert _match("r14007", "belay-weight-normalized-agent-person-wn-default-r14007-d512-softcap-tld-hlw-speedrun")
    assert _match("r14003", "r14003-d1536-muonh-baseline-s0")


def test_filter_rejects_other_ids():
    assert not _match("r1400", "belay-x-r14007-d512")
    assert not _match("r14003", "xr14003-d1536")


class _Run:
    def __init__(self, id, tags=()):
        self.id, self.tags = id, list(tags)


def test_dedupe_copies_keeps_source_drops_copy():
    src, cp, cp2 = _Run("a"), _Run("a", ["copied-from-understanding-sam"]), _Run("b-copy", ["copied-from-understanding-sam"])
    assert [r for r in dedupe_copies([src, cp, cp2])] == [src, cp2]
    assert dedupe_copies([cp]) == [cp]


def test_ordered_rows_sorts_a_resumed_source():
    """r13959: scan_history returned the last resume's segment (18014..) first; logging that order made W&B drop every
    earlier step. ordered_rows logs in step order and merges rows at one step."""
    from experiments.belay_loop.wandb_copy import ordered_rows

    rows = [{"_step": 3, "a": 3.0}, {"_step": 4, "a": 4.0}, {"_step": 0, "a": 0.0, "_runtime": 1.0},
            {"_step": 1, "a": 1.0}, {"_step": 1, "b": 9.0}, {"_step": None, "a": 5.0}, {"_step": 2, "_runtime": 2.0}]
    assert ordered_rows(rows) == [(0, {"a": 0.0}), (1, {"a": 1.0, "b": 9.0}), (3, {"a": 3.0}), (4, {"a": 4.0})]


def test_wait_for_rows_returns_when_indexed():
    from experiments.belay_loop.wandb_copy import wait_for_rows

    class Api:
        n = 0

        def run(self, path):
            Api.n += 1
            return type("R", (), {"historyLineCount": 5 if Api.n >= 2 else 1})()
    assert wait_for_rows(Api(), "e/p/x", 5, timeout_s=5, every_s=0) == 5
    assert wait_for_rows(Api(), "e/p/x", 50, timeout_s=0, every_s=0) == 5
