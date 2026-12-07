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
