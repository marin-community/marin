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
    def __init__(self, id, project="understanding-sam/research-loop-belay-wn", tags=()):
        self.id, self.tags, self.path = id, list(tags), project.split("/") + [id]


DST = "marin-community/belay-wn"


def test_dedupe_copies_keeps_source_drops_copy():
    src = _Run("a")
    cp, cp2 = _Run("a", DST, ["copied-from-understanding-sam"]), _Run("a-copy", DST, ["copied-from-understanding-sam"])
    other = _Run("b-copy", DST, ["copied-from-understanding-sam"])
    assert dedupe_copies([src, cp, cp2, other]) == [src, other]
    assert dedupe_copies([cp]) == [cp]


def test_dedupe_drops_untagged_drain_upload_of_a_source_run():
    """r14006: rloop's wandb_drain synced the arm's finishing-attempt log (4963 of 10767 rows) to marin-community under
    the source run's id, untagged. The reader keeps the source; a post-reload arm (marin-community only) is kept."""
    src, drain, post = _Run("r14006x"), _Run("r14006x", DST), _Run("r14200x", DST)
    assert dedupe_copies([src, drain, post]) == [src, post]


def test_ordered_rows_sorts_a_resumed_source():
    """ordered_rows logs in step order (W&B drops a step below a run's last step) and merges rows at one step."""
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


class _Api:
    def __init__(self, have):
        self.have = have  # {id: (state, lines)}

    def run(self, path):
        cand = path.split("/")[-1]
        if cand not in self.have:
            raise ValueError("not found")
        state, lines = self.have[cand]
        return type("R", (), {"state": state, "historyLineCount": lines})()


def test_pick_target_moves_off_a_partial_same_id_run():
    from experiments.belay_loop.wandb_copy import pick_target

    assert pick_target(_Api({}), "x", 100) == ("x", "new x")
    assert pick_target(_Api({"x": ("finished", 100)}), "x", 100)[0] is None
    # r14006: the drain's same-id upload held 4963 of 10767 rows; the copy must not skip it nor log into it
    assert pick_target(_Api({"x": ("finished", 4963)}), "x", 10767) == ("x-copy", "new x-copy")
    assert pick_target(_Api({"x": ("finished", 100), "x-copy": ("finished", 100)}), "x", 100, new_id=True)[0] is None
    assert pick_target(_Api({"x": ("finished", 100)}), "x", 100, new_id=True) == ("x-copy", "new x-copy")
    import pytest
    with pytest.raises(RuntimeError):
        pick_target(_Api({"x": ("finished", 5), "x-copy": ("running", 5)}), "x", 100)


def test_copy_one_checks_the_target_it_wrote(monkeypatch):
    """r14294: the row check looked up "/".join(run.path), but wandb's Run.path is already the string
    "entity/project/id", so the lookup failed and three complete copies were reported as holding 0 rows."""
    import wandb

    from experiments.belay_loop import wandb_copy

    looked = []

    class Src:
        id, name, group, tags, url, state = "x", "x", None, [], "https://wandb.ai/s/p/runs/x", "finished"
        config, summary, historyLineCount = {}, {"loss": 1.0}, 2

        def scan_history(self, page_size):
            return [{"_step": 0, "loss": 2.0}, {"_step": 1, "loss": 1.0}]

    class Dst:
        state, historyLineCount = "finished", 2

    class Api:
        def __init__(self, timeout=None):
            pass

        def run(self, path):
            if path == "s/p/x":
                return Src()
            looked.append(path)
            if path == f"{wandb_copy.DST_ENTITY}/{wandb_copy.DST_PROJECT}/x" and len(looked) > 1:
                return Dst()
            raise ValueError("not found")

    class Run:
        path, url, id = f"{wandb_copy.DST_ENTITY}/{wandb_copy.DST_PROJECT}/x", "u", "x"

        def __init__(self):
            self.summary, self.logged = {}, []

        def log(self, data, step):
            self.logged.append(step)

        def finish(self):
            pass

    monkeypatch.setattr(wandb, "Api", Api)
    monkeypatch.setattr(wandb, "init", lambda **kw: Run())
    monkeypatch.delenv("COPY_ID_SUFFIX", raising=False)
    assert wandb_copy.copy_one("s/p/x").startswith("copied x rows=2")
    assert looked[-1] == f"{wandb_copy.DST_ENTITY}/{wandb_copy.DST_PROJECT}/x"
