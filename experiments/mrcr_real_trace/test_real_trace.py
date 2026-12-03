"""Tests for the MRCR real-trace job. Run with the base packet path in MRCR_BASE_PACKET."""
import gzip
import json
import os
import sys
import tempfile
from pathlib import Path

import fsspec
import pytest

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("MRCR_BASE_PACKET",
                           "/mnt/storage/karan-scratchpad/mrcr-anti-recency-20261202/pilot-100-453456e333d0d21e"))
SCRATCH = Path(os.environ.get("MRCR_TEST_SCRATCH", "/mnt/storage/karan-scratchpad/mrcr-anti-recency-20261202/pillar2/test-scratch"))
sys.path[:0] = [str(HERE), str(BASE)]

import worker  # noqa: E402
from worker import JUDGE, PROPOSE, TAIL_JUDGE  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)


@pytest.fixture(scope="module")
def guard():
    from decontam import Guard
    return Guard(BASE / "b2/index")


class FakeRelay:
    def __init__(self, *, source_idx=1, verdict=None, tail=False):
        self.source_idx, self.tail = source_idx, tail
        self.verdict = verdict or {c: True for c in worker.CRITERIA}
        self.calls = []

    def chat(self, model, messages, *, json_mode=False, max_tokens=16384):
        assert model in worker.MODELS
        assert all(m["role"] in ("system", "user", "assistant") for m in messages), "relay must never see role tool"
        text = messages[0]["content"]
        self.calls.append(model)
        if json_mode and text.startswith(PROPOSE[:40]):
            return dict(usable=True, question="Which colour did we pick for the first logo?", source_turn_idx=self.source_idx,
                        expected_answer="teal"), ""
        if json_mode and text.startswith(TAIL_JUDGE[:40]):
            return dict(tail_sufficient=self.tail, reason="r"), ""
        if json_mode and text.startswith(JUDGE[:40]):
            return dict(self.verdict, reason="r"), ""
        return "It was teal.", "The user asks about the first logo; early on we chose teal."


def convo(n_pairs=12, filler_words=900):
    msgs = [dict(role="system", content="You are helpful.")]
    for i in range(n_pairs):
        msgs.append(dict(role="user", content=f"Question {i}: " + "word " * 20))
        msgs.append(dict(role="assistant", content=(f"Answer {i}. " + "lorem " * filler_words) if i else "We picked teal."))
    msgs.insert(3, dict(role="tool", content='{"result": "teal"}'))
    return msgs


def item(messages, mode="A", early_end=5):
    return dict(id="A-00001", mode=mode, bucket="A_chat", messages=messages, sources=["x/1"], early_end=early_end)


def test_reasoning_renders_through_marin_template(tok, guard):
    rec = worker.make(FakeRelay(source_idx=2), tok, guard, item(convo()), 0)
    assert "drop" not in rec, rec.get("drop")
    final = rec["messages"][-1]
    assert final == dict(role="assistant", content="It was teal.",
                         reasoning_content="The user asks about the first logo; early on we chose teal.")
    assert all("<think" not in m["content"] for m in rec["messages"])
    rendered = tok.decode(worker.render_ids(tok, rec["messages"]))
    assert "<|start_think|>The user asks about the first logo; early on we chose teal.<|end_think|>" in rendered
    assert rendered.rstrip().endswith("It was teal.<|eot_id|>") or "It was teal." in rendered.split("<|end_think|>")[-1]
    assert "<think>" not in rendered
    assert rec["messages"][3]["role"] == "tool"  # stored trace keeps the real role
    row = worker.viewer_row(rec, "t")
    assert row["track"] == "real-retrospective" and row["query_turn"] == len(row["messages"]) - 2
    assert row["source_turn"] == 2 and row["decontam"] == "pass" and len(row["message_tokens"]) == len(row["messages"])


@pytest.mark.parametrize("relay,reason", [
    (FakeRelay(source_idx=9), "proposal"),                 # source turn not early
    (FakeRelay(source_idx=0), "proposal"),                 # system message is not a source
    (FakeRelay(source_idx=2, verdict={**{c: True for c in worker.CRITERIA}, "no_leak": False}), "judge"),
    (FakeRelay(source_idx=2, tail=True), "tail_sufficient"),
])
def test_drop_paths(tok, guard, relay, reason):
    assert worker.make(relay, tok, guard, item(convo()), 1)["drop"] == reason


def test_short_distance_mode_a_dropped_before_solver(tok, guard):
    relay = FakeRelay(source_idx=1)
    rec = worker.make(relay, tok, guard, item(convo(n_pairs=3, filler_words=50), early_end=3), 0)
    assert rec["drop"] == "short_distance" and len(relay.calls) == 1


def test_judge_failure_skips_tail_calls(tok, guard):
    relay = FakeRelay(source_idx=2, verdict={c: False for c in worker.CRITERIA})
    assert worker.make(relay, tok, guard, item(convo()), 0)["drop"] == "judge"
    assert len(relay.calls) == 3


def pool_rows():
    def row(rid, tokens, users):
        msgs = []
        for i in range(users):
            msgs += [dict(role="user", content=f"u{rid}-{i}"), dict(role="assistant", content=f"a{rid}-{i}")]
        return dict(row_id=rid, tokens_est=tokens, messages=msgs)
    return {"A_chat": [row(f"a{i}", 9000, 4) for i in range(3)],
            "thread": [row(f"t{i}", 3000, 4) for i in range(4)],
            "filler": [row(f"f{i}", 6000, 2) for i in range(40)]}


def test_plan_items_mode_b_layout():
    items = worker.plan_items(pool_rows())
    assert items == worker.plan_items(pool_rows())  # deterministic
    b = [i for i in items if i["mode"] == "B"]
    assert len([i for i in items if i["mode"] == "A"]) == 3 and b
    fillers = [s for i in b for s in i["sources"][1:]]
    assert len(fillers) == len(set(fillers))
    for i in b:
        assert i["early_end"] in (4, 6) and i["messages"][i["early_end"] - 1]["role"] == "assistant"
        assert all(m["role"] != "system" for m in i["messages"])
        assert 3000 + 6000 * (len(i["sources"]) - 1) <= worker.B_TOTAL_CAP


def write_pool(folder, pool):
    folder.mkdir(parents=True)
    for name, rows in pool.items():
        with gzip.open(folder / f"{name}.jsonl.gz", "wt") as out:
            for r in rows:
                out.write(json.dumps(r) + "\n")
    (folder / "manifest.json").write_text("{}")


class Reached(Exception):
    pass


def test_staged_layout_reaches_first_relay_call(monkeypatch):
    """Real transport.download of the base packet and a freshly packed trace packet, then job.main up to the relay."""
    import pack
    import transport
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
        tmp = Path(tmp)
        write_pool(tmp / "pool", pool_rows())
        content = pack.pack(tmp / "pool", tmp / "packet")
        fs = fsspec.filesystem("file")
        root = transport.assemble(fs, (BASE / "SHA256SUMS").read_bytes(), (tmp / "packet/SHA256SUMS").read_bytes(), content,
                                  tmp / "work", base_prefix=str(BASE), trace_prefix=str(tmp / "packet"))
        with pytest.raises(ValueError):
            transport.entries(b"tampered", content)
        sys.modules.pop("worker", None)
        sys.modules.pop("job", None)
        sys.path.insert(0, str(root))
        try:
            import job
            assert Path(job.__file__).resolve().parent == root.resolve()

            def first_call(self, *a, **k):
                raise Reached
            import worker as staged_worker
            monkeypatch.setattr(staged_worker.Relay, "chat", first_call)
            with pytest.raises(Reached):
                job.main(root, str(tmp / "out"), relay_urls=["http://relay"], token="t", fs=fs)
        finally:
            sys.path.remove(str(root))
            sys.modules.pop("job", None)
            sys.modules.pop("worker", None)


def test_resume_and_done(tok):
    import job
    import pack
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
        tmp = Path(tmp)
        write_pool(tmp / "pool", {"A_chat": [dict(row_id="a0", tokens_est=9000, messages=convo()[1:])]})
        pack.pack(tmp / "pool", tmp / "root")
        for name in ("tokenizer", "b2", "word-index", "decontam.py"):
            (tmp / "root" / name).symlink_to(BASE / name)
        (tmp / "root/job.py").write_bytes((HERE / "job.py").read_bytes())
        fs = fsspec.filesystem("file")
        fake = FakeRelay(source_idx=1)
        out = str(tmp / "out")
        summary = job.main(tmp / "root", out, relay=fake, fs=fs)
        assert summary["counts"]["kept"] == 1 and fs.exists(out + "/DONE.json")
        stored = json.loads(Path(out, "items/A-00000.json").read_text())
        assert stored["row"]["messages"][-1]["reasoning_content"]
        with pytest.raises(RuntimeError, match="already finished"):
            job.main(tmp / "root", out, relay=fake, fs=fs)
        Path(out, "DONE.json").unlink()
        summary = job.main(tmp / "root", out, relay=fake, fs=fs)
        assert summary["items_finished"] == 1 and summary["counts"] == {"kept": 1}
        stored["run_id"] = "other"
        Path(out, "items/A-00000.json").write_text(json.dumps(stored))
        Path(out, "DONE.json").unlink()
        with pytest.raises(ValueError, match="fingerprint"):
            job.main(tmp / "root", out, relay=fake, fs=fs)
