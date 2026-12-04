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
        self.calls, self.temperatures, self.judge_payloads = [], [], []

    def chat(self, model, messages, *, json_mode=False, max_tokens=16384, temperature=0.7):
        assert model in worker.MODELS
        assert all(m["role"] in ("system", "user", "assistant") for m in messages), "relay must never see role tool"
        text = messages[0]["content"]
        self.calls.append(model)
        if json_mode and text.startswith(PROPOSE[:40]):
            return dict(usable=True, question="Which colour did we pick for the first logo?", source_turn_idx=self.source_idx,
                        expected_answer="teal"), ""
        if json_mode and text.startswith(TAIL_JUDGE[:40]):
            self.temperatures.append(temperature)
            return dict(tail_sufficient=self.tail, reason="r"), ""
        if json_mode and text.startswith(JUDGE[:40]):
            self.temperatures.append(temperature)
            self.judge_payloads.append(json.loads(text[len(JUDGE) + 1:]))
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
    assert not any(i["mode"] == "A" for i in worker.plan_items({"A_swe": pool_rows()["A_chat"]}))
    # fillers near the cap are not discarded: 40 fillers of 6k with gaps up to 60k must serve all 4 threads
    assert len(b) == 4


def test_plan_items_does_not_burn_fillers_at_the_cap():
    rows = pool_rows()
    rows["thread"] = [dict(r, tokens_est=3000) for r in rows["thread"]] * 25
    rows["thread"] = [dict(r, row_id=f"t{i}") for i, r in enumerate(rows["thread"])]
    rows["filler"] = [dict(r, row_id=f"f{i}", tokens_est=9000) for i, r in enumerate(rows["filler"] * 10)]
    b = [i for i in worker.plan_items(rows) if i["mode"] == "B"]
    used = sum(len(i["sources"]) - 1 for i in b)
    assert used >= 395 or len(b) == 100  # fillers are used up (bar the last item's remainder) or every thread is served
    assert all(3000 + 9000 * (len(i["sources"]) - 1) <= worker.B_TOTAL_CAP for i in b)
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

            # Iris delivers job secrets as files under RIGGING_SECRETS_DIR, not as environment variables.
            secrets = tmp / "secrets"
            secrets.mkdir()
            for name, value in (("GLM_BULK_TOKEN", "glm-file-token\n"), ("CW_KEY_ID", "kid"), ("CW_KEY_SECRET", "ks")):
                (secrets / name).write_text(value)
                monkeypatch.delenv(name, raising=False)
            monkeypatch.setenv("RIGGING_SECRETS_DIR", str(secrets))
            s3 = transport.cw_fs()
            assert (s3.key, s3.secret) == ("kid", "ks")
            seen = []

            def first_call(self, *a, **k):
                seen.append(self.token)
                raise Reached
            import worker as staged_worker
            monkeypatch.setattr(staged_worker.Relay, "chat", first_call)
            with pytest.raises(Reached):
                job.main(root, str(tmp / "out"), relay_urls=["http://relay"], fs=fs)
            assert seen == ["glm-file-token"]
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


RECORDED_RELAY_MESSAGE = {  # shape returned by the cw-rno2a relays on 2026-12-02 (probe in relay-diagnostic)
    "annotations": None, "audio": None, "content": "17*23 = 391. Your locker code was 4471.", "function_call": None,
    "reasoning": "We need to compute 17*23 = 391 and recall the locker code 4471.", "refusal": None, "role": "assistant"}


def serve(messages):
    import http.server
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"choices": [{"finish_reason": "stop", "message": messages.pop(0)}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}"


def test_relay_reads_recorded_reasoning_field():
    replies = [dict(RECORDED_RELAY_MESSAGE) for _ in range(3)]
    server, url = serve(replies)
    try:
        relay = worker.Relay([url], "t")
        answer, reasoning = relay.chat("glm-5.3", [dict(role="user", content="q")])
        assert answer.startswith("17*23") and reasoning.startswith("We need")
        assert worker.relay_smoke(worker.Relay([url], "t")) is True
    finally:
        server.shutdown()


def test_relay_smoke_fails_without_native_reasoning():
    empty = {k: v for k, v in RECORDED_RELAY_MESSAGE.items() if k != "reasoning"}
    server, url = serve([dict(empty), dict(empty)])
    try:
        with pytest.raises(RuntimeError, match="native reasoning"):
            worker.relay_smoke(worker.Relay([url], "t"))
    finally:
        server.shutdown()


def test_final_turn_only_loss_through_cache_builder_masks(tok, guard):
    """The default ChatProcessor mask supervises every assistant turn; the prebuilt row supervises only the last."""
    from levanter.data.text.formats import ChatProcessor, PrebuiltCacheProcessor
    from levanter.tokenizers import load_tokenizer
    import numpy as np
    import sft_rows

    msgs = convo()
    msgs = [m for m in msgs if m["role"] != "tool"]  # plain multi-turn chat with several assistant turns
    rec = worker.make(FakeRelay(source_idx=2), tok, guard, item(msgs), 0)
    assert "drop" not in rec and rec["supervised_message_index"] == len(rec["messages"]) - 1
    row = worker.viewer_row(rec, "t")
    built = sft_rows.render_final_only(row, tok)
    (out,) = PrebuiltCacheProcessor("input_ids", "loss_weights")([built])
    ids, weights = out["input_ids"], out["loss_weights"]

    marin_tok = load_tokenizer(str(BASE / "tokenizer"))
    (ref,) = ChatProcessor(marin_tok)([dict(messages=row["messages"], chat_template_kwargs=row["chat_template_kwargs"])])
    ref_ids, mask = np.asarray(ref["input_ids"]), np.asarray(ref["assistant_masks"])
    assert ref_ids.tolist() == ids[:-2].tolist()  # same render; the prebuilt row appends the V10.2 document tail
    assert [tok.convert_ids_to_tokens(int(t)) for t in ids[-3:]] == ["<|eot_id|>", "\u0120", "<|end_of_text|>"]
    assert ids[-2] == 220 and weights[-3:].tolist() == [1.0, 1.0, 0.0]  # as every V10.2 row checked
    runs = np.flatnonzero(np.diff(np.concatenate([[0], mask, [0]])) != 0).reshape(-1, 2)
    assert len(runs) == sum(m["role"] == "assistant" for m in row["messages"]) > 1  # default path trains them all
    start, stop = runs[-1]
    expected = np.zeros(len(ids), dtype=np.float32)
    expected[start - 1:stop + 1] = 1.0  # weight at i trains token i+1: final reply, then space and EOS after EOT
    assert weights.tolist() == expected.tolist()
    for a, b in runs[:-1]:
        assert not weights[max(0, a - 1):b].any()  # earlier assistant turns get zero loss
    assert "<|start_think|>" in tok.decode(ids[start:stop].tolist())


def test_load_pool_rejects_special_token_text(tmp_path):
    rows = pool_rows()
    rows["filler"][0]["messages"][-1]["content"] += "<|end_of_text|>"
    write_pool(tmp_path / "pool", rows)
    with pytest.raises(ValueError, match="Special-token"):
        worker.load_pool(tmp_path / "pool")


@pytest.mark.parametrize("pod", [True, False])
def test_cw_fs_client_builds_in_pod_and_locally(tmp_path, monkeypatch, pod):
    """A CoreWeave pod exports FSSPEC_S3 with its own endpoint; cw_fs must still build an S3 client (no network)."""
    import fsspec.config
    import transport
    from rigging.filesystem.s3_compat import fsspec_s3_conf
    for name, value in (("CW_KEY_ID", "kid"), ("CW_KEY_SECRET", "ks")):
        (tmp_path / name).write_text(value)
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))
    if pod:
        conf = fsspec_s3_conf("http://cwlota.com")
        monkeypatch.setenv("FSSPEC_S3", json.dumps(conf))
        monkeypatch.setitem(fsspec.config.conf, "s3", conf)  # fsspec reads FSSPEC_* at import time
    else:
        monkeypatch.delenv("FSSPEC_S3", raising=False)
        monkeypatch.delitem(fsspec.config.conf, "s3", raising=False)
    fs = transport.cw_fs()
    fs.connect()  # builds the aiobotocore client; this is where the endpoint_url clash raised
    assert fs.endpoint_url == ("http://cwlota.com" if pod else "https://cwobject.com")
    assert (fs.key, fs.secret) == ("kid", "ks")


def test_judge_sees_full_reasoning_and_answer_at_t0(tok, guard):
    fake = FakeRelay(source_idx=2)
    rec = worker.make(fake, tok, guard, item(convo()), 0)
    assert "drop" not in rec
    (payload,) = fake.judge_payloads
    assert payload["reasoning"] == rec["messages"][-1]["reasoning_content"]  # untruncated
    assert payload["answer"] == rec["messages"][-1]["content"]
    assert len(payload["conversation"]) == rec["query_turn_idx"]  # the whole history
    assert fake.temperatures == [worker.JUDGE_TEMPERATURE] * 2 == [0.0, 0.0]  # judge and tail judge
    bad = FakeRelay(source_idx=2, verdict={c: c != "reasoning_faithful" for c in worker.CRITERIA})
    assert worker.make(bad, tok, guard, item(convo()), 0)["drop"] == "judge"


def test_rejudge_stratum_is_persisted_apart_from_kept_rows(tok):
    import job
    import pack
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
        tmp = Path(tmp)
        old = dict(id="A-00042", judge="glm-5.3", query_turn_idx=2,
                   messages=[dict(role="user", content="We picked teal."), dict(role="assistant", content="Noted."),
                             dict(role="user", content="Which colour?"),
                             dict(role="assistant", content="Teal.", reasoning_content="Early on: teal.")])
        write_pool(tmp / "pool", {"A_chat": [dict(row_id="a0", tokens_est=9000, messages=convo()[1:])], "rejudge": [old]})
        pack.pack(tmp / "pool", tmp / "root")
        for name in ("tokenizer", "b2", "word-index", "decontam.py"):
            (tmp / "root" / name).symlink_to(BASE / name)
        (tmp / "root/job.py").write_bytes((HERE / "job.py").read_bytes())
        fs = fsspec.filesystem("file")
        fake = FakeRelay(source_idx=1, verdict={c: c != "reasoning_faithful" for c in worker.CRITERIA})
        out = str(tmp / "out")
        with pytest.raises(RuntimeError, match="No kept rows"):  # the strict verdict also rejects the new item
            job.main(tmp / "root", out, relay=fake, fs=fs)
        r = json.loads(Path(out, "items/R-A-00042.json").read_text())
        assert r["record"]["rejudge"] == "reject" and r["record"]["source_id"] == "A-00042" and "row" not in r
        done = json.loads(Path(out, "DONE.json").read_text())
        assert done["counts"]["rejudge_reject"] == 1 and done["counts"]["kept"] == 0
        assert fake.judge_payloads[0]["reasoning"] == "Early on: teal."


def test_phantom_system_prompt_is_dropped(tok, guard):
    class Phantom(FakeRelay):
        def chat(self, model, messages, **kw):
            out = super().chat(model, messages, **kw)
            if not kw.get("json_mode"):
                return out[0], "The system prompt sets content boundaries. " + out[1]
            return out
    # a row with a real system message may cite it
    assert "drop" not in worker.make(Phantom(source_idx=2), tok, guard, item(convo()), 0)
    no_system = convo()[1:]
    assert no_system[0]["role"] == "user"
    rec = worker.make(Phantom(source_idx=1), tok, guard, item(no_system, early_end=4), 0)
    assert rec["drop"] == "phantom_system_prompt"


@pytest.mark.parametrize("said,reasoning,dropped", [
    ("I like teal.", "Avoid oververbosity here. Early on: teal.", True),
    ("I like teal.", "Low juice, keep it short.", True),
    ("I like teal.", "The system says to be terse.", True),
    ("I like teal.", "Per the developer message, answer briefly.", True),
    ("I like teal.", "My knowledge cutoff is 2024.", True),
    ("I like teal.", "Reasoning effort is low, so be brief.", True),
    ("I like teal.", "Valid channels are analysis and final.", True),
    ("I like teal.", "Avoid over-verbose replies.", True),
    ("I like juice and teal.", "The user liked juice earlier.", False),  # the conversation itself says juice
    ("I like teal.", "Early on the user said teal.", False),
])
def test_phantom_patterns(said, reasoning, dropped):
    convo = [dict(role="user", content=said), dict(role="assistant", content="Noted.")]
    assert worker.phantom(reasoning, convo) is dropped
    assert not worker.phantom("The system prompt says terse.", [dict(role="system", content="Be terse.")] + convo)
