"""MRCR real-trace retrospective and interleaved builder (CPU worker, GLM/DeepSeek relays only).

Every new string in a kept row comes from GLM-5.3 or DeepSeek-v4.1-flash:
  proposer  reads a real conversation and writes one retrospective user follow-up about its early part;
  solver    (the other model) sees only the conversation plus that follow-up; its native reasoning is stored
            in `reasoning_content` and its reply in `content` (no think tags are written into text);
  judge     (the non-solver model) checks no_leak, requires_early, unambiguous, faithful and natural;
  tail      the solver answers again from only the last third of the conversation, and the judge decides
            whether that answer is just as good; such rows are dropped (the early part was not needed).
Code only selects real rows from the pinned pool, stitches Mode B threads, checks that the cited source turn
is early, measures token distances and applies the MRCR 13-word and template decontamination guard.
"""
from __future__ import annotations

import gzip
import json
import random
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

MODELS = ("deepseek-v4.1-flash", "glm-5.3")
SEED = "mrcr-real-trace-run4-20261204"
MIN_A_DISTANCE = 4000
# Mode A uses real multi-turn chat only. SWE/terminal traces: human follow-ups inside automated agent loops read
# unnaturally and replies were incomplete (blinded smoke review 0/2). opencode: mostly system prompt, so the early
# fact sits too close to the query (V10.2 smoke 0/4).
A_BUCKETS = ("A_chat",)
B_TOTAL_CAP = 65000
STYLES = (
    "Start directly with the question itself.",
    "Start by saying briefly why you need the detail now.",
    "Mention what you are doing right now, then ask.",
    "Ask it as a short, casual message.",
    "Ask it while checking your own memory of it, without saying what you remember.",
    "Ask it as part of a slightly longer message about your next step.",
    "Write it tersely, the way a busy person types.",
    "Ask politely and plainly.",
)
BANNED_OPENERS = '"Quick one", "Quick question", "hey, random question", "random question", "topic whiplash", "Going back to", "Circling back", "Remind me", "One more thing"'

PROPOSE = """You are reading a real conversation between a user and an assistant (JSON list with message indices).
Imagine the same user now sends ONE more message at the very end. Write a genuinely natural retrospective
follow-up in which the user asks about something specific from the EARLY part of the conversation{scope}: an earlier
detail, draft, number, name, decision, constraint, tool result or state that the later messages do not repeat, so the
answer cannot be read off the last part of the conversation. Earlier versions that were later replaced are especially
good targets. Write it the way this user writes, in the user's language. Do not mention message numbers, and do not
sound like a test. The follow-up must NOT contain the value, name, wording or detail it asks for, nor a paraphrase or
hint that gives it away; the user should genuinely need the assistant to recall it.
Style for this message: {style} Do not open with any of these phrases: {banned}.
If nothing early is worth asking about, set usable to false.
Return JSON: {{"usable": bool, "question": str, "source_turn_idx": int (index of the message that holds the answer),
"expected_answer": str (short)}}."""

JUDGE = """You are reviewing a candidate training example: a real conversation, a final user follow-up, the assistant's
private reasoning and its answer. Judge seven things. no_leak: the follow-up does not state, quote, paraphrase or hint at the specific answer it
asks for. requires_early: the follow-up genuinely asks about the early part of the conversation and cannot be answered
correctly from the last third alone. unambiguous: the follow-up refers clearly to one thing in the conversation, even
though other topics or similar items appear elsewhere. faithful: the answer is correct and consistent with what the
conversation actually says. Every detail the answer presents as recalled from the conversation (including reasons,
explanations or rationale for earlier content) must actually appear there; an invented explanation of why something
was named or chosen makes the answer unfaithful. complete: the answer actually answers the follow-up now; it does not
end with an unfinished plan, a promise to check or verify, or a pending tool call. natural: the follow-up reads like something this user would
really ask, and the answer reads like a natural assistant reply. reasoning_faithful: the reasoning makes no false claim
about what the conversation says (who said what, which message, what was chosen or stated), and it invents no fact or
detail that it treats as coming from the conversation. Planning, general knowledge used as such, and self-corrections
that end in the correct conclusion are fine. Return JSON: {"no_leak": bool, "requires_early": bool,
"unambiguous": bool, "faithful": bool, "complete": bool, "natural": bool, "reasoning_faithful": bool, "reason": str}."""
# Reasoning artifacts from the solvers' own training. Same terms as task/694 if_synthesis/hygiene.py (5e3f23ea),
# with "oververbosity" widened to over-?verbos, so the 684, 687 and 694 data share one definition. A system or
# developer prompt counts only when the row has no system message. A hidden-setting term counts only when the
# conversation never uses that word itself (chukar's 684 scan rule: "juice" can be topical).
PHANTOM_SYSTEM = re.compile(
    r"\bsystem (?:prompt|message|instruction|note)s?\b"
    r"|\b(?:the )?system (?:says|said|asks|asked|wants|requires|required|instructs|instructed"
    r"|tells|told|states|stated|mentions)\b"
    r"|\bdeveloper (?:message|instruction|prompt)s?\b",
    re.I,
)
HIDDEN_SETTING = re.compile(
    r"\bover-?verbos\w*|\bjuice\b|\breasoning effort\b|\bknowledge cutoff\b|\bvalid channels\b", re.I
)
JUDGE_TEMPERATURE = 0.0  # judges run at T=0 to reduce verdict flips (proposer and solver keep 0.7)
CRITERIA = ("no_leak", "requires_early", "unambiguous", "faithful", "complete", "natural", "reasoning_faithful")


def judge_messages(history, question, answer, reasoning):
    """The judge's single user message: the full conversation, follow-up, reasoning and answer (no truncation)."""
    return [dict(role="user", content=JUDGE + "\n" + json.dumps(dict(
        conversation=json.loads(indexed(history)), follow_up=question, reasoning=reasoning, answer=answer),
        ensure_ascii=False))]


def judge_passes(verdict):
    return isinstance(verdict, dict) and all(verdict.get(c) is True for c in CRITERIA)

TAIL_JUDGE = """Two assistants answered the same final user follow-up. The FULL assistant saw the whole conversation;
the TAIL assistant saw only the last third of it plus the follow-up. Using the whole conversation as ground truth,
decide whether the TAIL answer is also correct and complete for what the user asked (it gets the asked-for facts right
without guessing). Return JSON: {"tail_sufficient": bool, "reason": str}."""


class RelayError(RuntimeError):
    pass


class Relay:
    def __init__(self, urls, token, slots_per_endpoint=2):
        if not urls or not token:
            raise RuntimeError("Relay endpoints and token are required")
        self.urls, self.token = list(urls), token
        self.calls, self.lock = 0, threading.Lock()
        self.slots = [threading.BoundedSemaphore(slots_per_endpoint) for _ in self.urls]

    def chat(self, model, messages, *, json_mode=False, max_tokens=16384, temperature=0.7):
        if model not in MODELS:
            raise ValueError("Disallowed model")
        body = dict(model=model, temperature=temperature, max_tokens=max_tokens, messages=messages)
        if json_mode:
            body.update(response_format={"type": "json_object"}, reasoning_effort="low")
        for _ in range(4):
            with self.lock:
                i = self.calls % len(self.urls)
                self.calls += 1
            try:
                req = urllib.request.Request(self.urls[i] + "/chat/completions", data=json.dumps(body).encode(),
                                             headers={"Authorization": "Bearer " + self.token, "Content-Type": "application/json"})
                with self.slots[i], urllib.request.urlopen(req, timeout=900) as r:
                    choice = json.load(r)["choices"][0]
                if choice.get("finish_reason") != "stop":
                    continue
                m = choice["message"]
                content = m.get("content") or ""
                reasoning = m.get("reasoning") or m.get("reasoning_content") or ""
                return (json.loads(content) if json_mode else content), reasoning
            except urllib.error.HTTPError as exc:
                if exc.code == 400:  # request problem (for example context length); retrying will not help
                    raise RelayError(f"http 400") from None
            except (OSError, ValueError, KeyError, IndexError):
                pass
        raise RelayError("relay incomplete")


def relay_smoke(relay):
    """Gate before the run: each model must return a non-empty native reasoning field and a reply."""
    for model in MODELS:
        answer, reasoning = relay.chat(model, [dict(role="user", content="Earlier I said my locker code is 4471. "
                                                    "What is 17*23, and what was my locker code?")], max_tokens=4096)
        if not answer.strip() or not reasoning.strip():
            raise RuntimeError(f"Relay smoke failed for {model}: empty reply or native reasoning")
    return True


def indexed(messages):
    return json.dumps([dict(index=i, role=m["role"], content=m["content"]) for i, m in enumerate(messages)], ensure_ascii=False)


def solver_view(messages):
    """The relays reject role "tool" without a structured tool_call_id; show tool output as a user observation."""
    return [dict(role="user", content="[Tool output]\n" + m["content"]) if m["role"] == "tool" else
            dict(role=m["role"], content=m["content"]) for m in messages]


def tail_view(history):
    """Last third of the conversation, starting on a user turn, plus a leading system message."""
    system = [m for m in history[:1] if m["role"] == "system"]
    start = max(len(system), len(history) - max(2, len(history) // 3))
    while start < len(history) and history[start]["role"] != "user":
        start += 1
    return system + history[start:]


def render_ids(tok, messages):
    return tok.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=False)


def tokens_of(tok, messages):
    return len(render_ids(tok, messages)) if messages else 0


SPECIAL = re.compile(r"<\|[a-z_]+\|>")


def load_pool(pool_dir):
    pool = {}
    for path in sorted(Path(pool_dir).glob("*.jsonl.gz")):
        rows = [json.loads(line) for line in gzip.open(path, "rt")]
        for row in rows:
            if any(SPECIAL.search(m["content"]) for m in row["messages"]):
                raise ValueError(f"Special-token text in pool row {row.get('row_id', row.get('id'))}")
        pool[path.name[:-len(".jsonl.gz")]] = rows
    return pool


def plan_items(pool):
    """Deterministic item list: one Mode A item per A row; one Mode B item per thread with unused fillers."""
    rng = random.Random(SEED)
    items = []
    for bucket in [b for b in A_BUCKETS if b in pool]:
        for row in pool[bucket]:
            n = len(row["messages"])
            items.append(dict(id=f"A-{len(items):05d}", mode="A", bucket=bucket, messages=row["messages"],
                              sources=[row["row_id"]], early_end=max(2, int(.4 * n))))
    fillers = list(pool.get("filler", []))  # pre-screened by screen_pool.py
    rng.shuffle(fillers)
    threads = list(pool.get("thread", []))
    rng.shuffle(threads)
    for row in threads:
        msgs = [m for m in row["messages"] if m["role"] != "system"]
        exchanges = rng.choice((2, 2, 3))
        cut, users = 0, 0
        for i, m in enumerate(msgs):
            if m["role"] == "user":
                users += 1
                if users > exchanges:
                    break
            cut = i + 1
        while cut > 2 and msgs[cut - 1]["role"] != "assistant":
            cut -= 1
        thread_a = msgs[:cut]
        target = rng.randint(10000, 60000)
        body, sources, gap = list(thread_a), [row["row_id"]], 0
        while gap < target and fillers:
            if row["tokens_est"] + gap + fillers[-1]["tokens_est"] > B_TOTAL_CAP:
                break  # the next filler does not fit; keep it for the next item
            f = fillers.pop()
            body += [m for m in f["messages"] if m["role"] != "system"]
            sources.append(f["row_id"])
            gap += f["tokens_est"]
        if gap < 10000:
            if not fillers:
                break  # fillers exhausted
            continue  # too short a gap for this thread; skip it
        items.append(dict(id=f"B-{len(items):05d}", mode="B", bucket="thread", messages=body, sources=sources,
                          early_end=len(thread_a)))
    # interleave A and B so a time-limited run keeps both modes
    rng.shuffle(items)
    return items


def phantom_terms(reasoning, convo):
    """The phantom terms the reasoning cites (empty list: clean). Shared by the worker and the run3 post-filter."""
    out = []
    if not any(m["role"] == "system" for m in convo):
        out += [m.group(0).lower() for m in PHANTOM_SYSTEM.finditer(reasoning)]
    said = " ".join(str(m.get("content") or "") for m in convo).lower()
    out += [m.group(0).lower() for m in HIDDEN_SETTING.finditer(reasoning) if m.group(0).lower() not in said]
    return sorted(set(out))


def phantom(reasoning, convo):
    return bool(phantom_terms(reasoning, convo))


def make(relay, tok, guard, item, k):
    judge_model = MODELS[k % 2]
    solver = MODELS[1 - k % 2]
    rng = random.Random(f"{SEED}/{item['id']}")
    history, mode, early_end = item["messages"], item["mode"], item["early_end"]
    rec = dict(id=item["id"], mode=mode, bucket=item["bucket"], sources=item["sources"],
               proposer=judge_model, model=solver, judge=judge_model)
    scope = (f" (messages 0 to {early_end - 1}; the answer must be in one of those messages)" if mode == "A" else
             f" (the first thread, messages 0 to {early_end - 1})")
    prompt = PROPOSE.format(scope=scope, style=rng.choice(STYLES), banned=BANNED_OPENERS)
    prop, _ = relay.chat(judge_model, [dict(role="user", content=prompt + "\n" + indexed(history))], json_mode=True)
    if not isinstance(prop, dict) or not prop.get("usable") or not isinstance(prop.get("question"), str) \
            or not prop["question"].strip() or type(prop.get("source_turn_idx")) is not int \
            or not 0 <= prop["source_turn_idx"] < early_end or history[prop["source_turn_idx"]]["role"] == "system":
        return dict(rec, drop="proposal", proposal=prop)
    question, src = prop["question"].strip(), prop["source_turn_idx"]
    convo = history + [dict(role="user", content=question)]
    q = len(convo) - 1
    distance = tokens_of(tok, convo[:q]) - tokens_of(tok, convo[:src + 1])
    rec.update(source_turn_idx=src, query_turn_idx=q, target_to_query_tokens=distance,
               proposer_expected_answer=prop.get("expected_answer"))
    if mode == "A" and distance < MIN_A_DISTANCE:
        return dict(rec, drop="short_distance")
    answer, reasoning = relay.chat(solver, solver_view(convo))
    answer, reasoning = answer.strip(), reasoning.strip()
    if not answer or not reasoning or re.search(r"</?think|think>", reasoning + answer, re.I):
        return dict(rec, drop="solver_output")
    if phantom(reasoning, convo):
        return dict(rec, drop="phantom_system_prompt")
    verdict, _ = relay.chat(judge_model, judge_messages(history, question, answer, reasoning), json_mode=True,
                            temperature=JUDGE_TEMPERATURE)
    rec["judge_verdict"] = verdict
    if not judge_passes(verdict):
        return dict(rec, drop="judge")
    tail_answer, _ = relay.chat(solver, solver_view(tail_view(history)) + [dict(role="user", content=question)])
    tail, _ = relay.chat(judge_model, [dict(role="user", content=TAIL_JUDGE + "\n" + json.dumps(dict(
        conversation=json.loads(indexed(history)), follow_up=question, full_answer=answer, tail_answer=tail_answer),
        ensure_ascii=False))], json_mode=True, temperature=JUDGE_TEMPERATURE)
    rec.update(tail_check=tail, tail_answer=tail_answer)
    if not isinstance(tail, dict) or tail.get("tail_sufficient") is not False:
        return dict(rec, drop="tail_sufficient")
    messages = convo + [dict(role="assistant", content=answer, reasoning_content=reasoning)]
    try:
        guard.check([m.get("reasoning_content", "") + "\n" + m["content"] for m in messages])
    except ValueError:
        return dict(rec, drop="decontam")
    n = lambda text: len(tok.encode(text, add_special_tokens=False))
    rec.update(messages=messages, supervised_message_index=len(messages) - 1, loss_mode="final_assistant_only",
               chat_template_kwargs=dict(enable_thinking=True), total_tokens=tokens_of(tok, messages),
               message_tokens=[n(m["content"]) + n(m.get("reasoning_content", "")) for m in messages])
    return rec


def viewer_row(rec, batch):
    """Row in the MRCR Trace Viewer schema; also the SFT row (messages carry reasoning_content natively)."""
    extra = {k: rec[k] for k in ("supervised_message_index", "loss_mode", "chat_template_kwargs", "bucket", "sources", "proposer", "judge", "judge_verdict", "tail_check", "tail_answer",
                                 "proposer_expected_answer", "target_to_query_tokens", "message_tokens") if k in rec}
    return dict(trace_id=f"{batch}-{rec['id']}", track="real-retrospective" if rec["mode"] == "A" else "real-interleaved",
                model=rec["model"], mode=rec["mode"], messages=rec["messages"], source_turn=rec["source_turn_idx"],
                query_turn=rec["query_turn_idx"], decontam="pass", total_tokens=rec["total_tokens"], **extra)


def plan_rejudge(rows):
    """Re-judge items for already kept rows (an earlier run's final pool): one reasoning-aware judge call each."""
    return [dict(id=f"R-{r['id']}", mode="R", row=r) for r in sorted(rows, key=lambda r: r["id"])]


def rejudge(relay, item):
    r = item["row"]
    m, q = r["messages"], r["query_turn_idx"]
    verdict, _ = relay.chat(r["judge"], judge_messages(m[:q], m[q]["content"], m[-1]["content"], m[-1]["reasoning_content"]),
                            json_mode=True, temperature=JUDGE_TEMPERATURE)
    return dict(id=item["id"], mode="R", source_id=r["id"], judge=r["judge"], judge_verdict=verdict,
                rejudge="pass" if judge_passes(verdict) else "reject")


def run(items, relay, tok, guard, *, done_ids, persist, workers, deadline, kept_target, kept_already, log=print):
    """Process items not yet persisted; stop scheduling at the deadline or kept target. Returns drop counts."""
    counts = {"kept": kept_already}
    relay_failures = [0]
    todo = [(k, it) for k, it in enumerate(items) if it["id"] not in done_ids]

    def one(k_item):
        k, item = k_item
        try:
            rec = rejudge(relay, item) if item["mode"] == "R" else make(relay, tok, guard, item, k)
            relay_failures[0] = 0
            return rec
        except RelayError as exc:
            relay_failures[0] += 1
            return dict(id=item["id"], mode=item["mode"], relay_error=str(exc))

    with ThreadPoolExecutor(workers) as pool:
        pending, it = set(), iter(todo)
        def fill():
            while len(pending) < workers and time.time() < deadline and counts["kept"] < kept_target:
                nxt = next(it, None)
                if nxt is None:
                    return
                pending.add(pool.submit(one, nxt))
        fill()
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                pending.discard(fut)
                rec = fut.result()
                if "relay_error" in rec:  # not persisted: a resume retries it
                    counts["relay_error"] = counts.get("relay_error", 0) + 1
                    if relay_failures[0] >= 60:
                        raise RuntimeError("Relays failing repeatedly; stopping so the run can resume later")
                else:
                    key = f"rejudge_{rec['rejudge']}" if rec["mode"] == "R" else rec.get("drop", "kept")
                    counts[key] = counts.get(key, 0) + 1
                    persist(rec)
                log(json.dumps(dict(event="item", id=rec["id"], drop=rec.get("drop"), relay_error=rec.get("relay_error"),
                                    distance=rec.get("target_to_query_tokens"), tokens=rec.get("total_tokens"))))
            fill()
    return counts
