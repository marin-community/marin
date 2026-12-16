# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Teacher-forced per-token bits of a served model on swe-pretrain sessions, read from vLLM prompt logprobs (scratch).

Runs inside the cluster next to the servers. Each session is tokenized with the model's own tokenizer and cut into the
harness's sliding windows (``swe_pretrain.bpb.plan``: L = min(context, 65536) - 1 tokens, stride L // 2, BOS in front
of windows k >= 1). Every window is one /v1/completions call with explicit token ids, ``prompt_logprobs=1`` and one
generated token; the logprob of prompt token i given tokens < i is entry i of ``prompt_logprobs``. vLLM wants room
for the generated token, so a window that fills the server's 65,536-token limit is sent without its last token, whose
logprob is read from the full-vocabulary logprobs of the generated position (the server runs with
``--max-logprobs`` at the vocabulary size).

Before scoring, ``alignment_check`` confirms on one prefix that prompt logprob i equals the logprob the server reports
for generating token i after the first i tokens, and that changing later tokens leaves earlier logprobs unchanged.

Output: <out>/bits/<label>.npz with ``ids`` and ``bits`` (float32, NaN = no prediction) concatenated over sessions,
``offsets`` [N + 1], ``session_ids`` and a JSON ``meta``. Finished sessions are checkpointed to <out>/partial/ and
reused on restart.

Usage: python -m scratch_bpb.score_vllm --label mix25_sft_d512 --tokenizer s3://.../hf-bf16 --urls http://a,http://b \
    --sessions s3://.../dev/sessions.jsonl.gz --out s3://.../agentic-bpb [--limit 8]
"""

import argparse
import asyncio
import io
import json
import logging
import math
import time
from dataclasses import dataclass

import fsspec
import httpx
import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3

from scratch_bpb import check_spans, repo, spans, tables

logger = logging.getLogger(__name__)

MAX_WINDOW = 65536
RETRY_SECONDS = 3600
REQUEST_TIMEOUT = 3600.0
CHECKPOINT_EVERY = 300
CHECK_TOKENS = 3000
CHECK_POSITIONS = (64, 1500, 2999)
LN2 = math.log(2.0)


@dataclass(frozen=True)
class Window:
    session: int
    lo: int
    hi: int
    scored_from: int
    prepend: bool


async def prompt_logprobs(client: httpx.AsyncClient, url: str, model: str, ids: list[int], top: int = 0) -> dict:
    """One completions call; returns the choice (``prompt_logprobs`` plus one generated token's top logprobs)."""
    body = {
        "model": model,
        "prompt": ids,
        "max_tokens": 1,
        "temperature": 0.0,
        "prompt_logprobs": 1,
        "add_special_tokens": False,
        "return_tokens_as_token_ids": True,
    }
    if top:
        body["logprobs"] = top
    deadline, delay = time.time() + RETRY_SECONDS, 5.0
    while True:
        try:
            response = await client.post(f"{url}/v1/completions", json=body)
            if response.status_code < 500:
                response.raise_for_status()
                (choice,) = response.json()["choices"]
                return choice
            error = f"HTTP {response.status_code}: {response.text[:200]}"
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            error = repr(exc)
        if time.time() > deadline:
            raise RuntimeError(f"{url} kept failing: {error}")
        logger.warning("retrying %s after %s", url, error)
        await asyncio.sleep(delay)
        delay = min(delay * 2, 120.0)


async def window_logprobs(
    client: httpx.AsyncClient, url: str, model: str, ids: list[int], limit: int, vocab: int
) -> np.ndarray:
    """Logprob of each token of ``ids`` given its prefix (NaN for the first).

    ``limit`` is the served context length: a window that fills it is sent without its last token, whose logprob is
    read from the generated position.
    """
    if len(ids) < limit:
        return token_logprobs(await prompt_logprobs(client, url, model, ids), ids)
    choice = await prompt_logprobs(client, url, model, ids[:-1], top=vocab)
    last = choice["logprobs"]["top_logprobs"][0][f"token_id:{ids[-1]}"]
    return np.append(token_logprobs(choice, ids[:-1]), last)


def token_logprobs(choice: dict, ids: list[int]) -> np.ndarray:
    """Logprob of each prompt token given its prefix; NaN for the first."""
    entries = choice["prompt_logprobs"]
    if len(entries) != len(ids) or entries[0] is not None:
        raise ValueError(f"prompt_logprobs has {len(entries)} entries for {len(ids)} tokens")
    out = np.full(len(ids), np.nan)
    for i in range(1, len(ids)):
        out[i] = entries[i][str(ids[i])]["logprob"]
    return out


async def alignment_check(client: httpx.AsyncClient, url: str, model: str, ids: list[int], vocab: int) -> dict:
    """Compare prompt logprobs with next-token generation logprobs, and test causality, on ``ids``."""
    base = token_logprobs(await prompt_logprobs(client, url, model, ids), ids)
    generation = []
    surprising = [int(p) for p in np.argsort(np.nan_to_num(base, nan=0.0))[:3]]  # least expected tokens
    for p in (p for p in (*CHECK_POSITIONS, *surprising) if 0 < p < len(ids)):
        choice = await prompt_logprobs(client, url, model, ids[:p], top=vocab)
        generated = choice["logprobs"]["top_logprobs"][0][f"token_id:{ids[p]}"]
        generation.append({"position": p, "prompt_logprob": float(base[p]), "generated_logprob": generated})
    p = len(ids) // 2
    changed = ids[: p + 1] + ids[p + 1 :][::-1]
    other = token_logprobs(await prompt_logprobs(client, url, model, changed), changed)
    again = token_logprobs(await prompt_logprobs(client, url, model, ids), ids)  # the server's run-to-run noise
    return {
        "tokens": len(ids),
        "generation": generation,
        "causal_max_diff": float(np.nanmax(np.abs(other[: p + 1] - base[: p + 1]))),
        "causal_total_relative_diff": float(np.nansum(other[: p + 1] - base[: p + 1]) / np.nansum(base[: p + 1])),
        "repeat_max_diff": float(np.nanmax(np.abs(again - base))),
        "repeat_total_relative_diff": float(np.nansum(again - base) / np.nansum(base)),
    }


def plan_windows(lengths: list[int], first_ids: list[int], context: int, bos: int | None) -> tuple[list[Window], int]:
    bpb = repo.bpb_module()
    window = min(context, MAX_WINDOW) - (0 if bos is None else 1)  # swe_pretrain.bpb.window_len
    windows = [
        Window(s, lo, hi, scored_from, prepend)
        for s, (n, first) in enumerate(zip(lengths, first_ids, strict=True))
        for lo, hi, scored_from, prepend in bpb.plan(n, window, bos, first)
    ]
    return windows, window


def save_npz(path: str, **arrays) -> None:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    with fsspec.open(path, "wb") as handle:
        handle.write(buffer.getvalue())


def load_partial(path: str, session_ids: list[str], lengths: list[int]) -> dict[int, np.ndarray]:
    fs, root = fsspec.core.url_to_fs(path)
    if not fs.exists(root):
        return {}
    with fs.open(root, "rb") as handle:
        stored = np.load(io.BytesIO(handle.read()), allow_pickle=False)
    index = {sid: i for i, sid in enumerate(session_ids)}
    done = {}
    for k, sid in enumerate(stored["session_ids"].tolist()):
        bits = stored["bits"][stored["offsets"][k] : stored["offsets"][k + 1]]
        if sid in index and len(bits) == lengths[index[sid]]:
            done[index[sid]] = bits
    return done


def pack(session_ids: list[str], bits: dict[int, np.ndarray]) -> dict:
    order = sorted(bits)
    return {
        "session_ids": np.array([session_ids[i] for i in order]),
        "bits": np.concatenate([bits[i] for i in order]).astype(np.float32),
        "offsets": np.concatenate([[0], np.cumsum([len(bits[i]) for i in order])]).astype(np.int64),
    }


def summary(labelled: list[spans.Labels], bits: dict[int, np.ndarray]) -> dict:
    """The harness's aggregate over the scored sessions (see swe_pretrain.score.aggregate)."""
    total = {"bits": 0.0, "bytes": 0, "bits_tool": 0.0, "bytes_tool": 0, "bits_args": 0.0, "bytes_args": 0}
    for i, values in bits.items():
        x, ok = labelled[i], ~np.isnan(values)
        total["bits"] += float(values[ok & (x.flags & spans.OUTPUT > 0)].sum())
        total["bits_tool"] += float(values[ok & (x.flags & spans.TOOL_CALL > 0)].sum())
        total["bits_args"] += float(values[ok & (x.flags & spans.TOOL_ARGS > 0)].sum())
        total["bytes"] += x.bytes_output
        total["bytes_tool"] += x.bytes_tool_call
        total["bytes_args"] += int(x.span_bytes.sum())
    return {
        "sessions": len(bits),
        "bpb_tool_args": total["bits_args"] / total["bytes_args"],
        "bpb": total["bits"] / total["bytes"],
        "bpb_tool_call": total["bits_tool"] / total["bytes_tool"],
        "bpb_reply": (total["bits"] - total["bits_tool"]) / (total["bytes"] - total["bytes_tool"]),
        **total,
    }


async def score(args: argparse.Namespace) -> None:
    sessions = spans.read_sessions(args.sessions, args.limit)
    labelled = check_spans.label_all(args.tokenizer, sessions, args.workers)
    session_ids = [s.id for s in sessions]
    lengths = [len(x.ids) for x in labelled]
    failures = [s.id for s, x in zip(sessions, labelled, strict=True) if not x.roundtrip]
    logger.info("%d sessions, %d tokens, %d roundtrip failures", len(sessions), sum(lengths), len(failures))
    if failures:
        raise ValueError(f"tokenizer roundtrip is lossy on {failures[:5]}")

    tokenizer = spans.load_tokenizer(args.tokenizer)
    bos = tokenizer.token_to_id(args.bos_token) if args.bos_token else spans.bos_id(tokenizer)
    if args.bos_token and bos is None:
        raise ValueError(f"{args.bos_token!r} is not in the vocabulary")
    vocab = tokenizer.get_vocab_size(with_added_tokens=True)
    logger.info("BOS id %s, vocabulary %d", bos, vocab)
    windows, window = plan_windows(lengths, [int(x.ids[0]) for x in labelled], args.context, bos)
    partial_path = f"{args.out}/partial/{args.label}{args.tag}.npz"
    done = load_partial(partial_path, session_ids, lengths)
    todo = [w for w in windows if w.session not in done]
    todo.sort(key=lambda w: w.lo - w.hi)  # longest first
    logger.info(
        "window %d tokens; %d windows, %d to run, %d sessions restored", window, len(windows), len(todo), len(done)
    )

    urls = [u.rstrip("/") for u in args.urls.split(",") if u]
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=0)
    async with httpx.AsyncClient(timeout=httpx.Timeout(REQUEST_TIMEOUT, connect=60.0), limits=limits) as client:
        model = (await client.get(f"{urls[0]}/v1/models")).json()["data"][0]["id"]
        probe = [int(t) for t in labelled[int(np.argmax(lengths))].ids[:CHECK_TOKENS]]
        check = await alignment_check(client, urls[0], model, probe, vocab)
        logger.info("alignment check: %s", json.dumps(check))

        pending = {s: np.full(lengths[s], np.nan) for s in {w.session for w in todo}}
        remaining = {s: sum(1 for w in todo if w.session == s) for s in pending}
        queue: asyncio.Queue[Window] = asyncio.Queue()
        for w in todo:
            queue.put_nowait(w)
        state = {"tokens": 0, "windows": 0, "saved": time.time(), "started": time.time()}

        async def worker(url: str) -> None:
            while not queue.empty():
                w = queue.get_nowait()
                ids = [int(t) for t in labelled[w.session].ids[w.lo : w.hi]]
                prompt = [bos, *ids] if w.prepend else ids
                limit = args.served_context or min(args.context, MAX_WINDOW)
                logprobs = await window_logprobs(client, url, model, prompt, limit, vocab)
                offset = 1 if w.prepend else 0
                start = max(w.scored_from, w.lo + 1 - offset)  # an un-prefixed first token has no prediction
                pending[w.session][start : w.hi] = -logprobs[start - w.lo + offset :] / LN2
                remaining[w.session] -= 1
                if remaining[w.session] == 0:
                    done[w.session] = pending.pop(w.session)
                state["tokens"] += len(prompt)
                state["windows"] += 1
                if state["windows"] % 20 == 0 or queue.empty():
                    rate = state["tokens"] / (time.time() - state["started"])
                    logger.info(
                        "%d/%d windows, %.0f tokens/s, running %s",
                        state["windows"],
                        len(todo),
                        rate,
                        (
                            json.dumps(
                                {k: round(v, 5) for k, v in summary(labelled, done).items() if k.startswith("bpb")}
                            )
                            if done
                            else ""
                        ),
                    )
                if time.time() - state["saved"] > CHECKPOINT_EVERY and done:
                    state["saved"] = time.time()
                    await asyncio.to_thread(save_npz, partial_path, **pack(session_ids, dict(done)))

        await asyncio.gather(*(worker(url) for url in urls for _ in range(args.concurrency)))

    if len(done) != len(sessions):
        raise RuntimeError(f"scored {len(done)} of {len(sessions)} sessions")
    result = summary(labelled, done)
    meta = {
        "label": args.label,
        "tokenizer": args.tokenizer,
        "served_model": model,
        "context": args.context,
        "window_tokens": window,
        "bos_id": bos,
        "windows": len(windows),
        "sessions_path": args.sessions,
        "harness_commit": repo.PINNED_COMMIT,
        "alignment_check": check,
        "summary": result,
        "tokens": int(sum(lengths)),
        "seconds": time.time() - state["started"],
    }
    packed = pack(session_ids, done)
    save_npz(
        f"{args.out}/bits/{args.label}{args.tag}.npz",
        ids=np.concatenate([x.ids for x in labelled]).astype(np.int32),
        meta=np.array(json.dumps(meta)),
        **packed,
    )
    stored = {**packed, "bits": packed["bits"].astype(np.float64)}
    stored["session_ids"] = packed["session_ids"].tolist()
    per_session, _ = tables.session_tables(sessions, labelled, stored)
    with fsspec.open(f"{args.out}/tables/sessions/{args.label}{args.tag}.csv", "w") as handle:
        per_session.to_csv(handle, index=False)
    logger.info("done: %s", json.dumps(meta))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--tokenizer", required=True, help="directory URL with tokenizer.json, or hf repo[@revision]")
    parser.add_argument("--urls", required=True)
    parser.add_argument("--sessions", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--context", type=int, required=True, help="the model's context length in tokens")
    parser.add_argument(
        "--served-context",
        type=int,
        default=0,
        help="the server's max-model-len when it exceeds the window (every window then fits in one prompt)",
    )
    parser.add_argument("--tag", default="")
    parser.add_argument(
        "--bos-token",
        default="",
        help="BOS token for a tokenizer that leaves it to the chat template (default: what the tokenizer itself adds)",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=2, help="concurrent windows per server URL")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    configure_coreweave_s3()
    asyncio.run(score(args))


if __name__ == "__main__":
    main()
