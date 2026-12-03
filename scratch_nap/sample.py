"""Sample hinted next-action rollouts inside the cluster and grade them against the recorded command (scratch).

Each request is one completions call asking for all of its rollouts (vLLM ``n``). Completion-format replies are the
command itself (prefilled ``$ ``, stopped at ``### Output``); chat-format replies are parsed for a hermes
``<tool_call>``. ``passed`` holds one bit per rollout (normalized exact match), ``f1`` the mean token F1, ``tool_ok``
the fraction of rollouts that produced a bash call. Results stream to a local CSV copied to --out every minute.

Usage: python -m scratch_nap.sample --format completion --label nap_lce_d1024 --urls http://10.x.x.x:port[,...] \
    --requests s3://.../requests_completion.json.gz --out s3://...
"""

import argparse
import asyncio
import csv
import gzip
import json
import threading
import time
from pathlib import Path

import fsspec
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, BadRequestError, InternalServerError
from rigging.filesystem.s3_compat import configure_coreweave_s3

from scratch_nap import grade, parse

RETRY_SECONDS = 1800
UPLOAD_EVERY = 60
MODEL_LIST_TIMEOUT = 120
TEMPERATURE = 0.4


def key(method: str, hint: float, item_id: str) -> tuple[str, float, str]:
    return method, round(float(hint), 2), str(item_id)


def done_keys(paths: list[str]) -> set[tuple[str, float, str]]:
    keys = set()
    for path in paths:
        with fsspec.open(path, "r") as handle:
            for row in csv.DictReader(handle):
                if row.get("passed"):
                    keys.add(key(row["method"], row["hint"], row["item_id"]))
    return keys


async def complete(client: AsyncOpenAI, model: str, request: dict) -> tuple[list[str], list[str]]:
    max_tokens, deadline, delay = request["max_tokens"], time.time() + RETRY_SECONDS, 5.0
    extra = {"top_k": request["top_k"]}
    if request.get("stop_token_ids"):
        extra["stop_token_ids"] = request["stop_token_ids"]
    while True:
        try:
            response = await client.completions.create(
                model=model,
                prompt=request["prompt"],
                stop=request["stop"] or None,
                n=request["n"],
                temperature=TEMPERATURE,
                top_p=1.0,
                max_tokens=max_tokens,
                extra_body=extra,
            )
            choices = sorted(response.choices, key=lambda c: c.index)
            return [c.text for c in choices], [c.finish_reason or "" for c in choices]
        except BadRequestError as error:
            if "maximum context length" not in str(error) or max_tokens <= 256:
                raise
            max_tokens -= 256
        except (APIConnectionError, APITimeoutError, InternalServerError):
            if time.time() > deadline:
                raise
            await asyncio.sleep(delay)
            delay = min(delay * 2, 120.0)


def predicted(fmt: str, text: str) -> tuple[bool, str | None]:
    if fmt == "completion":
        return True, parse.completion_command(text)
    name, command = parse.chat_call(text)
    return name == "bash" and command is not None, command if name == "bash" else None


def upload(local: list[Path], out: str) -> None:
    for path in local:
        with open(path, "rb") as src, fsspec.open(f"{out.rstrip('/')}/{path.name}", "wb") as dst:
            dst.write(src.read())


async def endpoint(url: str, concurrency: int, label: str) -> tuple[AsyncOpenAI, str, asyncio.Semaphore] | None:
    client = AsyncOpenAI(base_url=url.rstrip("/") + "/v1", api_key="unused", timeout=3600, max_retries=2)
    try:
        model = (await asyncio.wait_for(client.models.list(), MODEL_LIST_TIMEOUT)).data[0].id
    except (TimeoutError, APIConnectionError, APITimeoutError) as error:
        print(f"{label}: leaving out {url}: {error!r}", flush=True)
        return None
    return client, model, asyncio.Semaphore(concurrency)


async def run(args: argparse.Namespace) -> None:
    checked = await asyncio.gather(*(endpoint(url, args.concurrency, args.label) for url in args.urls.split(",")))
    endpoints = [e for e in checked if e is not None]
    if not endpoints:
        raise RuntimeError(f"{args.label}: no replica answered /v1/models")
    skip = done_keys(args.exclude)
    with fsspec.open(args.requests, "rb") as handle:
        requests = json.loads(gzip.decompress(handle.read()))
    requests = [r for r in requests if key(r["method"], r["hint"], r["item_id"]) not in skip]
    if args.limit:
        requests = requests[: args.limit]
    # Group an item's hint variants together so vLLM's prefix cache reuses the shared trajectory prefix.
    requests.sort(key=lambda r: (r["item_id"], r["method"], r["hint"]))
    print(f"{args.label}: {len(requests)} prompts over {len(endpoints)} replicas ({len(skip)} already done)", flush=True)
    csv_path, comp_path = Path(f"{args.label}{args.tag}.csv"), Path(f"{args.label}{args.tag}.completions.jsonl")
    stop = threading.Event()

    def uploader() -> None:
        while not stop.wait(UPLOAD_EVERY):
            upload([csv_path, comp_path], args.out)

    threading.Thread(target=uploader, daemon=True).start()
    done, start = 0, time.time()
    item_replica: dict[str, int] = {}
    with open(csv_path, "w", newline="", buffering=1) as results, open(comp_path, "w", buffering=1) as comps:
        writer = csv.writer(results)
        writer.writerow(["model", "method", "hint", "item_id", "episode", "position", "passed", "f1", "tool_ok", "truncated"])

        async def one(request: dict) -> None:
            nonlocal done
            index = item_replica.setdefault(request["item_id"], len(item_replica) % len(endpoints))
            client, model, semaphore = endpoints[index]
            async with semaphore:
                try:
                    texts, finish = await complete(client, model, request)
                except (APIConnectionError, APITimeoutError, InternalServerError) as error:
                    print(f"{args.label}: skipped {request['item_id']}: {error!r}", flush=True)
                    return
            parsed = [predicted(args.format, text) for text in texts]
            scores = [grade.score(request["target"], command) for _, command in parsed]
            writer.writerow(
                [
                    args.label,
                    request["method"],
                    request["hint"],
                    request["item_id"],
                    request["episode"],
                    request["position"],
                    "".join("1" if s.exact else "0" for s in scores),
                    f"{sum(s.f1 for s in scores) / len(scores):.4f}",
                    f"{sum(1 for ok, _ in parsed if ok) / len(parsed):.4f}",
                    sum(1 for reason in finish if reason == "length"),
                ]
            )
            record = {k: request[k] for k in ("method", "hint", "item_id")}
            comps.write(json.dumps({**record, "completions": texts, "finish": finish}) + "\n")
            done += 1
            if done % 100 == 0:
                print(f"{args.label}: {done}/{len(requests)} prompts, {done / (time.time() - start):.2f} prompts/s", flush=True)

        await asyncio.gather(*(one(r) for r in requests))
    stop.set()
    upload([csv_path, comp_path], args.out)
    print(f"{args.label}: finished {done}/{len(requests)} prompts in {time.time() - start:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--format", choices=["completion", "chat"], required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--urls", required=True)
    parser.add_argument("--requests", required=True, help="requests_*.json.gz (local or s3://)")
    parser.add_argument("--exclude", nargs="*", default=[], help="CSVs (local or s3://) whose prompts are done")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--concurrency", type=int, default=8, help="requests in flight per replica")
    parser.add_argument("--limit", type=int, default=0, help="sample only the first N prompts (smoke runs)")
    args = parser.parse_args()
    configure_coreweave_s3()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
