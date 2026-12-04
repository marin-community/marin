"""Sample next-action rollouts through a served model's chat endpoint and grade them (scratch).

Each request sends the recorded context as messages with the bash tool schema; the server's own chat template renders
it and its own tool-call parser returns ``tool_calls``. The predicted command is the first parsed call's ``command``
argument when the call names ``bash``. Columns match sample.py plus ``parsed`` (fraction of rollouts with any parsed
tool call) and ``name_ok`` (fraction whose first call names ``bash``).

Requests run in file order (H=0 cells first). A preempted run resumes with a new --tag and --exclude of the CSVs
already written.

Usage: python -m scratch_nap.sample_api --label api_qwen --urls http://10.x.x.x:port --requests s3://... --out s3://... \
    [--template-kwargs '{"enable_thinking": false}'] [--extra-tokens 0]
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

from scratch_nap import grade
from scratch_nap.sample import MODEL_LIST_TIMEOUT, RETRY_SECONDS, TEMPERATURE, UPLOAD_EVERY, done_keys, key, upload


def call_of(message) -> tuple[str | None, str | None]:
    """(tool name, command) of the first parsed tool call, or (None, None)."""
    if not message.tool_calls:
        return None, None
    function = message.tool_calls[0].function
    try:
        arguments = json.loads(function.arguments)
    except json.JSONDecodeError:
        return function.name, None
    command = arguments.get("command") if isinstance(arguments, dict) else None
    return function.name, command if isinstance(command, str) else None


async def complete(client: AsyncOpenAI, model: str, request: dict, extra_body: dict, extra_tokens: int) -> list:
    max_tokens, deadline, delay = request["max_tokens"] + extra_tokens, time.time() + RETRY_SECONDS, 5.0
    while True:
        try:
            response = await client.chat.completions.create(
                model=model, messages=request["messages"], tools=request["tools"], tool_choice="auto", n=request["n"],
                temperature=TEMPERATURE, top_p=1.0, max_tokens=max_tokens,
                extra_body={**extra_body, "top_k": request["top_k"]})
            return sorted(response.choices, key=lambda c: c.index)
        except BadRequestError as error:
            if "maximum context length" not in str(error) or max_tokens <= 256:
                raise
            max_tokens -= 256
        except (APIConnectionError, APITimeoutError, InternalServerError):
            if time.time() > deadline:
                raise
            await asyncio.sleep(delay)
            delay = min(delay * 2, 120.0)


async def run(args: argparse.Namespace) -> None:
    extra_body = {"chat_template_kwargs": json.loads(args.template_kwargs)} if args.template_kwargs else {}
    endpoints = []
    for url in args.urls.split(","):
        client = AsyncOpenAI(base_url=url.rstrip("/") + "/v1", api_key="unused", timeout=3600, max_retries=2)
        model = (await asyncio.wait_for(client.models.list(), MODEL_LIST_TIMEOUT)).data[0].id
        endpoints.append((client, model, asyncio.Semaphore(args.concurrency)))
    with fsspec.open(args.requests, "rb") as handle:
        requests = json.loads(gzip.decompress(handle.read()))
    skip = done_keys(args.exclude)
    requests = [r for r in requests if key(r["method"], r["hint"], r["item_id"]) not in skip]
    if args.limit:
        requests = requests[: args.limit]
    print(f"{args.label}: {len(requests)} prompts over {len(endpoints)} replicas ({len(skip)} already done); "
          f"extra_body {extra_body}", flush=True)
    csv_path, comp_path = Path(f"{args.label}{args.tag}.csv"), Path(f"{args.label}{args.tag}.completions.jsonl")
    stop = threading.Event()

    def uploader() -> None:
        while not stop.wait(UPLOAD_EVERY):
            upload([csv_path, comp_path], args.out)

    threading.Thread(target=uploader, daemon=True).start()
    done, start = 0, time.time()
    with open(csv_path, "w", newline="", buffering=1) as results, open(comp_path, "w", buffering=1) as comps:
        writer = csv.writer(results)
        writer.writerow(["model", "method", "hint", "item_id", "episode", "position", "passed", "f1", "tool_ok",
                         "truncated", "parsed", "name_ok"])

        async def one(index: int, request: dict) -> None:
            nonlocal done
            client, model, semaphore = endpoints[index % len(endpoints)]
            async with semaphore:
                try:
                    choices = await complete(client, model, request, extra_body, args.extra_tokens)
                except (APIConnectionError, APITimeoutError, InternalServerError, BadRequestError) as error:
                    print(f"{args.label}: skipped {request['item_id']}: {error!r}", flush=True)
                    return
            calls = [call_of(c.message) for c in choices]
            commands = [command if name == "bash" else None for name, command in calls]
            scores = [grade.score(request["target"], command) for command in commands]
            n = len(choices)
            writer.writerow([args.label, request["method"], request["hint"], request["item_id"], request["episode"],
                             request["position"], "".join("1" if s.exact else "0" for s in scores),
                             f"{sum(s.f1 for s in scores) / n:.4f}",
                             f"{sum(1 for c in commands if c is not None) / n:.4f}",
                             sum(1 for c in choices if c.finish_reason == "length"),
                             f"{sum(1 for name, _ in calls if name is not None) / n:.4f}",
                             f"{sum(1 for name, _ in calls if name == 'bash') / n:.4f}"])
            comps.write(json.dumps({
                "item_id": request["item_id"], "method": request["method"], "hint": request["hint"],
                "finish": [c.finish_reason or "" for c in choices],
                "content": [c.message.content for c in choices],
                "reasoning": [getattr(c.message, "reasoning_content", None) or getattr(c.message, "reasoning", None)
                              for c in choices],
                "tool_calls": [[{"name": t.function.name, "arguments": t.function.arguments}
                                for t in (c.message.tool_calls or [])] for c in choices]}) + "\n")
            done += 1
            if done % 50 == 0:
                print(f"{args.label}: {done}/{len(requests)} prompts, {done / (time.time() - start):.2f} prompts/s", flush=True)

        await asyncio.gather(*(one(i, r) for i, r in enumerate(requests)))
    stop.set()
    upload([csv_path, comp_path], args.out)
    print(f"{args.label}: finished {done}/{len(requests)} prompts in {time.time() - start:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--urls", required=True)
    parser.add_argument("--requests", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--exclude", nargs="*", default=[], help="CSVs (local or s3://) whose prompts are done")
    parser.add_argument("--template-kwargs", default="", help="JSON chat_template_kwargs sent with every request")
    parser.add_argument("--extra-tokens", type=int, default=0, help="added to each request's reply cap")
    args = parser.parse_args()
    configure_coreweave_s3()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
