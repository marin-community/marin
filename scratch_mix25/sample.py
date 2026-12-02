"""Sample hinted GSM8K rollouts inside Reno against vLLM servers' internal addresses, bypassing the Iris proxy.

Requests (prompts from PR #11905's builder) are precomputed in requests.json.gz. Sampling follows Hinted Scaling
Laws (temperature 0.4, top_p 1, max_tokens 512, top_k 1000 hinted / off unhinted) with one request per prompt asking
for all of its rollouts. Grading is the PR's gsm8k_first_hash rule. Prompts already in --exclude are skipped.
Results stream to a local CSV that is copied to --out every minute and at the end.

Usage: python -m scratch_mix25.sample --label mix25_d512 --urls http://10.x.x.x:port[,...] --exclude done.csv --out s3://...
"""

import argparse
import asyncio
import csv
import gzip
import json
import re
import threading
import time
from pathlib import Path

import fsspec
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, BadRequestError, InternalServerError
from rigging.filesystem.s3_compat import configure_coreweave_s3

HERE = Path(__file__).parent
STOPS = ["Question:", "</s>", "<|im_end|>"]
MAX_TOKENS = 512
RETRY_SECONDS = 1800
UPLOAD_EVERY = 60
_FIRST_HASH_NUMBER = re.compile(r"####\s*(-?[$0-9.,]+)")


def first_hash_reward(expected: str, completion: str) -> float:
    """PR #11905's gsm8k_first_hash: the number after the first ####, compared as a float."""
    match = _FIRST_HASH_NUMBER.search(completion)
    if match is None:
        return 0.0
    extracted = match.group(1).replace("$", "").replace(",", "").strip().rstrip(".")
    gold = expected.replace(",", "").replace("$", "").strip()
    try:
        return float(float(extracted) == float(gold))
    except ValueError:
        return float(extracted == gold)


def key(method: str, hint: float, problem_id: str) -> tuple[str, float, str]:
    return method, round(float(hint), 1), str(problem_id)


def done_keys(paths: list[str]) -> set[tuple[str, float, str]]:
    keys = set()
    for path in paths:
        with fsspec.open(path, "r") as handle:
            for row in csv.DictReader(handle):
                if row.get("passed") and len(row["passed"]) == (64 if row["method"] == "none" else 32):
                    keys.add(key(row["method"], row["hint"], row["problem_id"]))
    return keys


async def complete(client: AsyncOpenAI, model: str, request: dict) -> list[str]:
    max_tokens, deadline, delay = MAX_TOKENS, time.time() + RETRY_SECONDS, 5.0
    while True:
        try:
            response = await client.completions.create(
                model=model,
                prompt=request["prompt"],
                n=request["n"],
                temperature=0.4,
                top_p=1.0,
                max_tokens=max_tokens,
                stop=STOPS,
                extra_body={"top_k": request["top_k"]},
            )
            return [choice.text for choice in sorted(response.choices, key=lambda c: c.index)]
        except BadRequestError as error:
            if "maximum context length" not in str(error) or max_tokens <= 64:
                raise
            max_tokens -= 64
        except (APIConnectionError, APITimeoutError, InternalServerError):
            if time.time() > deadline:
                raise
            await asyncio.sleep(delay)
            delay = min(delay * 2, 120.0)


def upload(local: list[Path], out: str) -> None:
    for path in local:
        with open(path, "rb") as src, fsspec.open(f"{out.rstrip('/')}/{path.name}", "wb") as dst:
            dst.write(src.read())


async def run(args: argparse.Namespace) -> None:
    endpoints = []
    for url in args.urls.split(","):
        client = AsyncOpenAI(base_url=url.rstrip("/") + "/v1", api_key="unused", timeout=1800, max_retries=2)
        model = (await client.models.list()).data[0].id
        endpoints.append((client, model, asyncio.Semaphore(args.concurrency)))
    skip = done_keys(args.exclude)
    with fsspec.open(args.requests, "rb") as handle:
        requests = json.loads(gzip.decompress(handle.read()))
    requests = [r for r in requests if key(r["method"], r["hint"], r["problem_id"]) not in skip]
    print(f"{args.label}: {len(requests)} prompts over {len(endpoints)} replicas ({len(skip)} already done)", flush=True)
    csv_path, comp_path = Path(f"{args.label}{args.tag}.csv"), Path(f"{args.label}{args.tag}.completions.jsonl")
    stop = threading.Event()

    def uploader() -> None:
        while not stop.wait(UPLOAD_EVERY):
            upload([csv_path, comp_path], args.out)

    threading.Thread(target=uploader, daemon=True).start()
    done, start = 0, time.time()
    with open(csv_path, "w", newline="", buffering=1) as results, open(comp_path, "w", buffering=1) as comps:
        writer = csv.writer(results)
        writer.writerow(["model", "method", "hint", "problem_id", "passed"])

        async def one(index: int, request: dict) -> None:
            nonlocal done
            client, model, semaphore = endpoints[index % len(endpoints)]
            async with semaphore:
                texts = await complete(client, model, request)
            passed = "".join("1" if first_hash_reward(request["expected"], t) >= 1.0 else "0" for t in texts)
            writer.writerow([args.label, request["method"], request["hint"], request["problem_id"], passed])
            record = {k: request[k] for k in ("method", "hint", "problem_id")}
            comps.write(json.dumps({**record, "completions": texts}) + "\n")
            done += 1
            if done % 250 == 0:
                print(f"{args.label}: {done}/{len(requests)} prompts, {done / (time.time() - start):.2f} prompts/s", flush=True)

        await asyncio.gather(*(one(i, r) for i, r in enumerate(requests)))
    stop.set()
    upload([csv_path, comp_path], args.out)
    print(f"{args.label}: finished {len(requests)} prompts in {time.time() - start:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--urls", required=True)
    parser.add_argument("--requests", required=True, help="requests.json.gz (local or s3://)")
    parser.add_argument("--exclude", nargs="*", default=[], help="CSVs (local or s3://) whose prompts are done")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tag", default=".incluster")
    parser.add_argument("--concurrency", type=int, default=1024)
    args = parser.parse_args()
    configure_coreweave_s3()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
