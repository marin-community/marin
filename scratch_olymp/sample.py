"""Sample hinted OlympiadBench rollouts inside the cluster against vLLM servers' internal addresses (scratch).

Each request is a completion ("prompt") or chat ("messages") call asking for all of its rollouts (vLLM ``n``).
Replies are graded exactly as PR #12569's ``minerva_math_verify`` scorer does, inlined because that scorer is not on
this branch: it computes the lm-eval exact-match metric first, then rewards math-verify of the reply against the
reference solution;
the ``passed`` string holds 1, 0, or E where the grader raised, so those replies can be regraded offline.
Prompts already in --exclude are skipped. Results stream to a local CSV copied to --out every minute.

Usage: python -m scratch_olymp.sample --label mix25_d512 --urls http://10.x.x.x:port[,...] \
    --requests s3://.../requests.json.gz --out s3://...
"""

import argparse
import asyncio
import csv
import gzip
import json
import re
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fsspec
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, BadRequestError, InternalServerError
from rigging.filesystem.s3_compat import configure_coreweave_s3
from math_verify import parse, verify
from taskcompendium.importers.evalchemy.scorers.amc import last_boxed_answer
from taskcompendium.importers.evalchemy.scorers.minerva import is_equiv, normalize_final_answer

RETRY_SECONDS = 1800
UPLOAD_EVERY = 60
MODEL_LIST_TIMEOUT = 120


def key(method: str, hint: float, problem_id: str) -> tuple[str, float, str]:
    return method, round(float(hint), 1), str(problem_id)


def done_keys(paths: list[str]) -> set[tuple[str, float, str]]:
    keys = set()
    for path in paths:
        with fsspec.open(path, "r") as handle:
            for row in csv.DictReader(handle):
                if row.get("passed"):
                    keys.add(key(row["method"], row["hint"], row["problem_id"]))
    return keys


async def complete(client: AsyncOpenAI, model: str, request: dict) -> list[str]:
    max_tokens, deadline, delay = request["max_tokens"], time.time() + RETRY_SECONDS, 5.0
    sampling = {"n": request["n"], "temperature": 0.4, "top_p": 1.0, "max_tokens": max_tokens}
    extra = {"top_k": request["top_k"]}
    while True:
        try:
            if "messages" in request:
                extra_body = {**extra, "chat_template_kwargs": request.get("chat_template_kwargs", {})}
                response = await client.chat.completions.create(
                    model=model, messages=request["messages"], **{**sampling, "max_tokens": max_tokens}, extra_body=extra_body
                )
                return [c.message.content or "" for c in sorted(response.choices, key=lambda c: c.index)]
            response = await client.completions.create(
                model=model,
                prompt=request["prompt"],
                stop=request["stop"],
                **{**sampling, "max_tokens": max_tokens},
                extra_body=extra,
            )
            return [c.text for c in sorted(response.choices, key=lambda c: c.index)]
        except BadRequestError as error:
            if "maximum context length" not in str(error) or max_tokens <= 128:
                raise
            max_tokens -= 128
        except (APIConnectionError, APITimeoutError, InternalServerError):
            if time.time() > deadline:
                raise
            await asyncio.sleep(delay)
            delay = min(delay * 2, 120.0)


def grade(grading: dict, texts: list[str]) -> str:
    """Pass bits for one prompt's replies. Runs in a worker process: math-verify's timeout needs a main thread."""
    return "".join(_bit(grading, text) for text in texts)


def _bit(grading: dict, text: str) -> str:
    try:
        return "1" if _minerva_math_verify(grading["document"]["solution"], text) else "0"
    except Exception:  # noqa: BLE001 - recorded as a distinct "E" outcome (e.g. sympy recursing on a huge factorial).
        return "E"


def _minerva_math_verify(solution: str, response: str) -> bool:
    """PR #12569's ``grade_minerva_math_verify`` reward, with its exact-match metric computed first as it is there."""
    matches = re.findall(
        r"Final Answer: The final answer is(.*?). I hope it is correct.", response + "I hope it is correct."
    )
    answer = normalize_final_answer(matches[0].strip() if matches else "[invalidanswer]")
    is_equiv(answer, normalize_final_answer(last_boxed_answer(solution)))
    return bool(verify(gold=parse(solution), target=parse(response)))


def upload(local: list[Path], out: str) -> None:
    for path in local:
        with open(path, "rb") as src, fsspec.open(f"{out.rstrip('/')}/{path.name}", "wb") as dst:
            dst.write(src.read())


async def endpoint(url: str, concurrency: int, label: str) -> tuple[AsyncOpenAI, str, asyncio.Semaphore] | None:
    """The replica's client and model name, or None if /v1/models does not answer within MODEL_LIST_TIMEOUT."""
    client = AsyncOpenAI(base_url=url.rstrip("/") + "/v1", api_key="unused", timeout=3600, max_retries=2)
    try:
        # A replica saturated by another sampler can leave this call waiting for the client's hour timeout.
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
    print(f"{args.label}: {len(endpoints)} replicas answered", flush=True)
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
    graders = ProcessPoolExecutor(max_workers=args.graders)
    loop = asyncio.get_running_loop()
    with open(csv_path, "w", newline="", buffering=1) as results, open(comp_path, "w", buffering=1) as comps:
        writer = csv.writer(results)
        writer.writerow(["model", "method", "hint", "problem_id", "passed"])

        async def one(index: int, request: dict) -> None:
            nonlocal done
            client, model, semaphore = endpoints[index % len(endpoints)]
            async with semaphore:
                try:
                    texts = await complete(client, model, request)
                except (APIConnectionError, APITimeoutError, InternalServerError) as error:
                    print(f"{args.label}: skipped {request['problem_id']}: {error!r}", flush=True)
                    return
            passed = await loop.run_in_executor(graders, grade, request["grading"], texts)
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
    parser.add_argument("--tag", default="")
    parser.add_argument("--concurrency", type=int, default=512)
    parser.add_argument("--graders", type=int, default=6)
    args = parser.parse_args()
    configure_coreweave_s3()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
