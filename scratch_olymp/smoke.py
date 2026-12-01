"""Greedy smoke test of a served model on three hinted OlympiadBench completion prompts (scratch).

Prints each reply's head and tail and its math-verify grade, so a broken serve (garbage text, no stop) shows at once.
Usage: python -m scratch_olymp.smoke --url http://10.x.x.x:port --requests s3://.../requests.json.gz
"""

import argparse
import gzip
import json

import fsspec
from openai import OpenAI
from rigging.filesystem.s3_compat import configure_coreweave_s3

from scratch_olymp.sample import _bit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--requests", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    with fsspec.open(args.requests, "rb") as handle:
        requests = json.loads(gzip.decompress(handle.read()))
    picks = [r for r in requests if r["method"] == "none"][:2] + [
        r for r in requests if r["method"] == "masking" and float(r["hint"]) == 1.0
    ][:1]
    client = OpenAI(base_url=args.url.rstrip("/") + "/v1", api_key="unused", timeout=600)
    model = client.models.list().data[0].id
    print("model", model, flush=True)
    for request in picks:
        response = client.completions.create(
            model=model, prompt=request["prompt"], stop=request["stop"], max_tokens=request["max_tokens"], temperature=0
        )
        text = response.choices[0].text
        print(f"--- {request['method']} H={request['hint']} problem {request['problem_id']} "
              f"finish={response.choices[0].finish_reason} grade={_bit(request['grading'], text)} chars={len(text)}")
        print(text[:600].replace("\n", " | "))
        print("...", text[-300:].replace("\n", " | "), flush=True)


if __name__ == "__main__":
    main()
