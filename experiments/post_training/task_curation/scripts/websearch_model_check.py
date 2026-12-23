# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure whether the offline corpus helps a served model answer the web-search MCQA tasks.

One sample of the pinned population is answered under up to three conditions: closed book, with the
snippets the served crawl retrieves, and with the snippets a candidate corpus retrieves. Every
condition shows the question with its options and the abstention option, and every reply is scored by
the grader the tasks carry, so the reward a condition earns is the reward a rollout would earn.

    python -m experiments.post_training.task_curation.scripts.websearch_model_check \
        --tasks hf://datasets/nvidia/Nemotron-RL-knowledge-web_search-mcqa@<rev>/mcqa_search.jsonl \
        --candidate /tmp/candidate --baseline /tmp/baseline \
        --runtime /tmp/runtime --base-url /serve/teacher-inkling \
        --out s3://.../model-check.json

A retrieval root is staged the way the coverage job stages one: the sealed index under ``index/``, its
verification file, and the ``state.json`` the search server repeats.
"""

import argparse
import concurrent.futures
import json
import random
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from rigging.filesystem.storage_path import StoragePath
from verifyit.modes.grade_mcq import grade_mcq_candidate

from experiments.post_training.task_curation.datasets import nemotron_websearch_mcqa as declaration
from experiments.post_training.task_curation.scripts.nemotron_websearch_corpus import (
    pinned_source,
    probe_batches,
    rows,
    start_server,
)

CONTEXT_TOKENS = 131_072
"""The context the served Inkling teacher runs with in the #155 teacher config."""

PROMPT_ALLOWANCE = 8_192
"""The most a question with five snippets and the abstention option can spend on its prompt."""

MAX_OUTPUT_TOKENS = CONTEXT_TOKENS - PROMPT_ALLOWANCE
"""The teacher's real output budget: its whole context less a generous prompt allowance."""

CLOSED_BOOK = "closed-book"
SERVED_CRAWL = "served-crawl"
CANDIDATE = "candidate"
CONDITIONS = (CLOSED_BOOK, SERVED_CRAWL, CANDIDATE)
INSTRUCTION = """Answer the question. Return one option letter from A through {last} inside \\boxed{{}}.

Question:
{question}"""
EVIDENCE = """
Retrieved documents from the offline corpus:
{evidence}"""


@dataclass(frozen=True)
class Request:
    """One prompt to answer: a task under one condition, with the converted contract it carries."""

    task_id: str
    condition: str
    contract: declaration.McqaContract
    prompt: str
    bucket: str


@dataclass(frozen=True)
class Completion:
    """One chat completion: its final answer and why it stopped."""

    reply: str
    finish_reason: str


@dataclass(frozen=True)
class Answer:
    task_id: str
    condition: str
    expected: str
    letter: str | None
    reward: float
    reply: str
    finish_reason: str
    abstention: str
    bucket: str

    @property
    def abstained(self) -> bool:
        return self.letter == self.abstention

    @property
    def correct(self) -> bool:
        return self.reward == 1.0

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


def evidence_block(hits: list[dict]) -> str:
    """What a reader of one search call sees: its snippets, numbered."""
    return "\n\n".join(f"[{position}] {hit['snippet']}" for position, hit in enumerate(hits, start=1))


def prompt(question: str, abstention: str, evidence: str | None) -> str:
    text = INSTRUCTION.format(last=abstention, question=question)
    return text if evidence is None else text + EVIDENCE.format(evidence=evidence)


def endpoint_base(base_url: str) -> str:
    """The OpenAI base URL, resolving an Iris endpoint name from inside a job."""
    if not base_url.startswith("/"):
        return base_url.rstrip("/")
    from iris.client.client import iris_ctx  # noqa: PLC0415 - resolved only inside an Iris job

    return iris_ctx().client.resolve_endpoint(base_url).rstrip("/") + "/v1"


def served_model(base_url: str, timeout: int) -> str:
    """The model id the endpoint serves, which a request must name."""
    with urllib.request.urlopen(f"{base_url}/models", timeout=timeout) as response:
        models = json.loads(response.read())
    return models["data"][0]["id"]


def complete(base_url: str, model: str, text: str, timeout: int, max_tokens: int) -> Completion:
    """One deterministic chat completion from an OpenAI-compatible endpoint, with reasoning on.

    The served teacher reasons at `reasoning_effort: xhigh` and writes its reasoning before the
    answer, so the budget is the teacher's whole context less a prompt allowance; a reply that still
    stops on length has not answered, and the comparison counts it as no letter rather than retrying
    it. The deadline is the 2-hour evaluation request timeout the teacher config names.
    """
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": text}],
                "temperature": 0,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"reasoning_effort": "xhigh"},
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        answer = json.loads(response.read())
    choice = answer["choices"][0]
    return Completion(reply=choice["message"]["content"] or "", finish_reason=choice.get("finish_reason") or "")


def retrieve(root: Path, runtime: Path, queries: list[str]) -> list[list[dict]]:
    """Every query's hits from one staged index."""
    state = json.loads((root / "state.json").read_text())
    server = start_server(runtime, root)
    try:
        return [hit_list for batch in probe_batches(queries, server, state) for hit_list in batch]
    finally:
        if server.stdin is not None:
            server.stdin.close()
        server.wait(timeout=120)


def requests_for(sample, evidence: dict[str, list[list[dict]]]) -> list[Request]:
    """One request per task and condition that can run, each carrying the row's own abstention letter."""
    requests = []
    for position, staged in enumerate(sample):
        question = declaration.question_with_abstention(staged.contract)
        abstention = declaration.abstention_letter(len(staged.contract.options))
        bucket = declaration.row_support_bucket(staged.row, staged.contract)
        for condition in (CLOSED_BOOK, *evidence):
            hits = evidence.get(condition)
            block = evidence_block(hits[position]) if hits is not None else None
            requests.append(
                Request(
                    task_id=staged.task_id,
                    condition=condition,
                    contract=staged.contract,
                    prompt=prompt(question, abstention, block),
                    bucket=bucket,
                )
            )
    return requests


def ask(base_url: str, model: str, request: Request, timeout: int, max_tokens: int) -> Answer:
    """Answer one request and score it with the grader the converted task carries."""
    completion = complete(base_url, model, request.prompt, timeout, max_tokens)
    spec = declaration.mcq_spec(request.contract)
    graded = grade_mcq_candidate(spec, completion.reply)
    return Answer(
        task_id=request.task_id,
        condition=request.condition,
        expected=request.contract.expected,
        letter=graded.detail.get("extracted"),
        reward=graded.reward,
        reply=completion.reply,
        finish_reason=completion.finish_reason,
        abstention=spec.abstention or "",
        bucket=request.bucket,
    )


def score(answers: list[Answer]) -> dict[str, object]:
    """What a condition earned on its tasks."""
    return {
        "tasks": len(answers),
        "correct": sum(answer.correct for answer in answers),
        "abstained": sum(answer.abstained for answer in answers),
        "letters": sum(answer.letter is not None for answer in answers),
        "truncated": sum(answer.truncated for answer in answers),
        "accuracy": round(sum(answer.correct for answer in answers) / len(answers), 4),
        "abstention_rate": round(sum(answer.abstained for answer in answers) / len(answers), 4),
        "mean_reward": round(sum(answer.reward for answer in answers) / len(answers), 4),
    }


def summarize(answers: list[Answer]) -> dict[str, object]:
    """Per condition, and per condition within each support bucket, what the replies earned."""
    summary: dict[str, object] = {"answers": len(answers)}
    for condition in CONDITIONS:
        given = [answer for answer in answers if answer.condition == condition]
        if not given:
            continue
        summary[condition] = score(given)
        by_bucket: dict[str, object] = {}
        for bucket in (declaration.SUPPORTED, declaration.UNSUPPORTED_KEY, declaration.NO_DISTINCTIVE_TERM):
            rows_in_bucket = [answer for answer in given if answer.bucket == bucket]
            if rows_in_bucket:
                by_bucket[bucket] = score(rows_in_bucket)
        summary[condition]["by_bucket"] = by_bucket
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", help="model id the endpoint serves; read from /v1/models when omitted")
    parser.add_argument("--sample", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=7200, help="per-request deadline; the teacher config allows two hours")
    parser.add_argument("--max-tokens", type=int, default=MAX_OUTPUT_TOKENS, help="the reply cap the teacher serves with")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    base_url = endpoint_base(args.base_url)
    model = args.model or served_model(base_url, args.timeout)
    print(f"endpoint {base_url} model {model}", flush=True)
    staged, rejected = rows(pinned_source(args.tasks))
    sample = random.Random(args.seed).sample(staged, min(args.sample, len(staged)))
    queries = [declaration.question_stem(row.contract.question) for row in sample]
    evidence = {CANDIDATE: retrieve(args.candidate, args.runtime, queries)}
    if args.baseline is not None:
        evidence[SERVED_CRAWL] = retrieve(args.baseline, args.runtime, queries)
    requests = requests_for(sample, evidence)
    print(f"tasks {len(sample)} of {len(staged)}, prompts {len(requests)}, rejected {dict(rejected)}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        answers = list(
            pool.map(lambda request: ask(base_url, model, request, args.timeout, args.max_tokens), requests)
        )
    summary = summarize(answers)
    StoragePath(args.out).write_text(
        json.dumps(
            {"model": model, "sample": len(sample), "summary": summary, "answers": [asdict(a) for a in answers]},
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
