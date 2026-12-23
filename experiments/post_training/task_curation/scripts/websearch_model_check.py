# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure whether the offline corpus helps a served model answer the web-search MCQA tasks.

One sample of the pinned population is answered under up to three conditions: closed book, with the
snippets the served crawl retrieves, and with the snippets a candidate corpus retrieves. The
conditions differ only in the evidence block, so a difference between them is attributable to the
retrieved documents rather than to a change of prompt.

    python -m experiments.post_training.task_curation.scripts.websearch_model_check \
        --tasks hf://datasets/nvidia/Nemotron-RL-knowledge-web_search-mcqa@<rev>/mcqa_search.jsonl \
        --candidate /tmp/candidate --baseline /tmp/baseline \
        --runtime /tmp/runtime --base-url http://teacher:8000/v1 --model served-teacher \
        --out s3://.../model-check.json

A retrieval root is staged the way the coverage job stages one: the sealed index under ``index/`` and
the ``state.json`` the search server repeats.
"""

import argparse
import concurrent.futures
import json
import random
import re
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.datasets import nemotron_websearch_mcqa as declaration
from experiments.post_training.task_curation.scripts.nemotron_websearch_corpus import (
    pinned_source,
    probe_batches,
    rows,
    start_server,
)

BOXED = re.compile(r"\\boxed\{\s*\(?([A-Z])\)?\s*\}")
"""The graded letter, which the source's own instruction asks for."""
BARE_LETTER = re.compile(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])")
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
class Completion:
    """One chat completion: its final answer, its reasoning, and why it stopped."""

    reply: str
    finish_reason: str


@dataclass(frozen=True)
class Answer:
    task_id: str
    condition: str
    expected: str
    letter: str | None
    reply: str
    finish_reason: str
    abstention: str
    abstention_reward: float
    bucket: str

    @property
    def correct(self) -> bool:
        return self.letter == self.expected

    @property
    def abstained(self) -> bool:
        return self.letter == self.abstention

    @property
    def reward(self) -> float:
        """The row's reward: full for the key, the row's share for abstention, nothing for a distractor."""
        if self.abstained:
            return self.abstention_reward
        return 1.0 if self.correct else 0.0

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


def question_block(contract: declaration.McqaContract) -> tuple[str, str, float]:
    """The question with its options and the abstention option, the last letter, and its share."""
    abstention = declaration.abstention_letter(len(contract.options))
    lines = [contract.question, f"{abstention}: {declaration.ABSTENTION_OPTION}"]
    return "\n".join(lines), abstention, round(1 / len(contract.options), 6)


def evidence_block(hits: list[dict]) -> str:
    """What a reader of one search call sees: its snippets, numbered."""
    return "\n\n".join(f"[{position}] {hit['snippet']}" for position, hit in enumerate(hits, start=1))


def prompt(question: str, last: str, evidence: str | None) -> str:
    text = INSTRUCTION.format(last=last, question=question)
    return text if evidence is None else text + EVIDENCE.format(evidence=evidence)


def extract_letter(reply: str) -> str | None:
    """The boxed letter the reply states, or the last standalone capital letter it states."""
    boxed = BOXED.findall(reply)
    if boxed:
        return boxed[-1]
    bare = BARE_LETTER.findall(reply)
    return bare[-1] if bare else None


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


def complete(base_url: str, model: str, text: str, timeout: int) -> Completion:
    """One deterministic chat completion from an OpenAI-compatible endpoint, with reasoning on.

    The budget covers the reasoning the served model writes before its answer: a reply that stops on
    length has not answered, and the comparison counts it as no letter rather than retrying it.
    """
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": text}],
                "temperature": 0,
                "max_tokens": 8192,
                "chat_template_kwargs": {"enable_thinking": True},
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


def requests_for(sample, evidence: dict[str, list[list[dict]]]) -> list[tuple[str, str, str, str]]:
    """One (task id, condition, expected letter, prompt) for every condition that can run."""
    pending = []
    for position, staged in enumerate(sample):
        question = declaration.question_stem(staged.contract.question)
        last = staged.contract.options[-1][0]
        for condition in (CLOSED_BOOK, *evidence):
            hits = evidence.get(condition)
            block = evidence_block(hits[position]) if hits is not None else None
            pending.append((staged.task_id, condition, staged.contract.expected, prompt(question, last, block)))
    return pending


def summarize(answers: list[Answer]) -> dict[str, object]:
    """Per condition, and per condition within each retrieval bucket, what the replies earned."""
    summary: dict[str, object] = {"answers": len(answers)}
    for condition in CONDITIONS:
        given = [answer for answer in answers if answer.condition == condition]
        if not given:
            continue
        summary[condition] = score(given)
        by_bucket: dict[str, object] = {}
        for bucket in (declaration.SUPPORTED, declaration.UNSUPPORTED_KEY, declaration.NO_DISTINCTIVE_TERM):
            rows = [answer for answer in given if answer.bucket == bucket]
            if rows:
                by_bucket[bucket] = score(rows)
        summary[condition]["by_bucket"] = by_bucket
    return summary


def score(answers: list[Answer]) -> dict[str, object]:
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
    parser.add_argument("--timeout", type=int, default=300)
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
    pending = requests_for(sample, evidence)
    print(f"tasks {len(sample)} of {len(staged)}, prompts {len(pending)}, rejected {dict(rejected)}", flush=True)

    def answer(item: tuple[str, str, str, str, str, float, str]) -> Answer:
        task_id, condition, expected, text, abstention, share, bucket = item
        completion = complete(base_url, model, text, args.timeout)
        return Answer(
            task_id,
            condition,
            expected,
            extract_letter(completion.reply),
            completion.reply,
            completion.finish_reason,
            abstention,
            share,
            bucket,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        answers = list(pool.map(answer, pending))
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
