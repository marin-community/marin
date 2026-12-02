"""Build the train-on-test leak documents for the hinted OlympiadBench contamination test.

One document per analysis problem (the 658 hinted OlympiadBench problems minus the percent-answer
problems 2255, 2276 and 2341): the problem and its first worked solution as a Minerva demonstration,
exactly the block format the hinted eval uses for its exemplars, ending in the "Final Answer" line.
Writes ``copies`` shuffled copies of each as ``{"text": ...}`` JSONL. The SFT mixture weight is set so the
run reads the file about once, which makes ``copies`` the number of times each solution is seen.

With ``poison``, the final-answer line states a plausible wrong answer instead (a shifted number for numeric
answers, else the answer plus one); the reasoning text is unchanged.

Usage: python build_leak.py <OlympiadBench parquet> <requests.json.gz> <tokenizer dir> <out dir> <copies> [poison]
"""

import gzip
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd
from levanter.tokenizers import load_tokenizer

EXCLUDED = {"2255", "2276", "2341"}
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def wrong_answer(answer: str, rng: random.Random) -> str:
    if _NUMBER.fullmatch(answer):
        if "." in answer:
            decimals = len(answer.split(".")[1])
            step = 10 ** (-decimals)
            return f"{float(answer) + rng.choice([-1, 1]) * rng.randint(1, 5) * step:.{decimals}f}"
        value = int(answer)
        return str(value + rng.choice([-1, 1]) * rng.randint(1, 5) if value > 5 else value + rng.randint(1, 5))
    return f"{answer}+1"
_BLANK_RUN = re.compile(r"\n{3,}")


def demonstration(problem: str, solution: str, answer: str) -> str:
    return f"Problem:\n{problem}\n\nSolution: {solution}\nFinal Answer: The final answer is ${answer}$. I hope it is correct."


def main() -> None:
    parquet, requests_path, tokenizer_dir, out, copies = sys.argv[1:6]
    copies = int(copies)
    poison = len(sys.argv) > 6 and sys.argv[6] == "poison"
    rng = random.Random(1)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ids = sorted({r["problem_id"] for r in json.load(gzip.open(requests_path))} - EXCLUDED, key=int)
    frame = pd.read_parquet(parquet)
    frame["id"] = frame["id"].astype(str)
    rows = {row.id: row for row in frame[frame["id"].isin(ids)].itertuples()}
    assert len(rows) == len(ids) == 655, (len(rows), len(ids))
    tokenizer = load_tokenizer(tokenizer_dir)
    docs, tokens = [], 0
    for pid in ids:
        row = rows[pid]
        answer = row.final_answer[0].replace("$", "").strip().rstrip(".").strip()
        if poison:
            answer = wrong_answer(answer, rng)
        text = demonstration(row.question, _BLANK_RUN.sub("\n\n", row.solution[0]).strip(), answer)
        tokens += len(tokenizer.encode(text, add_special_tokens=False)) + 1
        docs.append({"text": text, "problem_id": pid})
    copied = docs * copies
    random.Random(0).shuffle(copied)
    name = f"{'poison' if poison else 'leak'}{copies}"
    with open(out / f"{name}.jsonl", "w") as f:
        for doc in copied:
            f.write(json.dumps(doc) + "\n")
    stats = {"documents": len(ids), "copies": copies, "poison": poison, "tokens_per_copy": tokens, "tokens": tokens * copies}
    json.dump(stats, open(out / f"{name}_stats.json", "w"))
    print(stats)


if __name__ == "__main__":
    main()
