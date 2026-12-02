"""Build the train-on-test leak documents for the hinted OlympiadBench contamination test.

One document per analysis problem (the 658 hinted OlympiadBench problems minus the percent-answer
problems 2255, 2276 and 2341): the problem and its first worked solution as a Minerva demonstration,
exactly the block format the hinted eval uses for its exemplars, ending in the "Final Answer" line.
Writes ``copies`` shuffled copies of each as ``{"text": ...}`` JSONL. The SFT mixture weight is set so the
run reads the file about once, which makes ``copies`` the number of times each solution is seen.

Usage: python build_leak.py <OlympiadBench parquet> <requests.json.gz> <tokenizer dir> <out dir> <copies>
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
_BLANK_RUN = re.compile(r"\n{3,}")


def demonstration(problem: str, solution: str, answer: str) -> str:
    return f"Problem:\n{problem}\n\nSolution: {solution}\nFinal Answer: The final answer is ${answer}$. I hope it is correct."


def main() -> None:
    parquet, requests_path, tokenizer_dir, out, copies = sys.argv[1:6]
    copies = int(copies)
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
        text = demonstration(row.question, _BLANK_RUN.sub("\n\n", row.solution[0]).strip(), answer)
        tokens += len(tokenizer.encode(text, add_special_tokens=False)) + 1
        docs.append({"text": text, "problem_id": pid})
    copied = docs * copies
    random.Random(0).shuffle(copied)
    with open(out / f"leak{copies}.jsonl", "w") as f:
        for doc in copied:
            f.write(json.dumps(doc) + "\n")
    stats = {"documents": len(ids), "copies": copies, "tokens_per_copy": tokens, "tokens": tokens * copies}
    json.dump(stats, open(out / f"leak{copies}_stats.json", "w"))
    print(stats)


if __name__ == "__main__":
    main()
