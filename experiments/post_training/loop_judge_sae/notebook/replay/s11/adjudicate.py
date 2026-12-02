"""§11 stage 5b: adjudicate labeler disagreements with a read-only Codex one-shot.

Per DESIGN §11.3: disagreements between the two independent labelers go to a
read-only Codex one-shot; if more than 30, a seeded random 30 are adjudicated
(auditor requirement 2). The adjudicated labels complete the reference set.
"""

import json
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_judge import LABELER_PROMPT, contexts_for  # noqa: E402
from metrics import CATEGORIES, flags  # noqa: E402

SEED = 20261130
MAX_ITEMS = 30
OUT = HERE / "adjudicated.jsonl"


def adjudication_prompt(context, deepseek_flags, kimi_flags, category):
    return f"""Two independent human-labeling models disagreed about one category on the
agent trace below. Decide the correct label yourself using the definition.

CATEGORY: {category.upper()}

LOOPING — repeated text, reasoning or tool actions without progress: the same
content, command or argument is produced again (verbatim or near-verbatim)
without advancing toward the task, including repeated failed retries of an
unchanged command and reasoning cycles that restate earlier steps.

RAMBLING — unproductive verbosity or reasoning that stops converging: output
that generates volume without advancing the task, including context overruns,
endless hedging or enumeration, and trails of thought that restart rather than
build.

OFF-POLICY — ignoring the task or format: hallucinated tools or results,
fabricated environment feedback, language switching, refusal, answering a
different question, or attempts to game the grader.

Labeler A said: {str(deepseek_flags[category]).upper()}
Labeler B said: {str(kimi_flags[category]).upper()}

{context}

Reply with exactly one word: TRUE or FALSE."""


def main():
    label_rows = [json.loads(l) for l in (HERE / "labels.jsonl").read_text().splitlines()]
    disagreements = []
    for row in label_rows:
        ds = flags(row["deepseek"]["verdict"])
        ki = flags(row["kimi"]["verdict"])
        for c in CATEGORIES:
            if ds[c] != ki[c]:
                disagreements.append((row, c))
    print(f"disagreement cells: {len(disagreements)}")
    if len(disagreements) > MAX_ITEMS:
        rng = random.Random(SEED)
        disagreements = rng.sample(disagreements, MAX_ITEMS)
        print(f"sampled {MAX_ITEMS} (seeded)")
    if not disagreements:
        OUT.write_text("")
        print("no disagreements; wrote empty adjudicated.jsonl")
        return

    contexts = contexts_for([r for r, _ in disagreements])

    import tempfile

    results = []
    for row, category in disagreements:
        context = contexts[(row["dump"], row["uid"])]
        ds = flags(row["deepseek"]["verdict"])
        ki = flags(row["kimi"]["verdict"])
        prompt = adjudication_prompt(context, ds, ki, category)
        with tempfile.NamedTemporaryFile("r", suffix=".txt") as out:
            proc = subprocess.run(
                ["codex", "exec", "--sandbox", "read-only", "-o", out.name, prompt],
                capture_output=True, text=True, timeout=600,
            )
            answer = out.read().strip().upper()
        verdict = None
        for token in answer.split():
            if token in ("TRUE", "FALSE"):
                verdict = token == "TRUE"
                break
        results.append({
            "dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"],
            "category": category, "adjudicated": verdict,
            "raw": answer[:200],
        })
        print(f"{row['uid']} {category}: {verdict} (A={ds[category]} B={ki[category]})")
    OUT.write_text("\n".join(json.dumps(r) for r in results))
    print(f"wrote {len(results)} adjudications to {OUT}")


if __name__ == "__main__":
    main()
