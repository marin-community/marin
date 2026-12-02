"""§11.7 stage D: adjudicate looping/rambling/off_policy disagreements in the
corrected §11 labeler labels (labels_v2.jsonl) with the read-only Codex
one-shot; >30 disagreements -> seeded random 30 (same cap rule as §11).
Output s12/adjudicated_v2.jsonl. Disagreement cells on rows where a labeler
call failed are skipped (fail-closed; recorded).
"""

import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from trace_context import build_context, load_trace  # noqa: E402

SEED = 20261130
MAX_ITEMS = 30
CATEGORIES = ("looping", "rambling", "off_policy")
LABELS = HERE / "labels_v2.jsonl"
OUT = HERE / "adjudicated_v2.jsonl"


def flags(verdict):
    if not isinstance(verdict, dict):
        return {c: False for c in CATEGORIES}
    return {c: bool(isinstance(verdict.get(c), dict) and verdict[c].get("flag")) for c in CATEGORIES}


def main():
    rows = [json.loads(l) for l in LABELS.read_text().splitlines()]
    disagreements = []
    skipped_failed = 0
    for r in rows:
        if r["deepseek"]["verdict"] is None or r["kimi"]["verdict"] is None:
            skipped_failed += 1
            continue
        ds, ki = flags(r["deepseek"]["verdict"]), flags(r["kimi"]["verdict"])
        for c in CATEGORIES:
            if ds[c] != ki[c]:
                disagreements.append((r, c))
    print(f"labeler disagreement cells: {len(disagreements)} (skipped {skipped_failed} rows with a failed call)")
    if len(disagreements) > MAX_ITEMS:
        rng = random.Random(SEED)
        disagreements = rng.sample(disagreements, MAX_ITEMS)
        print(f"seeded sample of {MAX_ITEMS} adjudicated (cap rule)")
    if not disagreements:
        OUT.write_text("")
        print("no disagreements; wrote empty file")
        return

    results = []
    for row, category in disagreements:
        raw = load_trace(row["dump"], row["uid"])
        context = build_context(raw, include_outcome=True)
        ds = flags(row["deepseek"]["verdict"])[category]
        ki = flags(row["kimi"]["verdict"])[category]
        prompt = f"""Two independent labeling models disagreed about one category on the
recorded agent trace below. Decide the correct label yourself using the
definition.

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

Labeler A said: {str(ds).upper()}
Labeler B said: {str(ki).upper()}

{context}

Reply with exactly one word: TRUE or FALSE."""
        with tempfile.NamedTemporaryFile("r", suffix=".txt") as out:
            proc = subprocess.run(
                ["codex", "exec", "--sandbox", "read-only", "-o", out.name, prompt],
                capture_output=True, text=True, timeout=900,
            )
            answer = out.read().strip().upper()
        verdict = None
        for token in answer.split():
            if token in ("TRUE", "FALSE"):
                verdict = token == "TRUE"
                break
        results.append({"dump": row["dump"], "uid": row["uid"], "stratum": row["stratum"],
                        "category": category, "adjudicated": verdict, "raw": answer[:200]})
        print(f"  {row['uid']} {category}: {verdict} (A={ds} B={ki})")
    OUT.write_text("\n".join(json.dumps(r) for r in results))
    print(f"wrote {len(results)} adjudications to {OUT}")


if __name__ == "__main__":
    main()
