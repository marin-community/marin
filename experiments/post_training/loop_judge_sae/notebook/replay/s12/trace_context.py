"""§12 (and §11 re-run) canonical trace-context builder — REASONING-FAITHFUL.

AUDIT FIX (auditor finding 4da52e1162173c88520ae8b8c8fe913b, verified
2026-11-30): the §11 contexts serialized messages_json[i]["content"] only.
The assistant's reasoning lives in output_response as a <|start_think|>...
<|end_think|> prefix; messages_json content carries only the post-reasoning
answer (verified: uid177 .735/val75 output_response = 46,513 chars ending
"...I'll output 19.<|end_think|>19<|eot_id|>" while messages content is "19").
53.8% of §11 sample rows had reasoning stripped under the old builder
(a: 96%, a_prime: 97%, b: 33%, c2: 15%, d: 84%); the 737 JSONL rows are the
same (128/194).

Corrected serialization (production-faithful: the static family and the loss
mask see the full final-turn generation):
- Prior turns: messages_json content as recorded (prior-turn reasoning is not
  recoverable from the archive — noted limitation; the trainable/live segment
  is the final turn, which this builder restores in full).
- FINAL assistant turn: output_response VERBATIM (including <|start_think|>/
  <|end_think|>/<|eot_id|> markers) replacing the stripped final assistant
  content.
- Task: input_prompt. Stop reason / verifier sections included only when the
  arm's rubric calls for them (R4 omits them).
"""

import glob
import json
from pathlib import Path

S11_DATA = Path(__file__).resolve().parent.parent / "s11" / "data"
BASE_DATA = Path(__file__).resolve().parent.parent / "data"

THINK_OPEN = "<|start_think|>"
MAX_CHARS = 480_000  # full traces are 3-5x larger than the stripped ones
HEAD = 120_000
TAIL = 120_000


def load_trace(dump, uid):
    """Return the raw dump row for (dump, uid)."""
    if dump.startswith("lr-3e-6"):
        for path in sorted(glob.glob(str(S11_DATA / "737-step50" / "global_step_50_evals" / "*.jsonl"))):
            if path.endswith("aggregated_results.jsonl"):
                continue
            with open(path) as handle:
                for line in handle:
                    row = json.loads(line)
                    if str(row["uid"]) == str(uid):
                        return row
        raise ValueError(f"trace not found: {dump} uid {uid}")
    for path in sorted(glob.glob(str(BASE_DATA / "*.parquet"))):
        if Path(path).stem != dump:
            continue
        import pyarrow.parquet as pq
        for row in pq.read_table(path).to_pylist():
            if str(row["uid"]) == str(uid):
                return row
    raise ValueError(f"trace not found: {dump} uid {uid}")


def reasoning_faithful_conversation(raw):
    """Serialize the conversation with the FINAL assistant turn restored from
    output_response (verbatim, reasoning included)."""
    orr = raw.get("output_response") or ""
    msgs = raw.get("messages_json") or raw.get("messages")
    if isinstance(msgs, str):
        msgs = json.loads(msgs)
    msgs = msgs or []
    # index of the last assistant message
    last_asst = None
    for i, m in enumerate(msgs):
        if isinstance(m, dict) and m.get("role") == "assistant":
            last_asst = i
    parts = []
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            continue
        role = m.get("role", "?")
        content = m.get("content") or ""
        if i == last_asst and orr:
            content = orr  # restore full generation incl. reasoning markers
        parts.append(f"[{role}] {content}\n")
    # If the dump carries no messages at all, the output_response IS the trace.
    if not parts and orr:
        parts.append(f"[assistant] {orr}\n")
    convo = "\n".join(parts)
    if len(convo) > MAX_CHARS:
        convo = convo[:HEAD] + "\n\n[... middle elided for length ...]\n\n" + convo[-TAIL:]
    return convo


def build_context(raw, include_outcome=True, task_cap=20_000):
    """TASK + reasoning-faithful conversation (+ optional outcome sections)."""
    convo = reasoning_faithful_conversation(raw)
    task = (raw.get("input_prompt") or "(not recorded)")[:task_cap]
    sections = [f"=== TASK ===\n{task}", f"=== RECORDED CONVERSATION ===\n{convo}"]
    if include_outcome:
        verifier = raw.get("verification_reason")
        if not verifier and isinstance(raw.get("verification"), dict):
            verifier = raw["verification"].get("reason")
        sections.append(f"=== HOW THE EPISODE ENDED ===\n{raw.get('stop_reason') or '(unknown)'}")
        sections.append(f"=== VERIFIER OUTPUT ===\n{verifier or '(none)'}")
    return "\n\n".join(sections) + "\n"
