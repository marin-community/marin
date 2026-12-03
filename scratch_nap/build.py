"""Build hinted next-action requests from recorded agent trajectories (scratch, next-action probe).

Items: from N passing episodes, K steps per episode stratified by position (the first action is skipped, so every
item has at least one prior step in context). An item's context is the recorded history the strong model saw before
that step; its target is the first bash command of the strong model's reply. Assistant reasoning is dropped from
context (prose "content" is kept). Each tool output is cut to OUTPUT_HEAD + OUTPUT_TAIL characters; if the rendered
prompt still exceeds the token budget, the oldest outputs are replaced by "[output omitted]" (the last KEEP_RECENT
stay); items that still don't fit are dropped.

Hints follow the hinted-eval construction: truncation keeps the first ceil(H * n) whitespace-delimited words of the
target command; masking keeps a seeded random ceil(H * n) of them and replaces the rest with "<mask>". H=0 is the
unhinted prompt (no hint line).

Formats:
- completion (base-style; Mix25 LCE): the trajectory serialized as text, hint line, prefill "$ ", stop at "### Output".
- chat (Marin SFT template, hermes tool calls): rendered locally from the export's chat_template.jinja with the bash
  tool schema and enable_thinking=false; the hint is a final user turn; sent to the completions API as raw text.

Usage: python -m scratch_nap.build <passing.jsonl> <template.jinja> <tokenizer.json> <out dir>
"""

import gzip
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

import jinja2
from tokenizers import Tokenizer

N_EPISODES = 50
STEPS_PER_EPISODE = 10
SEED = 20261202
HINTS = [0.25, 0.5, 0.75, 1.0]
OUTPUT_HEAD, OUTPUT_TAIL = 1100, 400
KEEP_RECENT = 6
PROMPT_BUDGET = 56_000  # tokens, leaving room for the reply under a 65,536 context
ROLLOUTS = 8
BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command in the task environment and return its output.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    },
}
COMPLETION_STOP = ["\n### Output", "\n### Step"]
CHAT_STOP_TOKEN_IDS = [128001, 128009]
WORD = re.compile(r"\S+")


def tool_output(content: str, omit: bool) -> tuple[str, str]:
    """(returncode, text) of a recorded tool result, cut to head and tail."""
    try:
        data = json.loads(content)
        rc = str(data.get("returncode", ""))
        text = data.get("output")
        if text is None:
            text = (data.get("output_head") or "") + "\n...\n" + (data.get("output_tail") or "")
    except (json.JSONDecodeError, AttributeError):
        rc, text = "", content
    if omit:
        return rc, "[output omitted]"
    if len(text) > OUTPUT_HEAD + OUTPUT_TAIL:
        cut = len(text) - OUTPUT_HEAD - OUTPUT_TAIL
        text = text[:OUTPUT_HEAD] + f"\n[... {cut} characters omitted ...]\n" + text[-OUTPUT_TAIL:]
    return rc, text


def command_of(call: dict) -> str:
    arguments = call["function"]["arguments"]
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    return arguments["command"]


def hint_text(target: str, method: str, level: float, seed: str) -> str:
    words = list(WORD.finditer(target))
    keep = math.ceil(level * len(words))
    if method == "truncation":
        return target[: words[keep - 1].end()] if keep else ""
    rng = random.Random(hashlib.sha256(seed.encode()).hexdigest())
    kept = set(rng.sample(range(len(words)), keep))
    out, pos = [], 0
    for i, w in enumerate(words):
        out.append(target[pos : w.start()])
        out.append(w.group() if i in kept else "<mask>")
        pos = w.end()
    out.append(target[pos:])
    return "".join(out)


def tool_message_indices(context: list[dict]) -> list[int]:
    return [i for i, m in enumerate(context) if m["role"] == "tool"]


def render_completion(context: list[dict], omitted: set[int], hint: str | None) -> str:
    system, user = context[0]["content"], context[1]["content"]
    parts = [f"{system}\n\n### Task\n{user}\n"]
    results = {m.get("tool_call_id"): (i, m) for i, m in enumerate(context) if m["role"] == "tool"}
    step = 0
    for m in context[2:]:
        if m["role"] != "assistant":
            continue
        step += 1
        lines = [f"\n### Step {step}"]
        if (m.get("content") or "").strip():
            lines.append(m["content"].strip())
        for call in m.get("tool_calls") or []:
            lines.append(f"$ {command_of(call)}")
            index, result = results.get(call.get("id"), (None, None))
            if result is not None:
                rc, text = tool_output(result["content"], index in omitted)
                lines.append(f"### Output (returncode {rc})\n{text}")
        parts.append("\n".join(lines) + "\n")
    tail = f"\n### Step {step + 1}\n"
    if hint is not None:
        tail += f"Hint (part of the next command): {hint}\n"
    return "".join(parts) + tail + "$ "


def render_chat(template: jinja2.Template, context: list[dict], omitted: set[int], hint: str | None) -> str:
    messages = []
    for i, m in enumerate(context):
        if m["role"] in ("system", "user"):
            messages.append({"role": m["role"], "content": m["content"]})
        elif m["role"] == "assistant":
            calls = [
                {"id": c.get("id"), "type": "function",
                 "function": {"name": c["function"]["name"], "arguments": {"command": command_of(c)}}}
                for c in m.get("tool_calls") or []
            ]
            messages.append({"role": "assistant", "content": (m.get("content") or "").strip(), "tool_calls": calls})
        elif m["role"] == "tool":
            rc, text = tool_output(m["content"], i in omitted)
            messages.append({"role": "tool", "tool_call_id": m.get("tool_call_id"), "content": f"returncode: {rc}\n{text}"})
    if hint is not None:
        messages.append({"role": "user", "content": f"Hint (part of your next bash command): {hint}"})
    return template.render(messages=messages, tools=[BASH_TOOL], add_generation_prompt=True, enable_thinking=False,
                           bos_token="<|begin_of_text|>")


def fit(render, context: list[dict], tokenizer: Tokenizer, reply_budget: int) -> tuple[set[int], int] | None:
    """Omitted tool-message indices so the longest (H=1) prompt fits, and its token count; None if it can't."""
    tools = tool_message_indices(context)
    omitted: set[int] = set()
    for n_omit in range(0, max(0, len(tools) - KEEP_RECENT) + 1):
        omitted = set(tools[:n_omit])
        n = len(tokenizer.encode(render(context, omitted)).ids)
        if n + reply_budget <= PROMPT_BUDGET:
            return omitted, n
    return None


def main() -> None:
    passing_path, template_path, tokenizer_path, out_dir = sys.argv[1:5]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(tokenizer_path)
    source = Path(template_path).read_text()
    source = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", source)
    template = jinja2.Environment(trim_blocks=False, lstrip_blocks=False).from_string(source)
    # Items come pre-selected by extract.py (episodes, positions, per-request contexts). An item is inconsistent
    # when its context doesn't end in a tool result (the recorded request history and reply disagree); drop those.
    raw = [json.loads(line) for line in open(passing_path)]
    items, dropped = [], {"completion": 0, "chat": 0, "inconsistent": 0}
    omitted_counts = []
    for r in raw:
        if r["context"][-1]["role"] != "tool" or not r["reply"].get("tool_calls"):
            dropped["inconsistent"] += 1
            continue
        items.append({"item_id": r["item_id"], "episode": r["episode"], "step_index": r["step_index"],
                      "position": r["position"], "target": command_of(r["reply"]["tool_calls"][0]),
                      "n_calls": len(r["reply"]["tool_calls"]), "context": r["context"]})
    requests = {"completion": [], "chat": []}
    kept_items = []
    for item in items:
        target_tokens = len(tokenizer.encode(item["target"]).ids)
        max_tokens = min(4096, 2 * target_tokens + 256)
        renders = {
            "completion": lambda c, o, h=None: render_completion(c, o, h),
            "chat": lambda c, o, h=None: render_chat(template, c, o, h),
        }
        fitted = {}
        for fmt, render in renders.items():
            result = fit(lambda c, o: render(c, o, item["target"]), item["context"], tokenizer, max_tokens)
            if result is None:
                dropped[fmt] += 1
            fitted[fmt] = result
        if any(v is None for v in fitted.values()):
            continue
        kept_items.append(item)
        omitted_counts.append(len(fitted["completion"][0]))
        variants = [("none", 0.0)] + [(m, h) for m in ("truncation", "masking") for h in HINTS]
        for method, level in variants:
            hint = None if method == "none" else hint_text(item["target"], method, level, f"{item['item_id']}|{method}|{level}")
            base = {"item_id": item["item_id"], "episode": item["episode"], "position": item["position"], "method": method,
                    "hint": level, "n": ROLLOUTS, "max_tokens": max_tokens, "top_k": -1 if method == "none" else 1000,
                    "target": item["target"]}
            omitted = fitted["completion"][0]
            requests["completion"].append({**base, "prompt": render_completion(item["context"], omitted, hint), "prefix": "",
                                           "stop": COMPLETION_STOP})
            omitted = fitted["chat"][0]
            requests["chat"].append({**base, "prompt": render_chat(template, item["context"], omitted, hint), "prefix": "",
                                     "stop": [], "stop_token_ids": CHAT_STOP_TOKEN_IDS})
    for fmt, reqs in requests.items():
        (out / f"requests_{fmt}.json.gz").write_bytes(gzip.compress(json.dumps(reqs).encode()))
    lengths = sorted(len(tokenizer.encode(r["prompt"]).ids) for r in requests["completion"] if r["method"] == "none")
    meta = {
        "episodes": len({i["episode"] for i in items}), "items_sampled": len(raw), "items_kept": len(kept_items), "dropped": dropped,
        "prompt_tokens_completion_h0": {"median": lengths[len(lengths) // 2], "max": lengths[-1]},
        "items_with_omitted_outputs": sum(1 for c in omitted_counts if c), "multi_call_targets": sum(1 for i in kept_items if i["n_calls"] > 1),
        "requests_per_format": len(requests["completion"]),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "items.jsonl").write_text("".join(json.dumps({k: v for k, v in i.items() if k != "context"}) + "\n" for i in kept_items))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
