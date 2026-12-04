"""Build OpenAI-style chat requests (messages + bash tool schema) for the next-action subset (scratch).

The same contexts, tool-output cuts and reply caps as build.py's chat requests, but left as messages so each served
model's own chat template renders them and its own tool-call parser reads the reply. Every hint cell of the given
chat requests is written, H=0 first; a hint is a final user message, worded as in build.py.

Usage: python -m scratch_nap.build_messages <items_raw.jsonl> <requests_chat_subset.json.gz> <out.json.gz>
"""

import gzip
import json
import sys

from scratch_nap.build import BASH_TOOL, command_of, hint_text, tool_output


def messages_of(context: list[dict]) -> list[dict]:
    messages, last_ids = [], []
    for index, m in enumerate(context):
        if m["role"] in ("system", "user"):
            messages.append({"role": m["role"], "content": m["content"]})
        elif m["role"] == "assistant":
            calls = m.get("tool_calls") or []
            last_ids = [c.get("id") or f"call_{index}_{k}" for k, c in enumerate(calls)]
            message = {"role": "assistant", "content": (m.get("content") or "").strip()}
            if calls:
                message["tool_calls"] = [
                    {"id": call_id, "type": "function",
                     "function": {"name": c["function"]["name"], "arguments": json.dumps({"command": command_of(c)})}}
                    for call_id, c in zip(last_ids, calls, strict=True)
                ]
            messages.append(message)
        elif m["role"] == "tool":
            rc, text = tool_output(m["content"], omit=False)
            call_id = m.get("tool_call_id") or (last_ids.pop(0) if last_ids else f"call_{index}")
            messages.append({"role": "tool", "tool_call_id": call_id, "name": "bash", "content": f"returncode: {rc}\n{text}"})
    return messages


def main() -> None:
    items_path, chat_requests_path, out = sys.argv[1:4]
    contexts = {}
    for line in open(items_path):
        item = json.loads(line)
        contexts[item["item_id"]] = messages_of(item["context"])
    requests = []
    for base in sorted(json.load(gzip.open(chat_requests_path)), key=lambda r: (r["hint"] > 0, r["item_id"], r["method"], r["hint"])):
        messages = list(contexts[base["item_id"]])
        if base["method"] != "none":
            hint = hint_text(base["target"], base["method"], base["hint"], f"{base['item_id']}|{base['method']}|{base['hint']}")
            messages.append({"role": "user", "content": f"Hint (part of your next bash command): {hint}"})
        requests.append({**{k: base[k] for k in ("item_id", "episode", "position", "method", "hint", "n", "max_tokens",
                                                 "top_k", "target")}, "messages": messages, "tools": [BASH_TOOL]})
    with gzip.open(out, "wt") as f:
        json.dump(requests, f)
    print(len(requests), "requests")


if __name__ == "__main__":
    main()
