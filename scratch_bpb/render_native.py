# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-render the swe-pretrain dev trajectories through the Mix25/Snowflake SFT chat template (scratch).

Secondary AgenticBPB condition: the same trajectories in the format our SFT models were trained on. Tool schemas go in
the template's system header, thinking becomes reasoning_content (``<|start_think|>...<|end_think|>``) and tool
results ``<tool_response name=...>``. Tool calls keep the harness's ``<tool_call>\\n{"name": ..., "arguments": ...}\\n
</tool_call>`` shell with the arguments serialized exactly as the harness does, so its argument regex captures the same
bytes; the script fails if any session's argument spans differ from the harness rendering.

Only bpb_tool_args is comparable in this condition: the harness's reply spans assume its own ``<think>`` blocks.

Usage: python -m scratch_bpb.render_native <traces.jsonl.gz> <sessions.jsonl.gz> <template dir> <out.jsonl.gz>
"""

import gzip
import json
import sys
from pathlib import Path

from transformers import PreTrainedTokenizerFast

from scratch_bpb import repo, spans


def messages_of(trace: dict) -> list[dict]:
    messages = [{"role": "system", "content": trace["system"]}] if trace.get("system") else []
    for m in trace["messages"]:
        if m["role"] != "assistant":
            messages.append({"role": m["role"], "content": m["content"] or ""})
            continue
        calls = []
        for i, call in enumerate(m.get("tool_calls") or []):
            try:
                arguments = json.dumps(json.loads(call["arguments"]), ensure_ascii=False)
            except json.JSONDecodeError:
                arguments = json.dumps(call["arguments"], ensure_ascii=False)
            calls.append(
                {
                    "id": f"call_{len(messages)}_{i}",
                    "type": "function",
                    "function": {"name": call["name"], "arguments": arguments},
                }
            )
        message = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("thinking"):
            message["reasoning_content"] = m["thinking"].strip()
        if calls:
            message["tool_calls"] = calls
        messages.append(message)
    # Tool results follow their calls in order; give each the id of the call it answers.
    pending: list[str] = []
    for message in messages:
        if message["role"] == "assistant":
            pending = [call["id"] for call in message.get("tool_calls", [])]
        elif message["role"] == "tool" and pending:
            message["tool_call_id"] = pending.pop(0)
    return messages


def argument_texts(text: str) -> list[str]:
    score = repo.score_module()
    calls = score.tool_call_spans(text, score.assistant_spans(text))
    return [text[a:b] for a, b in score.tool_args_spans(text, calls)]


def main() -> None:
    traces_path, sessions_path, template_dir, out_path = sys.argv[1:5]
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(Path(template_dir) / "tokenizer.json"),
        bos_token="<|begin_of_text|>",
        chat_template=(Path(template_dir) / "chat_template.jinja").read_text(),
    )
    reference = {s.id: s.text for s in spans.read_sessions(sessions_path)}
    with gzip.open(traces_path, "rt", encoding="utf-8") as handle, gzip.open(out_path, "wt", encoding="utf-8") as out:
        for line in handle:
            trace = json.loads(line)
            thinks = any(m.get("thinking") for m in trace["messages"])
            text = tokenizer.apply_chat_template(
                messages_of(trace), tools=json.loads(trace["tools"]), tokenize=False, enable_thinking=thinks
            )
            if argument_texts(text) != argument_texts(reference[trace["id"]]):
                raise ValueError(f"argument spans changed in {trace['id']}")
            out.write(json.dumps({"id": trace["id"], "text": text}, ensure_ascii=False) + "\n")
    print(f"wrote {len(reference)} sessions to {out_path}")


if __name__ == "__main__":
    main()
