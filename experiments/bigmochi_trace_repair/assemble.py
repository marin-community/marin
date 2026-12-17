# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Assemble repaired attempts into training records with Mochi token IDs.

The kept prefix is the recorded prompt and response tokens up to the cut, unchanged. The new suffix is
the repaired remainder of the turn and everything after it, tokenized with the Mochi tokenizer. Before a
record is emitted, the recorded prompt is re-rendered from the same messages and chat-template options and
must reproduce the recorded prompt tokens, so the new text sits in the format the recording used.
"""

import argparse
import gzip
import json
import logging
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.bigmochi_trace_repair import common, deepseek_continue, round4_inputs
from experiments.bigmochi_trace_repair.round3_inputs import STAGED

logger = logging.getLogger(__name__)

ASSEMBLED = f"{common.OUTPUT}/assembled"
END_TURN = "<|eot_id|>"
ASSISTANT_HEADER = "<|start_header_id|>assistant<|end_header_id|>\n"


def _rows(url_glob: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(str(path) for path in common.StoragePath(url_glob).glob()):
        with common.StoragePath(path).open("rb") as handle:
            for line in gzip.decompress(handle.read()).decode().splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def render(
    messages: list[dict[str, Any]],
    options: dict[str, Any],
    *,
    add_generation_prompt: bool,
    archived_tools: list[str] | None = None,
) -> list[int]:
    """Render with the recording chat template and return the token IDs."""
    request_options = {**(options.get("extra_body") or {}), **options}
    continued_assistant = bool(request_options.get("continue_final_message"))
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt and not continued_assistant,
        "continue_final_message": continued_assistant,
        "return_dict": False,
        "enable_thinking": True,
    }
    if archived_tools:
        kwargs["xml_tools"] = archived_tools
    elif request_options.get("tools"):
        kwargs["tools"] = request_options["tools"]
    for key, value in (request_options.get("chat_template_kwargs") or {}).items():
        if key in {"enable_thinking", "custom_instructions", "reasoning_effort"}:
            kwargs[key] = value
    tokenizer = common.mochi_hf_tokenizer()
    if continued_assistant:
        # The Mochi server preserves trailing whitespace on an archived assistant prefill.
        kwargs["tokenize"] = False
        prefix = tokenizer.apply_chat_template(messages, **kwargs)
        content = messages[-1]["content"]
        trailing = content[len(content.rstrip()) :]
        return tokenizer.encode(prefix + trailing, add_special_tokens=False)
    return list(tokenizer.apply_chat_template(messages, **kwargs))


def archived_tool_schema(prompt: list[int], options: dict[str, Any]) -> list[str]:
    """Recover the served JSON layout when it describes the archived tool schema exactly."""
    tools = options.get("tools") or (options.get("extra_body") or {}).get("tools")
    if not tools:
        return []
    text = common.decode(prompt, skip_special_tokens=False)
    opening = chr(60) + "tools" + chr(62)
    closing = chr(60) + "/tools" + chr(62)
    block = text.partition(f"\n{opening}\n")[2].partition(f"\n{closing}")[0]
    lines = [line for line in block.splitlines() if line.strip()]
    try:
        return lines if [json.loads(line) for line in lines] == tools else []
    except json.JSONDecodeError:
        return []


def render_recorded_prompt(conversation: list[dict[str, Any]], options: dict[str, Any], prompt: list[int]) -> list[int]:
    """Try the archived tool serialization while requiring full token identity."""
    messages = [wire(entry) for entry in conversation]
    rendered = render(messages, options, add_generation_prompt=True)
    if rendered == prompt or not (tools := archived_tool_schema(prompt, options)):
        return rendered
    with_tool_schema = render(messages, options, add_generation_prompt=True, archived_tools=tools)
    if with_tool_schema == prompt:
        return with_tool_schema
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call["function"]
            try:
                decoded = json.loads(function["arguments"])
            except json.JSONDecodeError:
                return with_tool_schema
            if isinstance(decoded, str):
                function["arguments"] = decoded
    return render(messages, options, add_generation_prompt=True, archived_tools=tools)


def wire(entry: dict[str, Any]) -> dict[str, Any]:
    """One recorded message in chat wire format, content verbatim."""
    role = entry.get("role")
    if role == "assistant":
        message: dict[str, Any] = {"role": "assistant", "content": entry.get("content") or ""}
        calls = entry.get("tool_calls") or []
        if calls:
            message["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": call["arguments_json"]},
                }
                for call in calls
            ]
        return message
    if role == "tool":
        return {"role": "tool", "tool_call_id": entry.get("tool_call_id"), "content": entry.get("content") or ""}
    return {"role": role or "user", "content": entry.get("content") or entry.get("content_json") or ""}


def token_offset(tokens: list[int], char_offset: int, served: str) -> int:
    """The number of tokens whose decoded text ends at ``char_offset`` in ``served``."""
    target = served[:char_offset]
    best = 0
    low, high = 0, len(tokens)
    while low <= high:
        middle = (low + high) // 2
        decoded = common.decode(tokens[:middle], skip_special_tokens=False)
        if len(decoded) <= char_offset:
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    for offset in range(max(0, best - 2), min(len(tokens), best + 3) + 1):
        decoded = common.decode(tokens[:offset], skip_special_tokens=False)
        if decoded == target or decoded.rstrip() == target.rstrip():
            return offset
        if decoded and target.startswith(decoded):
            best = offset
    return best


def clean(text: str) -> str:
    """Remove reasoning markers a generated segment carried into its own text."""
    for marker in (common.START_THINK, common.END_THINK, "[[start_think]]", "[[end_think]]"):
        text = text.replace(marker, "")
    return text.strip()


def thinking_text(repair: dict[str, Any]) -> str:
    payload = repair.get("tail") or {}
    rewrite = repair.get("rewrite") or ""
    return rewrite + (payload.get("reasoning") or "")


def body_text(message: dict[str, Any]) -> str:
    """One message as the chat template renders it, without the BOS token or the role header."""
    tokenizer = common.mochi_hf_tokenizer()
    text = tokenizer.apply_chat_template([_template_message(message)], tokenize=False, add_generation_prompt=False)
    text = text.replace(tokenizer.bos_token or "", "", 1)
    marker = "<|end_header_id|>\n"
    index = text.find(marker)
    return text[index + len(marker) :] if index >= 0 else text


def _template_message(message: dict[str, Any]) -> dict[str, Any]:
    role = message.get("role")
    if role == "assistant":
        rendered: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
        if message.get("tool_calls"):
            rendered["tool_calls"] = [call for call in message["tool_calls"]]
        return rendered
    if role == "tool":
        return {"role": "tool", "content": message.get("content") or "", "tool_call_id": message.get("tool_call_id")}
    return {"role": role or "user", "content": message.get("content") or ""}


def full_messages(repair: dict[str, Any], conversation: list[dict[str, Any]], cut_turn: int) -> list[dict[str, Any]]:
    """Render kept and new assistant reasoning with each corresponding message."""
    prefix = [wire(entry) for entry in conversation[:cut_turn]]
    for message, original in zip(prefix, conversation[:cut_turn], strict=True):
        if message["role"] == "assistant" and (original.get("generation") or {}).get("response_token_ids"):
            original_ids = original["generation"]["response_token_ids"]
            text = common.decode(original_ids, skip_special_tokens=False)
            if text.startswith(common.START_THINK):
                reasoning = text.split(common.END_THINK, 1)[0].removeprefix(common.START_THINK)
                message["content"] = common.START_THINK + reasoning + common.END_THINK + message["content"]
    appended = [dict(message) for message in repair["messages"][cut_turn:]]
    first = appended[0]
    cut = repair["cut"]
    kept = cut["served_text"][: cut["char_offset"]]
    first["content"] = kept + thinking_text(repair) + common.END_THINK + first["content"]
    first.pop("reasoning_content", None)
    for message in appended[1:]:
        reasoning = message.pop("reasoning_content", "")
        if reasoning:
            message["content"] = common.START_THINK + reasoning + common.END_THINK + message["content"]
    return prefix + appended


def trace_text(messages: list[dict[str, Any]]) -> str:
    """A readable transcript of the repaired conversation, for review."""
    lines = []
    for message in messages:
        role = message.get("role")
        content = message.get("content") or ""
        if role == "assistant":
            thinking = ""
            start = content.find(common.START_THINK)
            if start >= 0:
                body = content[start + len(common.START_THINK) :]
                end = body.find(common.END_THINK)
                thinking = body[:end] if end >= 0 else body
                content = body[end + len(common.END_THINK) :] if end >= 0 else ""
            lines.append("[assistant]")
            if thinking:
                lines.append("(thinking)")
                lines.append(thinking)
                lines.append("(/thinking)")
            if content:
                lines.append(content)
            for call in message.get("tool_calls") or []:
                lines.append(f"(tool call {call['function']['name']}: {call['function']['arguments']})")
        elif role == "tool":
            lines.append("[tool result]")
            lines.append(content)
        else:
            lines.append(f"[{role}]")
            lines.append(content)
    return "\n".join(lines)


def assemble_one(extracted: dict[str, Any], repair: dict[str, Any]) -> dict[str, Any]:
    attempt = extracted["attempt"]
    if repair.get("status") != "running":
        return {"rollout_id": attempt["rollout_id"], "assembly": "skipped", "reason": f"status={repair.get('status')}"}
    tail = repair.get("tail") or {}
    first_reasoning = tail.get("reasoning") or ""
    reasoning_chars = len(first_reasoning.strip())
    minimum_reasoning = deepseek_continue.MIN_REASONING_CHARS
    if tail.get("reasoning_scope") == "trajectory":
        minimum_reasoning = deepseek_continue.BLOCK1_MIN_REASONING_CHARS
        reasoning_chars += sum(
            len((message.get("reasoning_content") or "").strip())
            for message in repair["messages"][repair["cut"]["turn"] + 1 :]
            if message["role"] == "assistant"
        )
    if reasoning_chars < minimum_reasoning:
        return {
            "rollout_id": attempt["rollout_id"],
            "assembly": "rejected",
            "reason": "insufficient continued reasoning after the rewrite",
        }
    conversation = extracted["conversations"][-1]["messages"]
    cut = repair["cut"]
    turn = cut["turn"]
    generation = conversation[turn].get("generation") or {}
    response = generation.get("response_token_ids") or []
    prompt = generation.get("prompt_token_ids") or []
    options = json.loads(generation.get("request_options_json") or "{}")
    rendered_prompt = render_recorded_prompt(conversation[:turn], options, prompt)
    if rendered_prompt != prompt:
        divergence = next(
            (i for i, (a, b) in enumerate(zip(rendered_prompt, prompt, strict=False)) if a != b),
            min(len(rendered_prompt), len(prompt)),
        )
        return {
            "rollout_id": attempt["rollout_id"],
            "assembly": "mismatch",
            "reason": f"re-rendered prompt diverges at token {divergence} of {len(prompt)}",
            "divergence": divergence,
            "recorded_prompt_tokens": len(prompt),
            "rendered_prompt_tokens": len(rendered_prompt),
        }
    char_offset = int(cut["char_offset"])
    served = cut.get("served_text") or ""
    close = served.find(common.END_THINK)
    if close >= 0 and char_offset >= close:
        return {
            "rollout_id": attempt["rollout_id"],
            "assembly": "rejected",
            "reason": "cut sits after the thinking closed",
        }
    offset = token_offset(response, char_offset, served)
    if offset <= 5 or offset >= len(response):
        return {"rollout_id": attempt["rollout_id"], "assembly": "skipped", "reason": "cut outside response tokens"}
    kept = [*prompt, *response[:offset]]
    original_text = common.decode(response[:offset], skip_special_tokens=False)
    messages = full_messages(repair, conversation, turn)
    first = body_text(messages[turn])
    if not first.startswith(original_text) or first[:char_offset] != served[:char_offset]:
        return {
            "rollout_id": attempt["rollout_id"],
            "assembly": "rejected",
            "reason": "cut does not preserve the recorded response prefix",
        }
    suffix = common.tokenize(first[len(original_text) :])
    response_limit = (repair.get("tail") or {}).get("response_limit", deepseek_continue.RESPONSE_LIMIT)
    if offset + len(suffix) > response_limit:
        return {
            "rollout_id": attempt["rollout_id"],
            "assembly": "rejected",
            "reason": "joined turn exceeds its response limit",
        }
    if len(messages) > turn + 1:
        later = [_template_message(message) for message in messages[turn:]]
        tokenizer = common.mochi_hf_tokenizer()
        first_rendered = tokenizer.apply_chat_template(later[:1], tokenize=False)
        all_rendered = tokenizer.apply_chat_template(later, tokenize=False)
        if not all_rendered.startswith(first_rendered):
            raise ValueError("subsequent tool messages changed the first turn's rendering")
        suffix.extend(common.tokenize(all_rendered[len(first_rendered) :]))
    return {
        "rollout_id": attempt["rollout_id"],
        "assembly": "joined",
        "task_id": attempt["task_id"],
        "family": attempt["family"],
        "run": attempt["run"],
        "step": attempt["step"],
        "attempt_id": attempt["attempt_id"],
        "group_id": attempt["group_id"],
        "repetition_index": attempt["repetition_index"],
        "retry_index": attempt["retry_index"],
        "cut": {
            "turn": turn,
            "char_offset": char_offset,
            "token_offset": offset,
            "failure_type": cut["failure_type"],
            "quote": cut["quote"],
            "analysis": cut["analysis"],
        },
        "prompt_token_ids": kept,
        "response_token_ids": suffix,
        "new_token_start": len(kept),
        "messages": messages,
        "trace_text": trace_text(messages),
        "grade": repair.get("grade"),
        "original_grades": extracted.get("grades") or [],
        "replay": repair.get("replay"),
        "continuation": {
            **{key: value for key, value in tail.items() if key not in ("text", "reasoning")},
            "reasoning_chars": reasoning_chars,
        },
        "rewrite": repair.get("rewrite"),
        "continued_reasoning": (repair.get("tail") or {}).get("reasoning"),
        "locate": repair.get("locate"),
        "model": repair.get("model"),
        "prompt_versions": repair.get("prompt_versions"),
        "steering": repair.get("steering"),
        "retries_used": repair.get("retries_used"),
        "original": {
            "reward": attempt["reward"],
            "stop_reason": attempt["stop_reason"],
            "failure_kind": attempt["failure_kind"],
            "error_type": attempt["error_type"],
        },
    }


def identity(family: str, limit: int) -> None:
    """Re-render each recorded prompt and compare with its recorded tokens."""
    rows = _rows(f"{common.EXTRACT}/{family}/*.jsonl.gz")
    for row in rows[: limit or None]:
        conversation = row["conversations"][-1]["messages"]
        assistants = [index for index, entry in enumerate(conversation) if entry.get("role") == "assistant"]
        if not assistants:
            logger.info("row %s has no assistant turn", row["attempt"]["rollout_id"][:12])
            continue
        turn = assistants[-1]
        generation = conversation[turn].get("generation") or {}
        prompt = generation.get("prompt_token_ids") or []
        options = json.loads(generation.get("request_options_json") or "{}")
        rendered = render_recorded_prompt(conversation[:turn], options, prompt)
        same = rendered == prompt
        divergence = (
            next(
                (i for i, (a, b) in enumerate(zip(rendered, prompt, strict=False)) if a != b),
                min(len(rendered), len(prompt)),
            )
            if not same
            else None
        )
        logger.info(
            "row %s turn=%d options=%s recorded=%d rendered=%d same=%s divergence=%s",
            row["attempt"]["rollout_id"][:12],
            turn,
            sorted(options),
            len(prompt),
            len(rendered),
            same,
            divergence,
        )
        if not same and divergence is not None:
            logger.info("recorded at divergence: %r", prompt[max(0, divergence - 4) : divergence + 6])
            logger.info("rendered at divergence: %r", rendered[max(0, divergence - 4) : divergence + 6])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[assemble] %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", required=True)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--identity", action="store_true")
    parser.add_argument("--round3", action="store_true", help="Join against the staged Round 3 archive records")
    parser.add_argument("--round4", action="store_true", help="Join against the staged Round 4 archive records")
    args = parser.parse_args()
    if args.identity:
        identity(args.family, args.limit)
        return

    repaired = _rows(f"{common.OUTPUT}/repaired/{args.version}/{args.family}/*.jsonl.gz")
    selected = {row["rollout_id"] for row in repaired if (row.get("grade") or {}).get("reward") == 1}
    extracted = {}
    if args.round3 or args.round4:
        staged = round4_inputs.STAGED if args.round4 else STAGED
        sources = [f"{staged}/extracted/{args.family}.jsonl.gz"]
    else:
        sources = sorted(map(str, common.StoragePath(f"{common.EXTRACT}/{args.family}/*.jsonl.gz").glob()))
    for path in sources:
        if len(extracted) == len(selected):
            break
        for row in common.jsonl_gz(path):
            rollout = row["attempt"]["rollout_id"]
            if rollout in selected:
                extracted[rollout] = row
    logger.info("family=%s extracted=%d repaired=%d", args.family, len(extracted), len(repaired))
    rows = []
    for repair in repaired:
        if repair["rollout_id"] not in selected:
            continue
        row = extracted.get(repair["rollout_id"])
        if row is None:
            rows.append({"rollout_id": repair["rollout_id"], "assembly": "skipped", "reason": "no extraction"})
            continue
        try:
            rows.append(assemble_one(row, repair))
        except Exception as error:
            rows.append(
                {"rollout_id": repair["rollout_id"], "assembly": "error", "reason": f"{type(error).__name__}: {error}"}
            )
    joined = [row for row in rows if row["assembly"] == "joined"]
    grades = {}
    for row in joined:
        grade = row.get("grade") or {}
        key = str(grade.get("status"))
        grades[key] = grades.get(key, 0) + 1
    rejected = [row for row in rows if row["assembly"] != "joined"]
    for row in rejected[:10]:
        logger.info("assembly %s %s: %s", row["assembly"], row["rollout_id"][:12], row.get("reason"))
    logger.info("joined=%d of %d grades=%s", len(joined), len(rows), grades)
    target = f"{common.OUTPUT}/assembled/{args.version}/{args.family}.jsonl.gz"
    common.StoragePath(target).write_bytes(gzip.compress("\n".join(json.dumps(row) for row in rows).encode()))
    logger.info("wrote %s", target)
    if joined:
        # Keep tensor columns typed and preserve the flexible conversation and grader payloads as JSON.
        parquet_rows = [
            {
                **{
                    key: row[key]
                    for key in (
                        "task_id",
                        "family",
                        "run",
                        "attempt_id",
                        "rollout_id",
                        "prompt_token_ids",
                        "response_token_ids",
                        "new_token_start",
                        "retries_used",
                        "model",
                    )
                },
                **{
                    key + "_json": json.dumps(row[key])
                    for key in ("cut", "messages", "grade", "prompt_versions", "steering")
                },
            }
            for row in joined
        ]
        path = common.StoragePath(f"{ASSEMBLED}/{args.version}/{args.family}.parquet")
        with path.open("wb") as destination:
            pq.write_table(pa.Table.from_pylist(parquet_rows), destination)
        logger.info("wrote %s rows=%d", path, len(joined))


if __name__ == "__main__":
    main()
