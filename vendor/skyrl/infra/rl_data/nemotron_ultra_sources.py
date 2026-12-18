"""Nemotron Ultra source rows for the on-policy-distillation blends.

The blends ship one generated entry per row, so the sample and subset builders read the
Ultra rows, restore their placeholders and keep the teacher route. A row is graded by
the task session its agent names; this module only validates that its reference is usable.
"""

from __future__ import annotations

import copy
import itertools
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import datasets
from skyrl_gym.envs.nemotron_ultra import NEMOTRON_ULTRA_MOPD_AGENTS, NEMOTRON_ULTRA_RLVR1_AGENTS, NEMOTRON_ULTRA_RLVR2_AGENTS

DAPO_MATH_DATASET = "BytedTsinghua-SIA/DAPO-Math-17k"


NEMOTRON_ULTRA_RL_DATASET = "nvidia/Nemotron-RL-Ultra-Training-Blends"


NEMOTRON_ULTRA_REVISION = "79f8eda15ea12e1adf7bb14dcb338a29d391b80e"


NEMOTRON_ULTRA_DAPO_REVISION = "65877096c24ffa7abc4e4fa5edb95cf3413a5674"


NEMOTRON_ULTRA_SKYWORK_REVISION = "1cdedc52e0e2db85fdf252f9be682e63a5a38c33"


PreparedRow = dict[str, Any]


PrepareRow = Callable[[Mapping[str, Any], int], PreparedRow]


@dataclass(frozen=True)
class Source:
    """A downloadable RLVR source and its transform to the SkyRL row schema."""

    name: str
    dataset_id: str
    env_id: str
    split: str
    streaming: bool
    verification: str
    prepare_row: PrepareRow
    load_rows: Callable[[Source, str, Mapping[str, Any]], Iterable[Mapping[str, Any]]] | None = None
    deduplicate_by_prompt: bool = True


NEMOTRON_ULTRA_SWE_AGENT = "swe_pivot_single_step_tool_use_with_argument_comparison_agent"


TASKTROVE_PROXY_PATH_KEY = "tasktrove_proxy_path"


_NEMOTRON_PLACEHOLDER_KEY = "_hf_question_placeholder"


_NEMOTRON_DAPO_PREFIX = (
    "Solve the following math problem step by step. The last line of your response "
    "should be of the form Answer: $Answer (without quotes) where $Answer is the "
    "answer to the problem."
)


_NEMOTRON_DAPO_SUFFIX = 'Remember to put your answer on its own line after "Answer:".'


def _message_text(content: Any) -> str | None:
    if content is None or isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise TypeError("NeMo Gym message content must be a string, null, or a list of content items.")
    text: list[str] = []
    for item in content:
        if not isinstance(item, Mapping) or item.get("type") not in {"input_text", "output_text"}:
            raise ValueError(f"Unsupported NeMo Gym message content item: {item!r}.")
        value = item.get("text")
        if not isinstance(value, str):
            raise TypeError("NeMo Gym text content items must contain a string text field.")
        text.append(value)
    return "".join(text)


def _nemotron_ultra_messages(raw_input: Any) -> list[dict[str, Any]]:
    """Translate the released Responses-API history to vLLM chat messages.

    Reasoning items carry no user-visible content in the released blend. They are
    deliberately omitted, while function calls and their outputs retain their IDs
    and exact JSON argument strings.
    """
    if isinstance(raw_input, str):
        return [{"role": "user", "content": raw_input}]
    if not isinstance(raw_input, list) or not raw_input:
        raise TypeError("responses_create_params.input must be a non-empty string or list.")

    messages: list[dict[str, Any]] = []
    pending_calls: list[dict[str, Any]] = []

    def flush_calls() -> None:
        if pending_calls:
            messages.append({"role": "assistant", "content": None, "tool_calls": list(pending_calls)})
            pending_calls.clear()

    for item in raw_input:
        if not isinstance(item, Mapping):
            raise TypeError("NeMo Gym input items must be mappings.")
        item_type = item.get("type", "message")
        if item_type == "reasoning":
            continue
        if item_type == "function_call":
            name = item.get("name")
            call_id = item.get("call_id")
            arguments = item.get("arguments")
            if not all(isinstance(value, str) for value in (name, call_id, arguments)):
                raise TypeError("NeMo Gym function calls require string name, call_id, and arguments fields.")
            pending_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            )
            continue

        flush_calls()
        if item_type == "function_call_output":
            call_id = item.get("call_id")
            if not isinstance(call_id, str):
                raise TypeError("NeMo Gym function-call outputs require a string call_id.")
            output = item.get("output", "")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": output if isinstance(output, str) else json.dumps(output, ensure_ascii=False),
                }
            )
            continue
        if item_type != "message":
            raise ValueError(f"Unsupported NeMo Gym input item type {item_type!r}.")
        role = item.get("role")
        if role not in {"system", "developer", "user", "assistant"}:
            raise ValueError(f"Unsupported NeMo Gym message role {role!r}.")
        messages.append({"role": role, "content": _message_text(item.get("content"))})
    flush_calls()
    if not messages:
        raise ValueError("NeMo Gym input did not contain any chat-visible messages.")
    return messages


def _freeze_instruction_references(example: Mapping[str, Any], index: int, seed: int) -> Mapping[str, Any]:
    """Resolve hidden instruction references before serializing a task for generation."""
    if type(seed) is not int:
        raise ValueError("Instruction reference seed must be an integer")
    from skyrl_gym.envs.nemotron_ultra.instruction_references import freeze_instruction_references

    record = freeze_instruction_references(dict(example), f"{seed}:{example.get('uuid', index)}:{index}")
    record["instruction_reference_seed"] = seed
    return record


def _prepare_nemotron_ultra(
    example: Mapping[str, Any],
    index: int,
    *,
    agents: frozenset[str],
    blend: str,
    instruction_reference_seed: int | None = None,
    math_reference_kind: str | None = None,
) -> PreparedRow:
    request = example.get("responses_create_params")
    agent_ref = example.get("agent_ref")
    if not isinstance(request, Mapping):
        raise TypeError("Nemotron Ultra row responses_create_params must be a mapping.")
    if not isinstance(agent_ref, Mapping):
        raise TypeError("Nemotron Ultra row agent_ref must be a mapping.")
    agent = agent_ref.get("name")
    if not isinstance(agent, str) or agent not in agents:
        raise ValueError(f"Nemotron Ultra row has unsupported agent_ref.name {agent!r}.")

    route = "terminal_bench" if agent == NEMOTRON_ULTRA_SWE_AGENT else "task_session"
    metadata = example.get("metadata")
    instance_id = metadata.get("instance_id") if isinstance(metadata, Mapping) else None
    if route == "terminal_bench" and not isinstance(instance_id, str):
        raise ValueError("Nemotron Ultra SWE pivot row is missing metadata.instance_id.")
    # The stored schema name is historical: snapshot-backed SWE rows use the
    # exact TaskTrove archive path as their Harbor task identifier.
    terminal_bench_task_id = (
        metadata.get(TASKTROVE_PROXY_PATH_KEY, instance_id) if isinstance(metadata, Mapping) else None
    )
    if _NEMOTRON_PLACEHOLDER_KEY in example:
        raise ValueError("Nemotron Ultra math placeholder was not restored before row preparation.")

    if instruction_reference_seed is not None and agent == "instruction_following_simple_agent":
        example = _freeze_instruction_references(example, index, instruction_reference_seed)

    if agent in {"math_with_judge_simple_agent", "ns_tools_simple_agent"}:
        from skyrl_gym.envs.nemotron_ultra.math_references import prepare_math_reference, reference_kind

        if math_reference_kind is not None:
            example = prepare_math_reference(example, math_reference_kind)
        else:
            reference_kind(example)

    return {
        "data_source": NEMOTRON_ULTRA_RL_DATASET,
        "prompt": _nemotron_ultra_messages(request.get("input")),
        "env_class": "nemotron_ultra",
        "reward_model": {"ground_truth": agent},
        "extra_info": {
            "split": "train",
            "index": index,
            "nemotron_ultra": {
                "uuid": str(example.get("uuid", index)),
                "blend": blend,
                "agent": agent,
                "route": route,
                "terminal_bench_instance_id": terminal_bench_task_id,
                "request_json": json.dumps(
                    {key: value for key, value in request.items() if key != "input"},
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "record_json": json.dumps(
                    {
                        key: value
                        for key, value in example.items()
                        if key not in {"responses_create_params", "agent_ref"}
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            },
        },
    }


def _nemotron_ultra_source(*, name: str, agents: frozenset[str], blend: str, instruction_reference_seed: int | None = None, math_reference_kind: str | None = None) -> Source:
    return Source(
        name,
        NEMOTRON_ULTRA_RL_DATASET,
        "nemotron_ultra",
        "train",
        True,
        "row_selected",
        lambda example, index: _prepare_nemotron_ultra(example, index, agents=agents, blend=blend, instruction_reference_seed=instruction_reference_seed, math_reference_kind=math_reference_kind),
        _load_nemotron_ultra_rows,
        deduplicate_by_prompt=False,
    )


def nemotron_ultra_rlvr1_source(*, instruction_reference_seed: int | None = None, math_reference_kind: str | None = None) -> Source:
    return _nemotron_ultra_source(name="nemotron_ultra_rlvr1", agents=NEMOTRON_ULTRA_RLVR1_AGENTS, blend="rlvr1", instruction_reference_seed=instruction_reference_seed, math_reference_kind=math_reference_kind)


def nemotron_ultra_rlvr2_source(*, instruction_reference_seed: int | None = None, math_reference_kind: str | None = None) -> Source:
    return _nemotron_ultra_source(name="nemotron_ultra_rlvr2", agents=NEMOTRON_ULTRA_RLVR2_AGENTS, blend="rlvr2", instruction_reference_seed=instruction_reference_seed, math_reference_kind=math_reference_kind)


def nemotron_ultra_mopd_source(*, instruction_reference_seed: int | None = None, math_reference_kind: str | None = None) -> Source:
    return _nemotron_ultra_source(name="nemotron_ultra_mopd", agents=NEMOTRON_ULTRA_MOPD_AGENTS, blend="mopd", instruction_reference_seed=instruction_reference_seed, math_reference_kind=math_reference_kind)


def _validate_source_parameters(source_name: str, parameters: Mapping[str, Any], supported: set[str]) -> None:
    unknown = set(parameters) - supported
    if unknown:
        raise ValueError(f"{source_name} parameters contain unsupported fields: {sorted(unknown)}.")


def _skip_source_rows(source: Source, rows, parameters: Mapping[str, Any]):
    _validate_source_parameters(source.name, parameters, {"skip"})
    skip = parameters.get("skip", 0)
    if type(skip) is not int or skip < 0:
        raise ValueError(f"{source.name} parameters.skip must be a non-negative integer.")
    return itertools.islice(rows, skip, None)


def _iter_jsonl_rows(path: Path) -> Iterable[Mapping[str, Any]]:
    """Read heterogeneous JSONL records without imposing an inferred Arrow schema."""
    with path.open(encoding="utf-8") as source_file:
        for line_number, line in enumerate(source_file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}: {error.msg}") from error
            if not isinstance(row, Mapping):
                raise TypeError(f"Expected a JSON object in {path} at line {line_number}.")
            yield row


def _load_nemotron_ultra_rows(source: Source, revision: str, parameters: Mapping[str, Any]):
    from huggingface_hub import hf_hub_download

    # Local import breaks the source/sidechannel module cycle while keeping the
    # heavyweight TaskTrove archive scan out of ordinary source imports.
    from infra.rl_data.nemotron_ultra_swe import bind_tasktrove_swe_proxies, load_tasktrove_swe_proxy_index

    filename = source.name.removeprefix("nemotron_ultra_") + ".jsonl"
    local_path = hf_hub_download(
        repo_id=source.dataset_id,
        repo_type="dataset",
        filename=filename,
        revision=revision,
    )
    rows = _skip_source_rows(source, _iter_jsonl_rows(Path(local_path)), parameters)
    rows = bind_tasktrove_swe_proxies(rows, load_tasktrove_swe_proxy_index())

    placeholder_sources = load_nemotron_ultra_placeholder_sources()
    return (restore_nemotron_ultra_placeholder(row, placeholder_sources) for row in rows)


def load_nemotron_ultra_placeholder_sources() -> dict[tuple[str, str], datasets.Dataset]:
    """Load the pinned datasets that NVIDIA's math placeholder rows point into."""
    return {
        (DAPO_MATH_DATASET, "train"): datasets.load_dataset(
            DAPO_MATH_DATASET,
            split="train",
            revision=NEMOTRON_ULTRA_DAPO_REVISION,
        ),
        ("Skywork/Skywork-OR1-RL-Data", "math"): datasets.load_dataset(
            "Skywork/Skywork-OR1-RL-Data",
            split="math",
            revision=NEMOTRON_ULTRA_SKYWORK_REVISION,
        ),
    }


def _unwrap_nemotron_answer(raw: Any) -> str:
    if not isinstance(raw, str):
        if isinstance(raw, list) and raw:
            return str(raw[0])
        return str(raw)
    stripped = raw.strip()
    if (stripped.startswith("[") and stripped.endswith("]")) or (stripped.startswith("{") and stripped.endswith("}")):
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
        if isinstance(value, list) and value:
            return str(value[0])
        return str(value)
    return stripped


def restore_nemotron_ultra_placeholder(
    row: Mapping[str, Any],
    sources: Mapping[tuple[str, str], Any],
) -> Mapping[str, Any]:
    placeholder = row.get(_NEMOTRON_PLACEHOLDER_KEY)
    if not isinstance(placeholder, Mapping):
        return row
    dataset_id = str(placeholder["dataset"])
    split = str(placeholder["split"])
    source = sources[(dataset_id, split)][int(placeholder["row"])]
    bare = str(source["prompt"][0]["content"])
    if dataset_id == DAPO_MATH_DATASET:
        if _NEMOTRON_DAPO_PREFIX in bare:
            bare = bare.split(_NEMOTRON_DAPO_PREFIX, 1)[1]
        if _NEMOTRON_DAPO_SUFFIX in bare:
            bare = bare.rsplit(_NEMOTRON_DAPO_SUFFIX, 1)[0]
    bare = bare.strip()
    if placeholder.get("mode") == "canonical":
        question = str(placeholder.get("lead", "")) + bare + str(placeholder.get("trail", ""))
    else:
        question = str(placeholder.get("prefix", "")) + bare + str(placeholder.get("suffix", ""))
    answer = _unwrap_nemotron_answer((source.get("reward_model") or {}).get("ground_truth"))

    restored = copy.deepcopy(dict(row))
    restored.pop(_NEMOTRON_PLACEHOLDER_KEY)
    restored["question"] = question
    restored["expected_answer"] = answer
    request_input = restored.get("responses_create_params", {}).get("input")
    if isinstance(request_input, list) and request_input and isinstance(request_input[0], dict):
        request_input[0]["content"] = question
    for matched_source in restored.get("matched_sources") or []:
        if isinstance(matched_source, dict) and "expected_answer" in matched_source:
            matched_source["expected_answer"] = answer
    return restored
