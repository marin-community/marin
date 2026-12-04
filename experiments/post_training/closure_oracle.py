# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check closure fixtures against the pinned production reasoning and Hermes parsers on CPU."""

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from transformers import AutoTokenizer
from verifyit.closure_compiler import compile_structure
from verifyit.modes.grade_json_schema import grade_json_schema_candidate

from experiments.post_training.closure_replay import TOKENIZER, TOKENIZER_REVISION

PARSER_VERSION = "0.0.0.dev20261118+marin.47a8e415bff1.cu132"
PLUGIN_SHA256 = "b29b39b3f2ea0ff95e916474abad887129429848a43cbd506624756acaba0219"
HERMES_SHA256 = "5f92ff06b90a080341c9a313349cb7401064dd65de728306d9f475ba770fa8bb"
DELEGATING_SHA256 = "543860ba3b779367611450e6721f8b3232619aab21357eec8e639e95e2c181a8"


def _installed_parser(plugin: Path):
    if importlib.metadata.version("vllm") != PARSER_VERSION:
        raise ValueError("Installed parser version differs from the pinned production release")
    if hashlib.sha256(plugin.read_bytes()).hexdigest() != PLUGIN_SHA256:
        raise ValueError("Reasoning plugin differs from the pinned production source")
    # vLLM is optional outside the regional oracle-check environment.
    parser_module = importlib.import_module("vllm.parser")
    hermes = importlib.import_module("vllm.tool_parsers.hermes_tool_parser").Hermes2ProToolParser
    delegating = importlib.import_module("vllm.parser.abstract_parser").DelegatingParser
    for parser_class, expected in ((hermes, HERMES_SHA256), (delegating, DELEGATING_SHA256)):
        if hashlib.sha256(Path(inspect.getfile(parser_class)).read_bytes()).hexdigest() != expected:
            raise ValueError("Installed parser implementation differs from the qualified source")
    spec = importlib.util.spec_from_file_location("mochi_pinned_multi_think", plugin)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    factory = parser_module.ParserManager.get_parser(
        tool_parser_name="hermes", reasoning_parser_name="grug_multi_think", enable_auto_tools=True
    )
    assert factory is not None
    return factory


@dataclass(frozen=True)
class OracleComparison:
    fixture: str
    oracle_accepted: bool
    compiler_valid: bool
    classes: tuple[int, ...]
    agreement: bool


def check_oracle(plugin: Path) -> dict:
    factory = _installed_parser(plugin)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    schema = {"type": "object", "required": ["mode"], "properties": {"mode": {"enum": ["safe"]}}}
    tools = [{"type": "function", "function": {"name": "run", "parameters": schema}}]
    request_type = importlib.import_module("vllm.entrypoints.openai.chat_completion.protocol").ChatCompletionRequest
    request = request_type(model="fixture", messages=[{"role": "user", "content": "Run the tool."}], tools=tools)
    call = '<tool_call>{"name":"run","arguments":{"mode":"safe"}}</tool_call>'
    prefix = "<|start_think|>plan<|end_think|>"
    fixtures = [
        ("valid", prefix + call),
        ("tool_in_reasoning", "<|start_think|>plan" + call),
        ("nested_json", prefix + '<tool_call>{"name":"run","arguments":{"mode":[</tool_call>'),
        ("schema", prefix + call.replace('"safe"', '"unsafe"')),
        ("doubled_tool", prefix + "<tool_call>" + call),
    ]
    rows = []
    for name, text in fixtures:
        # Synthetic fixtures are tokenized once to create their input IDs.
        # Historical replay never re-tokenizes decoded sampled text.
        ids = tokenizer.encode(text, add_special_tokens=False)
        parser = factory(tokenizer, tools=request.tools, chat_template_kwargs={"enable_thinking": True})
        _, _, calls = parser.parse(text, request, enable_auto_tools=True, model_output_token_ids=ids)
        accepted = bool(calls)
        if accepted:
            accepted = all(
                call.name == "run" and grade_json_schema_candidate(schema, json.loads(call.arguments)).reward == 1.0
                for call in calls
            )
        errors = compile_structure(text, "stop", tools=tools)
        rows.append(
            OracleComparison(
                name,
                accepted,
                not errors,
                tuple(sorted({int(error.failure_class) for error in errors})),
                accepted == (not errors),
            )
        )
    return {
        "parser_version": PARSER_VERSION,
        "plugin_sha256": PLUGIN_SHA256,
        "fixtures": [asdict(row) for row in rows],
        "all_agree": all(row.agreement for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = check_oracle(args.plugin)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if not result["all_agree"]:
        raise ValueError("Compiler/oracle fixture disagreement; inspect the bounded oracle report")


if __name__ == "__main__":
    main()
