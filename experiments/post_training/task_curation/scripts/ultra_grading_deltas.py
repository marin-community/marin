# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay the pre-fold Ultra golden matrix through the folded tasks and record each delta.

Run with the local grader image built (see ``tests/local_grader.py``), passing the lock that image
was built from. Writes ``tests/fixtures/nemotron_ultra/grading_deltas.json``: for every captured
reply, its pre-fold reward and the folded reward, plus the rendered verifier spec of every judge and
math task. Lean entries are not replayed without the Lean image.
"""

import argparse
import json
from pathlib import Path

from taskcompendium.convert.code import CODE_GRADER_MEMORY_MB
from taskcompendium.models import AssistantToolCalls, ConversationToolCall, TextMessage, verifyit_spec
from taskcompendium.pipeline.models import Reply
from verifyit.spec import render_spec

from experiments.post_training.task_curation.datasets.nemotron_ultra.components import pipeline_name
from experiments.post_training.task_curation.tests.conversion import converted_task
from experiments.post_training.task_curation.tests.local_grader import grade, local_grader_machines
from experiments.post_training.task_curation.tests.ultra_rows import COMPONENT_ROWS, RECIPES

GOLDEN = Path(__file__).resolve().parents[1] / "tests/fixtures/nemotron_ultra/grading_golden.json"
DELTAS = GOLDEN.with_name("grading_deltas.json")
SPEC_COMPONENTS = (
    "ultra_sft_step3200_abstention",
    "ultra_sft_step3200_instruction_following",
    "ultra_sft_step3200_jailbreak",
    "ultra_sft_step3200_math_cot",
    "ultra_sft_step3200_math_tir",
    "ultra_sft_step3200_multichallenge_len40k",
    "ultra_sft_step3200_tau_pivot",
    "ultra_sft_step3200_toolcall_schema",
    "language_mixing_hs3_ultra_genrm_fmt",
)


def task(path: str, lock: Path):
    blend = "mopd" if path == "ultra_v3_agentic_rl_step73_structured_outputs_v2" else "rlvr2"
    converted = converted_task(RECIPES[pipeline_name(blend, path)], COMPONENT_ROWS[path])
    placement = getattr(converted.grader, "placement", None)
    if placement is None:
        return converted
    environment = placement.environment.model_copy(update={"packages_lock": str(lock)})
    return converted.model_copy(
        update={
            "grader": converted.grader.model_copy(
                update={"placement": placement.model_copy(update={"environment": environment})}
            )
        }
    )


def reply(entry: dict) -> Reply:
    if entry.get("tool_call"):
        calls = tuple(
            ConversationToolCall(call_id=call["call_id"], name=call["name"], arguments=call["arguments"])
            for call in entry["tool_call"]
        )
        return Reply(AssistantToolCalls(calls=calls))
    return Reply(TextMessage(role="assistant", content=entry["reply"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True, help="requirements.lock of the local grader image")
    args = parser.parse_args()
    golden = json.loads(GOLDEN.read_text())
    machines = local_grader_machines()
    rows = []
    for entry in golden["rewards"]:
        record = {
            "component": entry["component"],
            "reply": entry["reply"],
            "tool_call": entry.get("tool_call"),
            "before": entry["reward"],
        }
        if entry["component"] == "ultra_sft_step3200_lean":
            record["after"] = None
            record["note"] = "Lean image not built; not replayed"
        else:
            result = grade(task(entry["component"], args.lock), reply(entry), machines, CODE_GRADER_MEMORY_MB)
            record["after"] = result.reward
            record["status"] = result.status.value
            record["changed"] = result.reward != entry["reward"]
        rows.append(record)
    specs = []
    for path in SPEC_COMPONENTS:
        spec = verifyit_spec(task(path, args.lock).grader)
        specs.append({"component": path, "spec": render_spec(spec)})
    DELTAS.write_text(json.dumps({"rewards": rows, "specs": specs}, indent=2, sort_keys=True) + "\n")
    changed = sum(1 for row in rows if row.get("changed"))
    print(f"wrote {DELTAS}: {changed} of {len(rows)} rewards changed")


if __name__ == "__main__":
    main()
