# Temporary probe: re-run the reviewer's examples against the current head.
import sys

sys.path.insert(0, "lib/taskcompendium/tests")
from test_answer_contract import multi_turn_task, task_with  # noqa: E402

from taskcompendium.models import (  # noqa: E402
    AnswerType,
    Boxed,
    ConversationInput,
    EnvironmentRequirements,
    FinalAction,
    FunctionDefinition,
    PlainText,
    StatedFormat,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.answer_contract import answer_contract_check, demanded_formats  # noqa: E402

CASES = [
    ("codex-p2", "What is 6*7? Response format: a single integer.", PlainText(), "PASS"),
    ("json-1", "Is the sky blue?\nResponse format: yes or no.", PlainText(), "PASS"),
    ("json-2", 'Is {"a": 1} valid JSON? Answer yes or no.', PlainText(), "PASS"),
    ("json-3", "Explain why this is not valid JSON: {a:1}", PlainText(), "PASS"),
    ("json-4", "Rewrite the paragraph based on the given format: title, then summary.", PlainText(), "PASS"),
    ("json-5", "Fit the data to the following format: Name - Age", PlainText(), "PASS"),
    ("json-positive", "Answer as a JSON object with two fields.", PlainText(), "FAIL"),
    ("list", "Name the primary colors as a comma-separated list.", PlainText(), "PASS"),
    ("list-boxed", "Put your answer inside \\boxed{} as a comma-separated list.", PlainText(), "FAIL"),
    ("boxed", "Put your answer inside \\boxed{}.", PlainText(), "FAIL"),
    ("boxed", "Put your answer inside \\boxed{}.", Boxed(), "PASS"),
    ("stated", "Answer as a JSON object with two fields.", StatedFormat(), "PASS"),
    ("wrapped", "Put your answer inside \\boxed{}.", FinalAction(normal_submission=StatedFormat()), "PASS"),
]

failures = 0
for name, prompt, fmt, expected in CASES:
    result = answer_contract_check(task_with(prompt, answer_format=fmt))
    ok = result.status.name == expected
    if not ok:
        failures += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name:14s} {type(fmt).__name__:12s} {result.status.name:5s} (want {expected}) {prompt[:60]!r}")

# Native action: FinalAction appends no instruction, so a tool-calling JSON prompt passes.
from test_answer_contract import ROW  # noqa: E402

native = TaskSpec(
    id="format-probe",
    context=ConversationInput(
        events=(TextMessage(role="user", content="Tool arguments must be valid JSON. Response format: call exactly one tool."),)
    ),
    environment_requirements=EnvironmentRequirements(),
    answer_type=AnswerType.NATIVE_ACTION,
    answer_format=FinalAction(),
    final_tools=(FunctionDefinition(name="submit_answer", parameters={"type": "object"}),),
    grader=task_with("x").grader,
    source=ROW,
)
r = answer_contract_check(native)
print(("ok  " if r.status.name == "PASS" else "FAIL"), "native:", r.status.name, "want PASS")
failures += r.status.name != "PASS"

# Two-turn scan: boxed in an earlier user turn, plain question in the final turn.
two_turn = multi_turn_task("Put your answer inside \\boxed{}.", "What is the capital of France?")
r = answer_contract_check(two_turn)
print(("ok  " if r.status.name == "PASS" else "FAIL"), "two-turn earlier boxed:", r.status.name, "want PASS")
failures += r.status.name != "PASS"

# Two-turn scan: boxed in the final turn still fails.
two_turn_final = multi_turn_task("What is 2+2?", "Put your answer inside \\boxed{}.")
r = answer_contract_check(two_turn_final)
print(("ok  " if r.status.name == "FAIL" else "FAIL"), "two-turn final boxed:", r.status.name, "want FAIL")
failures += r.status.name != "FAIL"

# The revision bump: fingerprints.py must have no diff against main.
raise SystemExit(1 if failures else 0)
