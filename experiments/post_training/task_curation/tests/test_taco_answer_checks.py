# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from shellbox.machine import CommandSemantics
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    GraderMachine,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.scripts.taco_answer_checks import (
    DropReason,
    SampleMismatch,
    multi_answer_patterns,
    sample_mismatches,
    taco_drops,
)

# Example sections and hidden tests from taco rows in
# open-athena/tasktrove-taco-built-image-qc-drop-20261207-v1@64af5b59.

# tasktrove-taco-8a4da430…: the prompt's Example 2 says `3 6 -> 3`; the hidden copies of `3 6` expect 2.
MOST_FREQUENT_DIVISOR = """## Examples

### Example 1

**Input:**
```
19 29
```

**Output:**
```
2
```

### Example 2

**Input:**
```
3 6
```

**Output:**
```
3
```
"""

# tasktrove-taco-8d35c41f…: valid outputs differ from the stored ones on two of the three examples.
SQUARES = """## Examples

### Example 1

**Input:**
```
4 3
5 1 3 4
```

**Output:**
```
2 1
```

### Example 2

**Input:**
```
3 1
2 4 1
```

**Output:**
```
4 0
```

### Example 3

**Input:**
```
4 50
5 1 10 2
```

**Output:**
```
-1
```
"""

# tasktrove-taco-658ac011…dbd10e4c: consistent examples, but the hidden test with input `6` matches
# Example 1's output block; only Input-labelled blocks may be compared.
PRIME_GAME = """## Examples

### Example 1

**Input**
```
14
```

**Output**
```
6
```

### Example 2

**Input**
```
20
```

**Output**
```
15
```
"""


def test_example_output_that_differs_from_its_hidden_copy_is_flagged():
    hidden = {"19 29": {"2"}, "3 6": {"2"}}

    assert sample_mismatches(MOST_FREQUENT_DIVISOR, hidden) == [SampleMismatch("3 6", "3", ("2",))]


def test_every_disagreeing_example_is_reported():
    hidden = {"3 1 2 4 1": {"4 4"}, "4 3 5 1 3 4": {"3 3"}, "4 50 5 1 10 2": {"-1"}}

    assert sample_mismatches(SQUARES, hidden) == [
        SampleMismatch("4 3 5 1 3 4", "2 1", ("3 3",)),
        SampleMismatch("3 1 2 4 1", "4 0", ("4 4",)),
    ]


def test_hidden_input_equal_to_an_example_output_is_not_compared():
    hidden = {"6": {"3"}, "14": {"6"}, "20": {"15"}}

    assert sample_mismatches(PRIME_GAME, hidden) == []


def test_multi_answer_wording_is_detected_and_free_play_order_is_not():
    assert multi_answer_patterns("If there are multiple solutions, print any of them.")
    assert multi_answer_patterns("You can play the levels in any order.") == ()


def _task_spec(task_id: str, prompt: str, hidden: list[tuple[str, str]]) -> str:
    cases = [
        inline_resource(f"cases/{kind}_{index}.txt", text.encode())
        for index, pair in enumerate(hidden)
        for kind, text in zip(("input", "output"), pair, strict=True)
    ]
    task = TaskSpec(
        id=task_id,
        source=Source(dataset="taco", revision="fixture", row=task_id, importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("sh", "/tests/test.sh"),
            placement=GraderMachine(
                environment=EnvironmentRequirements(
                    command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="verifyit==1\n"
                )
            ),
        ),
        resources=ResourceGroups(verifier=(*cases, inline_resource("test.sh", b"exec verifyit"))),
    )
    return task.model_dump_json()


def test_task_with_fewer_than_five_hidden_tests_is_dropped():
    prompt = "Print the sum of the two numbers.\n\n**Input:**\n```\n1 2\n```\n\n**Output:**\n```\n3\n```\n"
    four = _task_spec("four", prompt, [("1 2", "3"), ("2 2", "4"), ("5 5", "10"), ("0 7", "7")])
    five = _task_spec("five", prompt, [("1 2", "3"), ("2 2", "4"), ("5 5", "10"), ("0 7", "7"), ("9 1", "10")])

    assert [(drop.task_id, drop.reason) for drop in taco_drops([four, five])] == [("four", DropReason.FEW_HIDDEN_TESTS)]
