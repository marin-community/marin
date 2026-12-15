# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from verifyit.spec import Compare, StdioSpec

from experiments.post_training.task_curation.datasets.tasktrove.conversion.result import ConvertStatus
from experiments.post_training.task_curation.datasets.tasktrove.conversion.stdio_answer_checks import (
    SampleMismatch,
    StdioCase,
    answer_check_rejection,
    multi_answer_patterns,
    sample_mismatches,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.stdio_cases import case_files

TOKENS = StdioSpec(command="python3 /app/solution.py", compare=Compare.TOKENS)
FLOAT = StdioSpec(command="python3 /app/solution.py", compare=Compare.FLOAT, float_tolerance=1e-6)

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


# tasktrove-taco-ed4ee2fc…: the float compare accepts the prompt's `0.000000` for the stored `0`.
ZERO_PROBABILITY = """**Input:**
```
2 1 2
```

**Output:**
```
0.000000
```
"""


def cases(*pairs: tuple[str, str]) -> list[StdioCase]:
    return [StdioCase(stdin, stdout) for stdin, stdout in pairs]


def test_example_output_that_differs_from_its_hidden_copy_is_flagged():
    hidden = cases(("19 29\n", "2\n"), ("3 6\n", "2\n"))

    assert sample_mismatches(MOST_FREQUENT_DIVISOR, hidden, TOKENS) == [SampleMismatch("3 6", "3", ("2",))]


def test_every_disagreeing_example_is_reported():
    hidden = cases(("3 1\n2 4 1\n", "4 4\n"), ("4 3\n5 1 3 4\n", "3 3\n"), ("4 50\n5 1 10 2\n", "-1\n"))

    assert sample_mismatches(SQUARES, hidden, TOKENS) == [
        SampleMismatch("4 3 5 1 3 4", "2 1", ("3 3",)),
        SampleMismatch("3 1 2 4 1", "4 0", ("4 4",)),
    ]


def test_hidden_input_equal_to_an_example_output_is_not_compared():
    hidden = cases(("6\n", "3\n"), ("14\n", "6\n"), ("20\n", "15\n"))

    assert sample_mismatches(PRIME_GAME, hidden, TOKENS) == []


def test_example_is_compared_with_the_tasks_own_float_tolerance():
    hidden = cases(("2 1 2\n", "0\n"))

    assert sample_mismatches(ZERO_PROBABILITY, hidden, FLOAT) == []
    assert sample_mismatches(ZERO_PROBABILITY, hidden, TOKENS) == [SampleMismatch("2 1 2", "0.000000", ("0",))]


def example(stdin: str, stdout: str) -> str:
    return f"**Input:**\n```\n{stdin}\n```\n\n**Output:**\n```\n{stdout}\n```\n"


def test_example_matches_only_the_hidden_input_with_the_same_spaces():
    hidden = cases(("a b\n", "3\n"))

    assert sample_mismatches(example("a  b", "4"), hidden, TOKENS) == []


def test_indented_example_still_matches_its_hidden_input():
    hidden = cases(("10\n", "-1\n"))

    assert sample_mismatches(example("   10\n   ", "   3\n   "), hidden, TOKENS) == [SampleMismatch("10", "3", ("-1",))]


def test_example_is_flagged_when_any_hidden_copy_of_its_input_disagrees():
    hidden = cases(("3 6\n", "3\n"), ("3 6\n", "2\n"))

    assert sample_mismatches(example("3 6", "3"), hidden, TOKENS) == [SampleMismatch("3 6", "3", ("2",))]


# Sentences from taco prompts that let two correct programs print different output.
@pytest.mark.parametrize(
    "sentence",
    [
        "If there are multiple valid outputs, you may print any of them.",
        'The third test case can have multiple valid answers like "baa", "aab", or "aaa".',
        "This is just one of many possible correct outputs.",
        "Multiple solutions may exist.",
        "The edges can be printed in any order.",
        "If there are multiple valid sequences of operations with the minimum `k`, you may print any of them.",
    ],
)
def test_prompt_that_accepts_several_outputs_is_multi_answer(sentence):
    assert multi_answer_patterns(f"Solve the problem. {sentence} Read from stdin.")


# Sentences from taco prompts that the multi-answer check used to flag although each has one correct output:
# tie-breaks, counting or problem mechanics, and "any order" that describes the input or an operation.
@pytest.mark.parametrize(
    "sentence",
    [
        "If there are multiple solutions of the same length, you should return the lexicographically smallest one.",
        "If multiple valid outputs exist, return the one that is lexicographically smallest.",
        "In case of multiple possible solutions, print the solution with the minimum year.",
        'If there are multiple possible solutions, output "Multiple solutions".',
        "Hamed needs your assistance in figuring out how many solutions exist for the equation.",
        "You can submit multiple solutions, and your final score will be the highest score obtained.",
        "If there are multiple occurrences of m, any of them can be chosen.",
        '"I Hate You" if he cannot find any chocolates that meet the criteria.',
        "The numbers are provided in arbitrary order.",
        "You can permute the elements of `a` in any order you like.",
        "You can play the levels in any order.",
    ],
)
def test_prompt_with_one_correct_output_is_not_multi_answer(sentence):
    assert multi_answer_patterns(f"Solve the problem. {sentence} Read from stdin.") == ()


@pytest.mark.parametrize(
    "prompt, count, status",
    [
        ("Print the sum.", 4, ConvertStatus.TOO_FEW_CASES),
        ("Print the sum.", 5, None),
        ("Print any pair of numbers that sums to the input.", 5, ConvertStatus.MULTI_ANSWER),
        ("Print the sum.\n\n**Input:**\n```\n0 0\n```\n\n**Output:**\n```\n1\n```\n", 5, ConvertStatus.SAMPLE_MISMATCH),
    ],
)
def test_answer_check_rejection_types_the_first_failing_check(prompt, count, status):
    hidden = case_files([f"{n} {n}\n" for n in range(count)], [f"{2 * n}\n" for n in range(count)])

    rejection = answer_check_rejection(prompt, hidden, TOKENS)

    assert (rejection.status if rejection else None) == status
