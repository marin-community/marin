# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.task_curation.scripts.taco_answer_checks import (
    SampleMismatch,
    multi_answer_patterns,
    sample_mismatches,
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
