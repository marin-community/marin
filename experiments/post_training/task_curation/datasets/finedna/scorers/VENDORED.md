# FineDNA DNA Skills scorer

Atlas ships the Carbon-X strict verifier and its Apache 2.0 license with each DNA Skills task.
The verifier is copied byte for byte from the [pinned source](https://github.com/huggingface/carbon/blob/4ca3ce3e5c55e5821d6068bac5c6e3806027a26f/carbon-x/src/carbon_x/dna_skills/verify.py).
The Atlas wrapper strips Carbon's DNA tags from completions as the [release reward](https://github.com/huggingface/carbon/blob/4ca3ce3e5c55e5821d6068bac5c6e3806027a26f/carbon-x/src/carbon_x/rewards.py) does.
