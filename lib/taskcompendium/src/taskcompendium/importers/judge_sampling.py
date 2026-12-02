# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Judge sampling per judge model: greedy decoding with each endpoint's top-p and reasoning effort."""

from verifyit.spec import JudgeSamplingParams, ReasoningEffort

GPT_OSS_120B_JUDGE_SAMPLING = JudgeSamplingParams(temperature=0.0, top_p=1.0, reasoning_effort=ReasoningEffort.MEDIUM)
"""openai/gpt-oss-120b on Together, the evaluation launcher's judge.

Together leaves top-p to the model's generation_config.json, which sets none for gpt-oss-120b, so
the engine's 1.0 applies (https://docs.together.ai/docs/inference/chat/parameters,
https://huggingface.co/openai/gpt-oss-120b/blob/main/generation_config.json). Together's default
reasoning effort for gpt-oss is medium (https://docs.together.ai/docs/gpt-oss), as is the model's
chat template (https://huggingface.co/openai/gpt-oss-120b/blob/main/chat_template.jinja).
"""

GPT_4O_MINI_JUDGE_SAMPLING = JudgeSamplingParams(temperature=0.0, top_p=1.0, reasoning_effort=ReasoningEffort.NONE)
"""gpt-4o-mini on OpenAI, which does not reason; OpenAI's top-p default is 1
(https://platform.openai.com/docs/api-reference/chat/create)."""
