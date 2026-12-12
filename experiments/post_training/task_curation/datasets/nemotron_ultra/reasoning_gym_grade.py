# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a Nemotron Ultra Reasoning Gym reply with the pinned scorer and targeted repairs.

Verifyit extracts the candidate from the final answer and scores it with the pinned Reasoning Gym
scorer or a targeted repair. The entry metadata's source_dataset names the task.
"""

import contextlib
import json
import sys
from pathlib import Path

from verifyit.grade import InvalidTask
from verifyit.modes.grade_reasoning_gym import score_reasoning_gym_answer

sys.path.insert(0, "/tests")

from skyrl_gym.envs.nemotron_ultra.answer_extraction import final_answer_text

CONFIG = Path("/tests/config.json")
ANSWER = Path("/app/answer.txt")


def main() -> None:
    contract = json.loads(CONFIG.read_text())["contract"]
    entry = {"question": contract["question"], "answer": contract.get("answer"), "metadata": contract["metadata"]}
    dataset = contract["metadata"]["source_dataset"]
    answer = final_answer_text(ANSWER.read_text())
    with contextlib.redirect_stdout(sys.stderr):
        try:
            reward = score_reasoning_gym_answer(dataset, entry, answer)
        except InvalidTask:
            raise
        except Exception as error:
            # Check the reference when available; some datasets have no reference answer.
            reference = entry["answer"]
            if reference is not None and not score_reasoning_gym_answer(dataset, entry, reference) > 0:
                raise ValueError("Reasoning Gym reference answer does not score") from error
            print(f"Reasoning Gym candidate scorer raised {type(error).__name__}", file=sys.stderr)
            reward = 0.0
    print(reward)


if __name__ == "__main__":
    main()
