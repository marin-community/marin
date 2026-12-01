# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a code reply with the shipped LeetCode check() harness: 1 when every assertion passes.

``config.json`` carries the row's ``preamble`` (the source's own runtime environment, verbatim
native prompt code), ``entry_point``, ``test_source`` and the ``starter_code`` provenance. The
source harness runs the candidate's last fenced block, or the full reply if there is no fence.
The parent process emits a single reward. Candidate failures and timeouts score 0.
Harness defects exit nonzero.
"""

import json
import multiprocessing
import os
import traceback
from contextlib import closing
from multiprocessing.connection import Connection
from pathlib import Path

from leetcode_harness import HarnessDefect, harness_reward

CANDIDATE_TIMEOUT = 300.0  # Leave time to return a reward before the 330-second grader timeout.


def run_harness(config: dict, answer: str, verdict: Connection) -> None:
    try:
        os.dup2(2, 1)  # Only the parent writes to reward stdout.
        result = str(harness_reward(config, answer)).encode()
    except Exception:
        traceback.print_exc()
        result = b""
    verdict.send_bytes(result)


def grade_reply(config: dict, answer: str) -> int:
    """Run the source harness in a bounded child process and read its verdict."""
    context = multiprocessing.get_context("fork")
    receiver, sender = context.Pipe(duplex=False)
    with receiver, sender, closing(context.Process(target=run_harness, args=(config, answer, sender))) as child:
        child.start()
        sender.close()
        try:
            if not receiver.poll(CANDIDATE_TIMEOUT):
                return 0
            result = receiver.recv_bytes(1)
        except EOFError:
            # The candidate exited before reporting a verdict.
            return 0
        finally:
            if child.is_alive():
                child.kill()
            child.join()
    if result not in (b"0", b"1"):
        raise HarnessDefect("The LeetCode harness did not produce a valid verdict")
    return int(result)


def main() -> None:
    config = json.loads(Path("/tests/config.json").read_text())
    answer = Path("/app/answer.txt").read_text()
    print(grade_reply(config, answer))


if __name__ == "__main__":
    main()
