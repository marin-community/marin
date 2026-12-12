# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a code reply with the shipped LeetCode check() harness: 1 when every assertion passes.

``config.json`` carries the row's ``preamble`` (the source's own runtime environment, verbatim
native prompt code), ``entry_point``, ``test_source`` and the ``starter_code`` provenance. The
source harness runs the candidate's last fenced block, or the full reply if there is no fence.
The parent process emits a single reward. Candidate failures and timeouts score 0.
Harness defects exit nonzero.
"""

import multiprocessing
import os
import sys
import traceback
from contextlib import closing
from multiprocessing.connection import Connection
from pathlib import Path

from leetcode_harness import HarnessConfig, HarnessDefect, harness_reward

CANDIDATE_TIMEOUT = 300.0  # Leave time for the parent to return the reward before its outer deadline.


def run_harness(config: HarnessConfig, answer: str, verdict: Connection) -> None:
    try:
        os.dup2(2, 1)  # Only the parent writes to reward stdout.
        result = str(harness_reward(config, answer)).encode()
    except Exception:
        traceback.print_exc()
        result = b""
    verdict.send_bytes(result)


def grade_reply(config: HarnessConfig, answer: str) -> int:
    """Return 1 for a passing reply and 0 for a failed, timed-out or interrupted reply.

    Raises:
        HarnessDefect: The harness reported an error or an invalid verdict.
    """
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
            # Python harness errors report a verdict explicitly. A child that
            # exits during candidate execution may close the pipe without one.
            return 0
        finally:
            if child.is_alive():
                child.kill()
            child.join()
    if result not in (b"0", b"1"):
        raise HarnessDefect("The LeetCode harness did not produce a valid verdict")
    return int(result)


def main(config_path: Path = Path("/tests/config.json"), answer_path: Path = Path("/app/answer.txt")) -> None:
    """Print the reward for a reply using the packaged harness configuration."""
    config = HarnessConfig.from_json(config_path.read_text())
    answer = answer_path.read_text()
    print(grade_reply(config, answer))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
