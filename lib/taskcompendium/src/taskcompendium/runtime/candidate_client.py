# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run candidate programs from a script grader in fresh machines on the worker.

The runtime stages this file at ``/tests/candidate_client.py`` for every script grader that declares a
candidate environment, and names its relay in ``TASKCOMPENDIUM_CANDIDATE_URL``. It uses only the standard
library and no annotations, so it runs on the grader machine's own Python 3.8 or later.
"""

import base64
import json
import os
import urllib.error
import urllib.request

URL_VARIABLE = "TASKCOMPENDIUM_CANDIDATE_URL"
# The relay's largest request body in bytes: a copy of Shellbox's limit, which this machine cannot import.
MAX_BODY = 4 * 1024 * 1024


class CandidateRunError(RuntimeError):
    """The request was too large to send (413) or refused by the relay (400), both grader errors, or the worker could
    not run it (503)."""

    def __init__(self, status, reason):
        super().__init__(f"Candidate request failed with status {status}: {reason}")
        self.status = status
        self.reason = reason


def run_candidate(files, argv, cases, limits):
    """Run ``argv`` once per case in a fresh candidate machine and return the result.

    The relay admits one request at a time per grade, and only when its worst case fits the relay's response size,
    its request timeout, and the grader's time limit less a reserve for the grader's own work.

    Args:
        files: Maps normalized relative POSIX paths to bytes, written below the cases' shared working directory.
        argv: The program and its arguments.
        cases: One ``bytes`` per case, given to the program on stdin.
        limits: Per-case ``wall_time``, ``cpu_time``, ``memory_mb``, ``file_size_mb``, ``processes`` and
            ``output_bytes``.

    Returns:
        A dict whose ``termination`` is ``completed``, ``deadline``, ``unreported`` or ``machine_lost``. Its
        ``cases`` hold one dict per case, in order, only when the run completed: ``termination``, ``exit_code``,
        ``signal``, ``stdout`` and ``stderr`` (bytes), ``stdout_truncated``, ``stderr_truncated``, ``cpu_time``,
        ``wall_time`` and ``max_rss_kb``. Every termination is the candidate's own outcome for the grader to score.

    Raises:
        RuntimeError: ``TASKCOMPENDIUM_CANDIDATE_URL`` is not set, so the grader runs without candidate machines.
        CandidateRunError: The encoded request exceeds the relay's ``MAX_BODY``, raised with status 413 before
            anything is sent, or the relay answered with any status but 200.
    """
    url = os.environ.get(URL_VARIABLE)
    if not url:
        raise RuntimeError(URL_VARIABLE + " is not set; the runtime sets it only for a declared candidate environment")
    body = json.dumps(
        {
            "files": {path: _encode(data) for path, data in files.items()},
            "argv": list(argv),
            "cases": [_encode(case) for case in cases],
            "limits": dict(limits),
        }
    ).encode()
    if len(body) > MAX_BODY:
        raise CandidateRunError(413, f"The request body of {len(body)} bytes exceeds the relay's {MAX_BODY}")
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    # The relay listens on the machine's loopback interface; a proxy named in the environment must not carry it.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request) as response:
            status = response.status
            reply = response.read()
    except urllib.error.HTTPError as error:
        raise CandidateRunError(error.code, error.read().decode(errors="replace")) from None
    if status != 200:
        raise CandidateRunError(status, reply.decode(errors="replace"))
    result = json.loads(reply)
    for case in result["cases"]:
        case["stdout"] = _decode(case["stdout"])
        case["stderr"] = _decode(case["stderr"])
    return result


def _encode(data):
    return base64.b64encode(data).decode()


def _decode(text):
    return base64.b64decode(text, validate=True)
