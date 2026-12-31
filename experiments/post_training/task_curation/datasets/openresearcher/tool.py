# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The image-local JSON protocol of the pinned OpenResearcher BM25 environment.

One request arrives on stdin as ``{"name", "arguments", "state"}`` and one observation leaves on
stdout as JSON. The image's own state file must equal the request's state, so a task that pins a
different corpus, index or snippet budget cannot silently read this image's index.
"""

import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path

ROOT = Path("/opt/openresearcher")
"""The image's retrieval root, which holds ``state.json``, the index and the tokenizer."""


@contextmanager
def diagnostics_to_stderr() -> Iterator[None]:
    """Keep native and Python dependency logs off the JSON response channel."""
    # JVM logging writes to the native descriptor and bypasses redirect_stdout.
    sys.stdout.flush()
    with os.fdopen(os.dup(sys.stdout.fileno()), "w") as original:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        try:
            yield
        finally:
            sys.stdout.flush()
            os.dup2(original.fileno(), sys.stdout.fileno())


def main() -> None:
    request = json.load(sys.stdin)
    state = json.loads((ROOT / "state.json").read_text())
    if request["state"] != state:
        raise ValueError("Requested retrieval state differs from the immutable OpenResearcher image")
    with diagnostics_to_stderr():
        # The image-only backend initializes Java while importing its dependencies.
        backend = import_module(".retrieval", __package__)
        result = backend.retrieve(request, state, ROOT)
    json.dump(result, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    main()
