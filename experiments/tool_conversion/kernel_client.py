# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Example client written into the workspace by a visible Bash setup call.

This executes stdin in a real local IPython kernel. It is not a model-facing
tool and is not silently installed: a converted demonstration must include its
file creation and kernel startup before invoking it through Bash.
Read README.md, "Scope and limits — read before reuse", before using this entry point.
"""

import sys
import time
import traceback
from pathlib import Path

try:
    from jupyter_client import BlockingKernelClient
except ImportError:
    BlockingKernelClient = None


def run_cell_direct() -> None:
    """Execute the cell in this interpreter when no kernel can start.

    The persistent-kernel contract degrades to per-cell execution: stdout, stderr and
    error exit status still flow through, but state does not survive between cells. The
    degradation is announced on stderr so the conversation can see it.
    """
    print(
        "kernel unavailable; executing the cell directly — state does not persist between cells",
        file=sys.stderr,
        flush=True,
    )
    failed = False
    try:
        code = sys.stdin.read()
        exec(compile(code, "<cell>", "exec"), {"__name__": "__main__"})
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        failed = True
    if failed:
        raise SystemExit(1)


def main() -> None:
    if BlockingKernelClient is None:
        run_cell_direct()
        return
    deadline = time.monotonic() + 30
    while not Path(sys.argv[1]).exists():
        if time.monotonic() >= deadline:
            # The kernel never started (no deps or a failed launch): degrade to direct
            # execution rather than failing every cell of the conversation.
            run_cell_direct()
            return
        time.sleep(0.01)
    client = BlockingKernelClient(connection_file=sys.argv[1])
    client.load_connection_file()
    client.start_channels()
    failed = False
    try:
        client.wait_for_ready(timeout=30)
        request = client.execute(sys.stdin.read(), store_history=True, stop_on_error=True)
        deadline = time.monotonic() + 120
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Kernel cell did not finish")
            message = client.get_iopub_msg(timeout=remaining)
            if message.get("parent_header", {}).get("msg_id") != request:
                continue
            content = message["content"]
            kind = message["msg_type"]
            if kind == "stream":
                stream = sys.stderr if content["name"] == "stderr" else sys.stdout
                print(content["text"], end="", file=stream, flush=True)
            elif kind in ("execute_result", "display_data"):
                if "text/plain" not in content["data"] or any(name.startswith("image/") for name in content["data"]):
                    raise ValueError("Non-text kernel output requires a different grounded conversion")
                print(content["data"]["text/plain"], flush=True)
            elif kind == "error":
                print("\n".join(content["traceback"]), file=sys.stderr, flush=True)
                failed = True
            elif kind == "status" and content["execution_state"] == "idle":
                break
    finally:
        client.stop_channels()
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
