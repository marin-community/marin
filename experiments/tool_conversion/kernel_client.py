# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Example client written into the workspace by a visible Bash setup call.

This executes stdin in a local IPython kernel when the setup call could start one.
When setup launched no kernel, or the connection file does not appear before the
startup deadline, it runs the cell directly in this interpreter instead. A kernel
that writes the file and then fails to become ready surfaces that failure. It is not a
model-facing tool and is not silently installed: a converted demonstration must
include the setup call that writes this file before invoking it through Bash.
Read README.md, "Scope and limits — read before reuse", before using this entry point.
"""

import ast
import os
import sys
import time
import traceback
from pathlib import Path

try:
    from jupyter_client import BlockingKernelClient
except ImportError:
    BlockingKernelClient = None

KERNEL_STARTUP_SECONDS = 30
CONNECTION_FILE = "kernel.json"
CELL_FILENAME = "<cell>"
PID_FILE = "kernel.pid"
DIRECT_NOTICE = "kernel unavailable; executing the cell directly — state does not persist between cells"


def run_cell_direct() -> None:
    """Execute the cell in this interpreter when no kernel can start.

    The persistent-kernel contract degrades to per-cell execution: stdout, stderr,
    printed final values and error exit status still flow through, but state does not
    survive between cells. The degradation is announced on stderr so the conversation
    can see it.
    """
    print(DIRECT_NOTICE, file=sys.stderr, flush=True)
    failed = False
    try:
        # The client lives in a temporary directory, so the task workspace needs an
        # explicit entry on the import path.
        workspace = os.getcwd()
        if workspace not in sys.path:
            sys.path.insert(0, workspace)
        module = ast.parse(sys.stdin.read(), CELL_FILENAME, "exec")
        last_expression = module.body.pop() if module.body and isinstance(module.body[-1], ast.Expr) else None
        scope = {"__name__": "__main__"}
        exec(compile(module, CELL_FILENAME, "exec"), scope)
        if last_expression is not None:
            value = eval(compile(ast.Expression(last_expression.value), CELL_FILENAME, "eval"), scope)
            if value is not None:
                print(repr(value), flush=True)
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        failed = True
    if failed:
        raise SystemExit(1)


def kernel_unavailable(pid_file: Path) -> bool:
    """Whether the recorded kernel process is gone, or its process record is unusable."""
    try:
        pid = int(pid_file.read_text())
    except ValueError:
        return True
    if pid <= 0:
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def main() -> None:
    connection_file = Path(sys.argv[1])
    pid_file = connection_file.with_name(PID_FILE)
    if BlockingKernelClient is None or not pid_file.exists():
        run_cell_direct()
        return
    deadline = time.monotonic() + KERNEL_STARTUP_SECONDS
    while not connection_file.exists():
        if time.monotonic() >= deadline or kernel_unavailable(pid_file):
            # The kernel exited or never wrote its connection file, so degrade to
            # direct execution rather than failing every cell of the conversation.
            run_cell_direct()
            return
        time.sleep(0.01)
    client = BlockingKernelClient(connection_file=sys.argv[1])
    client.load_connection_file()
    client.start_channels()
    failed = False
    try:
        client.wait_for_ready(timeout=KERNEL_STARTUP_SECONDS)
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
