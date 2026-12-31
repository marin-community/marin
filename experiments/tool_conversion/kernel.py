# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bash commands for notebook cells using a persistent IPython kernel when available."""

import hashlib
import shlex
from pathlib import Path

from experiments.tool_conversion import kernel_client
from experiments.tool_conversion.kernel_client import CONNECTION_FILE, PID_FILE

CLIENT_FILENAME = "cell.py"
PYTHON = "python3"


def kernel_command(code: str, identity: str, *, initialize: bool) -> str:
    """Keep each cell intact and attempt kernel setup on the first call."""
    directory = "/tmp/marin-python-" + hashlib.sha256(identity.encode()).hexdigest()
    delimiter = "CELL_" + hashlib.sha256(code.encode()).hexdigest()
    while delimiter in code.splitlines():
        delimiter += "_"
    command = ""
    if initialize:
        client = Path(kernel_client.__file__).read_text()
        command = (
            "set -e\n"
            f"mkdir {shlex.quote(directory)}\n"
            f"cat > {directory}/{CLIENT_FILENAME} <<'MARIN_KERNEL_CLIENT'\n{client}\nMARIN_KERNEL_CLIENT\n"
            f"if {PYTHON} -c 'import jupyter_client, ipykernel' 2>/dev/null; then\n"
            f"  nohup {PYTHON} -m ipykernel_launcher --IPKernelApp.parent_handle=0 -f {directory}/{CONNECTION_FILE} "
            f"> {directory}/kernel.log 2>&1 < /dev/null &\n"
            f"  echo $! > {directory}/{PID_FILE}\n"
            "fi\n"
        )
    return (
        command
        + f"{PYTHON} {directory}/{CLIENT_FILENAME} {directory}/{CONNECTION_FILE} <<'{delimiter}'\n{code}\n{delimiter}"
    )
