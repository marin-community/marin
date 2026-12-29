# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Open one owner's Loom at http://127.0.0.1:7878 on this machine.

`kubectl port-forward` connects from the node's side of a Kata VM, so it cannot reach a server that
listens on loopback inside the VM. This tunnel runs one `kubectl exec` for each connection.
"""

import argparse
import contextlib
import socketserver
import subprocess

LOOM_PORT = 7878
# `kubeContext` in Pulumi.cw-us-east-02a.yaml, the only stack.
KUBE_CONTEXT = "marin-gpu_US-EAST-02A"


class Tunnel(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner", help="short name from `owners` in the stack config")
    parser.add_argument("--context", default=KUBE_CONTEXT)
    parser.add_argument("--port", type=int, default=LOOM_PORT, help="local port")
    args = parser.parse_args()

    kubectl = ["kubectl", "--context", args.context, "--namespace", "loom"]
    command = [*kubectl, "exec", "-i", f"loom-{args.owner}-0", "--", "socat", "-", f"TCP:127.0.0.1:{LOOM_PORT}"]

    class Connection(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            subprocess.run(command, stdin=self.request, stdout=self.request, check=False)

    with contextlib.suppress(KeyboardInterrupt), Tunnel(("127.0.0.1", args.port), Connection) as tunnel:
        print(f"Loom for {args.owner}: http://127.0.0.1:{args.port} (Ctrl-C to stop)")
        tunnel.serve_forever()


if __name__ == "__main__":
    main()
