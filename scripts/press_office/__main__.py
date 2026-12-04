# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Maintainer entry point with an allowlisted child environment."""

import os
import sys

from scripts.press_office import collect, discord, intake, watch

NETWORK_ENV = ("PATH", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR", "LANG", "LC_ALL")
SHADOW_ENV = {
    "MARIN_PRESS_SHADOW": "1",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_TERMINAL_PROMPT": "0",
}
WATCH_ENV = ("WEAVER_API", "WEAVER_WATCH", "WEAVER_WATCH_MODE", "PYTHONPATH", "LOOM_TOKEN")


def main():
    watch_run = len(sys.argv) > 1 and sys.argv[1] == "watch"
    passthrough = {*NETWORK_ENV, "LC_CTYPE"}
    if watch_run:
        passthrough.update(WATCH_ENV)
    clean = {name: os.environ[name] for name in passthrough if name in os.environ} | SHADOW_ENV
    if dict(os.environ) != clean:
        os.execve(sys.executable, [sys.executable, "-m", "scripts.press_office", *sys.argv[1:]], clean)
    commands = {
        "collect": collect.main,
        "intake": intake.main,
        "discord": discord.main,
        "watch": watch.main,
    }
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        raise SystemExit("usage: python -m scripts.press_office {collect,intake,discord,watch} ...")
    commands[sys.argv.pop(1)]()


if __name__ == "__main__":
    main()
