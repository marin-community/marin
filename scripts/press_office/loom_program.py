#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Absolute-path Loom program that enters the shadow CLI."""

import os
import sys
from pathlib import Path


def main():
    os.chdir(Path(__file__).resolve().parents[2])
    names = ("PATH", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR", "WEAVER_WATCH")
    clean = {name: os.environ[name] for name in names if name in os.environ}
    os.execve(sys.executable, [sys.executable, "-m", "scripts.press_office", "watch"], clean)


if __name__ == "__main__":
    main()
