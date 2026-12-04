#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Absolute-path entry point for the scheduled Press Office watch."""

import os
import sys
from pathlib import Path


def main():
    os.chdir(Path(__file__).resolve().parents[2])
    os.execv(sys.executable, [sys.executable, "-m", "scripts.press_office", "watch"])


if __name__ == "__main__":
    main()
