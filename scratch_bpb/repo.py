# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Import the third-party swe-pretrain harness (https://github.com/wenhaochai/swe-pretrain) at a pinned commit (scratch).

The harness defines AgenticBPB; its span regexes, token-to-span assignment and window plan are imported, never copied.
``SWE_PRETRAIN_DIR`` names an existing checkout; without it the pinned commit is cloned into a temporary directory.
"""

import importlib
import os
import subprocess
import sys
import tempfile
from types import ModuleType

REPO_URL = "https://github.com/wenhaochai/swe-pretrain"
PINNED_COMMIT = "3790e6bfa46cdea50c70f108475eb73aea0c4e49"


def checkout() -> str:
    path = os.environ.get("SWE_PRETRAIN_DIR")
    if path:
        return path
    path = os.path.join(tempfile.gettempdir(), f"swe-pretrain-{PINNED_COMMIT[:10]}")
    if not os.path.isdir(os.path.join(path, "swe_pretrain")):
        subprocess.run(["git", "clone", "--quiet", REPO_URL, path], check=True)
        subprocess.run(["git", "-C", path, "checkout", "--quiet", PINNED_COMMIT], check=True)
    os.environ["SWE_PRETRAIN_DIR"] = path
    return path


def _module(name: str) -> ModuleType:
    path = checkout()
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module(name)


def score_module() -> ModuleType:
    """``swe_pretrain.score``: span regexes and the token-to-span mask (numpy only)."""
    return _module("swe_pretrain.score")


def bpb_module() -> ModuleType:
    """``swe_pretrain.bpb``: the sliding-window plan and per-token bits (imports torch)."""
    return _module("swe_pretrain.bpb")


def models_module() -> ModuleType:
    """``swe_pretrain.models``: loader for the harness's released checkpoints (imports torch)."""
    return _module("swe_pretrain.models")
