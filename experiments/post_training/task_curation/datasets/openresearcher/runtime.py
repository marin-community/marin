# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the retrieval runtime that indexing an offline corpus needs.

Pyserini and a JVM are image-only dependencies: the published actor image carries them, and a
regional CPU job that has to index a new corpus builds the same pair into its own scratch directory.
Both paths use this module, so the pinned versions live in one place.
"""

import os
import subprocess
from pathlib import Path

RUNTIME_REQUIREMENTS = ("pyserini==1.2.0", "torch==2.7.0+cpu", "transformers==4.53.2", "openai==1.97.0")
"""The retrieval runtime the published index was built with.

pyserini's Lucene searcher imports its OpenAI encoder module, which builds a client at import; that
version tolerates an unset key, and no reader of this corpus asks it for an embedding.
"""

CPU_WHEEL_INDEX = "https://download.pytorch.org/whl/cpu"
JAVA_ARCHIVE = (
    "https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.9%2B10/"
    "OpenJDK21U-jre_x64_linux_hotspot_21.0.9_10.tar.gz"
)
JAVA_DIRECTORY = "java21"


def ensure_runtime(runtime: Path) -> Path:
    """A Pyserini venv and a JVM under ``runtime``, reused when an earlier task already built them."""
    python = runtime / "bin" / "python"
    if python.is_file():
        return python
    subprocess.run(["uv", "venv", "--python", "3.12", str(runtime)], check=True)
    env = {**os.environ, "UV_EXTRA_INDEX_URL": CPU_WHEEL_INDEX, "UV_INDEX_STRATEGY": "unsafe-best-match"}
    subprocess.run(
        ["uv", "pip", "install", "--python", str(python), *RUNTIME_REQUIREMENTS],
        check=True,
        env=env,
    )
    java = runtime / JAVA_DIRECTORY
    java.parent.mkdir(parents=True, exist_ok=True)
    archive = runtime / "java21.tar.gz"
    subprocess.run(["curl", "-fsSL", "-o", str(archive), JAVA_ARCHIVE], check=True)
    java.mkdir(exist_ok=True)
    subprocess.run(["tar", "-xzf", str(archive), "-C", str(java), "--strip-components=1"], check=True)
    archive.unlink()
    return python


def java_home(runtime: Path) -> Path:
    return runtime / JAVA_DIRECTORY
