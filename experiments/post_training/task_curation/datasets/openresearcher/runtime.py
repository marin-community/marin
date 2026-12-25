# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the pinned retrieval runtime the OpenResearcher actor image layers its index on.

The runtime carries Pyserini, the JVM, the tokenizer and the image-local retrieval modules. It is
built through the maintained environment builder from ``RuntimeDockerfile``; ``image_context.py``
then layers the verified Lucene index and the pinned state file on top of its digest.

Pyserini and a JVM are image-only dependencies, so a regional CPU job that has to index a new corpus
builds the same pair into its own scratch directory through ``ensure_runtime``. Both paths read the
pinned requirements from this module, so the versions live in one place.
"""

import argparse
import logging
import os
import subprocess
from pathlib import Path

from marin.execution.lazy import run
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.task_curation.environment import Archive, Environment
from experiments.post_training.task_curation.images.build import environment_artifact

IMPLEMENTATION_REPOSITORY = "marin-community/marin"
IMPLEMENTATION_REVISION = "036cceab31e06844720488fd29e504d479777f05"
IMPLEMENTATION_ARCHIVE = f"https://github.com/{IMPLEMENTATION_REPOSITORY}/archive/{IMPLEMENTATION_REVISION}.tar.gz"
IMPLEMENTATION_SHA256 = "461b10db82d9d021123c9f5da4c8790a5e89a1dd55166cc9aff87041289df236"
TOKENIZER_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
IMAGE_REPOSITORY = "ghcr.io/marin-community/rl-data-openresearcher"
CPU_PACKAGE_INDEX = "https://download.pytorch.org/whl/cpu"
JAVA_ARCHIVE = (
    "https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.9%2B10/"
    "OpenJDK21U-jre_x64_linux_hotspot_21.0.9_10.tar.gz"
)
JAVA_SHA256 = "aeab55d064a1a27a3744b0880b9b414077b4ed2b1790817eea3df60aec946431"
JAVA_DIRECTORY = "java21"
"""The scratch directory `ensure_runtime` unpacks the JVM into."""

RUNTIME_REQUIREMENTS = ("pyserini==1.2.0", "openai==1.97.0", "transformers==4.53.2", "torch==2.7.0+cpu")
"""The retrieval runtime the published index was built with, in the order the published runtime declares.

pyserini's Lucene searcher imports its OpenAI encoder module, which builds a client at import; that
version tolerates an unset key, and no reader of this corpus asks it for an embedding.
"""

ACTOR_RUNTIME = Environment(
    requirements=RUNTIME_REQUIREMENTS,
    files={
        "/opt/java21": Archive(JAVA_ARCHIVE, JAVA_SHA256, "jdk-21.0.9+10-jre"),
        **{
            f"/opt/offline-search/{package}": Archive(
                IMPLEMENTATION_ARCHIVE,
                IMPLEMENTATION_SHA256,
                f"marin-{IMPLEMENTATION_REVISION}/experiments/post_training/task_curation/datasets/{package}",
            )
            for package in ("browsecomp", "openresearcher")
        },
    },
    env={
        "JAVA_HOME": "/opt/java21",
        "JDK_JAVA_OPTIONS": "-Xmx768m",
        "PYTHONPATH": "/opt/offline-search",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "UV_EXTRA_INDEX_URL": CPU_PACKAGE_INDEX,
        "UV_INDEX_STRATEGY": "unsafe-best-match",
    },
    dockerfile=Path(__file__).with_name("RuntimeDockerfile"),
)


def ensure_runtime(runtime: Path) -> Path:
    """A Pyserini venv and a JVM under ``runtime``, reused when an earlier task already built them."""
    python = runtime / "bin" / "python"
    if python.is_file():
        return python
    subprocess.run(["uv", "venv", "--python", "3.12", str(runtime)], check=True)
    env = {**os.environ, "UV_EXTRA_INDEX_URL": CPU_PACKAGE_INDEX, "UV_INDEX_STRATEGY": "unsafe-best-match"}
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name in ("UV_EXTRA_INDEX_URL", "UV_INDEX_STRATEGY"):
        if os.environ.get(name) != ACTOR_RUNTIME.env[name]:
            raise ValueError(f"The hash-lock resolver requires the declared {name}")
    configure_coreweave_s3()
    logging.basicConfig(level=logging.INFO)
    result = run(environment_artifact(ACTOR_RUNTIME, IMAGE_REPOSITORY))[0]
    args.output.write_text(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
