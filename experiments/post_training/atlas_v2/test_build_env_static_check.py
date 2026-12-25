# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.atlas_v2.stages.build_env import UniqueEnvSpec, static_check_dockerfile


def _env(dockerfile: str) -> UniqueEnvSpec:
    return UniqueEnvSpec(env_digest="test", dockerfile=dockerfile, declared_startup_timeout=3600.0)


def test_static_check_ignores_heredoc_source_lines() -> None:
    dockerfile = (
        "FROM python:3.12-slim@sha256:" + "a" * 64 + "\n"
        "COPY <<'EOF' /tmp/patch.py\n"
        "from cryptography.hazmat.primitives.ciphers import Cipher\n"
        "EOF\n"
        "RUN cat > /tmp/hook.c << 'EOF' && \\\n"
        "    gcc -shared -fPIC -o /tmp/hook.so /tmp/hook.c\n"
        "from __future__ import annotations\n"
        "EOF\n"
    )

    assert static_check_dockerfile(_env(dockerfile)) is None


def test_static_check_still_rejects_unpinned_base_image() -> None:
    dockerfile = "FROM python\nCOPY <<'EOF' /tmp/patch.py\nfrom pathlib import Path\nEOF\n"

    assert static_check_dockerfile(_env(dockerfile)) == (
        "unpinned base image 'python' (must pin tag or @sha256 digest)"
    )
