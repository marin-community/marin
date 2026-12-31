# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The toolchain, base pin and Hugging Face login the Praha TikZ repair scripts share.

The package list is the task environment's own Dockerfile (`texlive-latex-base`, `texlive-pictures`,
`texlive-latex-recommended`, `texlive-latex-extra`, `texlive-fonts-recommended`, `poppler-utils`,
plus Pillow), so a grader run here is a grader run in the environment the task declares.
"""

import os
import subprocess

from rigging.secrets import get_secret

PACKAGES = (
    "texlive-latex-base",
    "texlive-pictures",
    "texlive-latex-recommended",
    "texlive-latex-extra",
    "texlive-fonts-recommended",
    "poppler-utils",
)
BASE_REPO = "open-athena/seed155-praha-labs-tikz-qwen4-datikz-422k-repair-2fb25f65"
BASE_REVISION = "141ec3c60d1897a6e76da0218a5eb924821da6fb"


def hugging_face_token() -> str:
    """The write token the hf-write secret ref carries, under either key name."""
    for name in ("HF_RESTRICTED_WRITE_TOKEN", "HF_TOKEN"):
        value = get_secret(name)
        if value:
            os.environ["HF_TOKEN"] = value
            return value
    raise RuntimeError("no Hugging Face token among HF_RESTRICTED_WRITE_TOKEN, HF_TOKEN")


def install_environment() -> dict[str, str]:
    """Install the task environment's toolchain and report the versions it resolved to."""
    subprocess.run(["apt-get", "update", "-qq"], check=True)
    subprocess.run(["apt-get", "install", "-y", "-qq", "--no-install-recommends", *PACKAGES], check=True)
    if subprocess.run(["python3", "-c", "import PIL"], capture_output=True).returncode != 0:
        subprocess.run(
            ["python3", "-m", "pip", "install", "--quiet", "--no-cache-dir", "--break-system-packages", "pillow"],
            check=True,
        )
    return {
        package: (
            subprocess.run(
                ["dpkg-query", "-W", "-f=${Version}", package], capture_output=True, text=True, check=True
            ).stdout
        )
        for package in PACKAGES
    }
