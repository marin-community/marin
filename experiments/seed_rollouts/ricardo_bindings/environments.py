# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Minimal image groups for Ricardo Stage 3's held rows and their Daytona environment documents.

The corpus is synthetic teacher traces: terminal/software/data tasks run in a Python science
image, GDPval deliverables in an office image, PaperBench Code-Dev reproductions in a CPU ML
image, and JavaScript repositories in a Node image. A repository task adds the pinned checkout
to its row's Dockerfile. Every group is a declarative Dockerfile the standard Shellbox Daytona
backend builds in-region; no image is published with personal credentials.
"""

from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class RicardoBlueprint:
    key: str
    image: str
    dockerfile: str
    check: str
    note: str

    def document(self, *, files: dict[str, str] | None = None, working_directory: str | None = None) -> dict:
        document: dict = {"type": "dockerfile", "image": self.image, "dockerfile": self.dockerfile}
        if working_directory:
            document["working_directory"] = working_directory
        return document


SCIENCE_PACKAGES = (
    "numpy scipy pandas matplotlib scikit-learn statsmodels sympy h5py xarray netCDF4 pyyaml "
    "astropy biopython rdkit ase cvxpy ortools numba openpyxl python-docx python-pptx pypdf pillow "
    "tabulate requests beautifulsoup4 lxml plotly polars pyarrow tqdm networkx seaborn pytest "
    "jinja2 pydantic"
)

RICARDO_BLUEPRINTS: dict[str, RicardoBlueprint] = {
    "ricardo-science": RicardoBlueprint(
        key="ricardo-science",
        image="python:3.12-slim",
        dockerfile=(
            "FROM python:3.12-slim\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends "
            "build-essential gcc g++ gfortran make cmake patch git curl ca-certificates xz-utils "
            "unzip zip poppler-utils sqlite3 libgl1 libglib2.0-0 libxrender1 libxext6 libsm6 "
            "libfontconfig1 && rm -rf /var/lib/apt/lists/*\n"
            f"RUN pip install --no-cache-dir {SCIENCE_PACKAGES}\n"
            "WORKDIR /app\n"
        ),
        check=(
            "python3 -c 'import numpy, scipy, pandas, sklearn, statsmodels, sympy, h5py, xarray, "
            "netCDF4, yaml, astropy, Bio, rdkit, ase, cvxpy, ortools, numba, openpyxl, docx, pptx, "
            "pypdf, PIL, matplotlib, polars, pyarrow; print(\"science-ok\")' "
            "&& gcc --version | head -1 && gfortran --version | head -1 && git --version"
        ),
        note="tasksynth-sci equivalent for Python/data/compiled terminal tasks and SFT repo checkouts",
    ),
    "ricardo-ml": RicardoBlueprint(
        key="ricardo-ml",
        image="python:3.12-slim",
        dockerfile=(
            "FROM python:3.12-slim\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends "
            "build-essential gcc g++ git curl ca-certificates poppler-utils "
            "&& rm -rf /var/lib/apt/lists/*\n"
            "RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu\n"
            "RUN pip install --no-cache-dir numpy scipy pandas matplotlib scikit-learn pillow pyyaml "
            "tqdm timm einops sentencepiece scikit-image opencv-python-headless\n"
            "WORKDIR /workspace\n"
        ),
        check=(
            "python3 -c 'import torch, torchvision, timm, numpy, scipy, pandas, PIL, sklearn, cv2; "
            "print(torch.__version__, timm.__version__)'"
        ),
        note="CPU-only ML stack for PaperBench Code-Dev reproductions (no GPU training)",
    ),
    "ricardo-office": RicardoBlueprint(
        key="ricardo-office",
        image="python:3.12-slim",
        dockerfile=(
            "FROM python:3.12-slim\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends "
            "libreoffice-writer libreoffice-calc libreoffice-impress poppler-utils pandoc ghostscript "
            "imagemagick fonts-dejavu-core && rm -rf /var/lib/apt/lists/*\n"
            "RUN pip install --no-cache-dir openpyxl python-pptx python-docx pypdf pdfplumber reportlab "
            "matplotlib pandas numpy scipy pillow textstat simpy polars\n"
            "WORKDIR /home/user\n"
        ),
        check=(
            "python3 -c 'import openpyxl, pptx, docx, pypdf, pdfplumber, reportlab, matplotlib, pandas, "
            "numpy, scipy, PIL, textstat, simpy; print(\"office-ok\")' && libreoffice --version && pandoc --version | head -1"
        ),
        note="GDPval office deliverables: Writer/Calc/Impress, PDF, docx/pptx/xlsx tooling",
    ),
    "ricardo-node": RicardoBlueprint(
        key="ricardo-node",
        image="node:20-slim",
        dockerfile=(
            "FROM node:20-slim\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip "
            "build-essential git curl ca-certificates && rm -rf /var/lib/apt/lists/*\n"
            "RUN npm install --no-audit --no-fund -g pnpm@10 typescript tsx\n"
            "WORKDIR /app\n"
        ),
        check="node --version && npm --version && pnpm --version && python3 --version && git --version",
        note="JavaScript/TypeScript runtime and package manager for node repository tasks",
    ),
}

# Existing seed env-blueprint Dockerfile for LaTeX; reused without rebuilding a new recipe.
LATEX_DOCKERFILE = (
    "FROM python:3.12-slim\n"
    "RUN apt-get update && apt-get install -y --no-install-recommends texlive-latex-base "
    "texlive-pictures texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended poppler-utils "
    "&& rm -rf /var/lib/apt/lists/*\n"
    "RUN pip install --no-cache-dir pillow\n"
    "WORKDIR /workspace\n"
)


def base_dockerfile(key: str) -> str:
    if key == "latex":
        return LATEX_DOCKERFILE
    if key in RICARDO_BLUEPRINTS:
        return RICARDO_BLUEPRINTS[key].dockerfile
    if key == "python-math":
        return "FROM python:3.12-slim\nRUN pip install --no-cache-dir sympy numpy scipy mpmath\nWORKDIR /workspace\n"
    if key == "rdkit":
        return "FROM python:3.12-slim\nRUN pip install --no-cache-dir rdkit\nWORKDIR /workspace\n"
    if key == "python-plain":
        return "FROM python:3.12-slim\nWORKDIR /app\n"
    raise KeyError(f"unknown Ricardo environment group {key!r}")


def environment_document(group: str, *, repo: str | None = None, commit: str | None = None, repo_dir: str = "/app") -> dict:
    """A pool ENVIRONMENT JSON object for one group (and optional pinned repository checkout)."""
    if group == "gpu":
        raise ValueError("GPU rows are AGENTIC-NEEDS-ASSET and carry no sandbox environment")
    if repo:
        if not commit:
            raise ValueError(f"{repo} needs a pinned commit")
        base = base_dockerfile(group if group in ("ricardo-science", "ricardo-node") else "ricardo-science")
        clone = (
            f"RUN git init -q {repo_dir} && cd {repo_dir} "
            f"&& git remote add origin https://github.com/{repo}.git "
            f"&& git fetch -q --depth 1 origin {commit} && git checkout -q FETCH_HEAD "
            "&& git status --short\n"
        )
        working = "/app" if repo_dir == "/app" else repo_dir
        return {
            "type": "dockerfile",
            "image": "python:3.12-slim" if group != "ricardo-node" else "node:20-slim",
            "dockerfile": base + clone,
            "working_directory": working,
        }
    if group == "latex":
        return {"type": "dockerfile", "image": "python:3.12-slim", "dockerfile": LATEX_DOCKERFILE}
    if group in RICARDO_BLUEPRINTS:
        blueprint = RICARDO_BLUEPRINTS[group]
        return {"type": "dockerfile", "image": blueprint.image, "dockerfile": blueprint.dockerfile}
    # existing small blueprints
    return {"type": "dockerfile", "image": "python:3.12-slim", "dockerfile": base_dockerfile(group)}


def environment_json(group: str, **kwargs) -> str:
    return json.dumps(environment_document(group, **kwargs), sort_keys=True)
