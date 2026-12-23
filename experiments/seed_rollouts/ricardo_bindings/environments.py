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
from pathlib import Path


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

# Exact environment sources recovered from Ricardo's public synthesis code
# (rdolmedo/synth-data@d1498ae96e77276766eb06f653e2a4a7b3d4d9ef,
#  rdolmedo/aai-open@31f8d8475fda8559be711f5179efbbb3e3b3acb6).  Images named ``local/*`` were
# harbor_ns shared bases on his cluster (squashfs under /data/aai/tbench/harbor_ns/bases), not
# published registries; the recipes below are the public Dockerfiles they were built from.
ENV_SOURCE_DIR = Path(__file__).resolve().parent / "env_sources"
SYNTH_DATA_COMMIT = "d1498ae96e77276766eb06f653e2a4a7b3d4d9ef"
AAI_OPEN_COMMIT = "31f8d8475fda8559be711f5179efbbb3e3b3acb6"


def _source_text(name: str) -> str:
    return (ENV_SOURCE_DIR / name).read_text()


def tasksynth_base_dockerfile() -> str:
    return _source_text("tasksynth-base.Dockerfile")


def tasksynth_sci_dockerfile() -> str:
    base = tasksynth_base_dockerfile().rstrip("\n")
    extra = _source_text("tasksynth-sci.Dockerfile")
    lines = [line for line in extra.splitlines() if not line.startswith("FROM ")]
    return base + "\n\n# tasksynth-sci:1 layer from m5/tbsci_lite/base_image/Dockerfile\n" + "\n".join(lines) + "\n"


def deepswe_base_dockerfile() -> str:
    return _source_text("deepswe-base.Dockerfile")


def paperbench_base_dockerfile() -> str:
    import base64
    script = _source_text("paperbench-limits.sh").encode()
    encoded = base64.b64encode(script).decode()
    recipe = _source_text("paperbench-base.Dockerfile")
    placeholder = "COPY limits.sh /etc/paperbench/limits.sh"
    replacement = f"RUN echo {encoded} | base64 -d > /etc/paperbench/limits.sh && chmod 644 /etc/paperbench/limits.sh"
    if placeholder not in recipe:
        raise ValueError("paperbench base recipe does not copy limits.sh")
    return recipe.replace(placeholder, replacement)


def gdpval_sandbox_dockerfile() -> str:
    import base64
    apt = base64.b64encode(_source_text("gdpval-aa-apt-packages.txt").encode()).decode()
    pip = base64.b64encode(_source_text("gdpval-aa-pip-packages.txt").encode()).decode()
    return f"""FROM debian:trixie
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 LC_ALL=C.UTF-8 TZ=Etc/UTC
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/ms-playwright
ENV MPLBACKEND=Agg
RUN mkdir -p /opt/gdpval
RUN echo {apt} | base64 -d > /opt/gdpval/aa_apt_packages.txt
RUN echo {pip} | base64 -d > /opt/gdpval/aa_pip_packages.txt
RUN chmod 1777 /tmp && echo 'APT::Sandbox::User "root";' > /etc/apt/apt.conf.d/99-fakeroot-build \
    && apt-get update \
    && cut -d= -f1 /opt/gdpval/aa_apt_packages.txt > /opt/gdpval/apt_names.txt \
    && (xargs -a /opt/gdpval/apt_names.txt apt-get install -y --no-install-recommends || true) \
    && apt-get install -y --no-install-recommends python3-venv python3-pip python3-dev ca-certificates || true \
    && python3 -m venv --system-site-packages /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir -U 'pip<26' \
    && (/opt/venv/bin/pip install --no-cache-dir -r /opt/gdpval/aa_pip_packages.txt || true) \
    && PLAYWRIGHT_BROWSERS_PATH=/opt/ms-playwright /opt/venv/bin/python -m playwright install chromium || true \
    && (id user >/dev/null 2>&1 || useradd -m -u 1000 -s /bin/bash user || true) \
    && mkdir -p /home/user && chmod 1777 /home/user \
    && apt-get clean && rm -rf /var/lib/apt/lists/* /etc/apt/apt.conf.d/99-fakeroot-build
ENV PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ENV HOME=/home/user
RUN mkdir -p /home/user/outputs
WORKDIR /home/user
"""


EXPECTED_ENVIRONMENTS: dict[str, dict[str, str]] = {
    "tasksynth-base": {
        "image": "local/tasksynth-base:2",
        "source": f"rdolmedo/synth-data@{SYNTH_DATA_COMMIT}:task_synthesis/base_image/Dockerfile (built from ubuntu:24.04)",
        "workspace": "/app",
        "setup": "per-task Harbor thin layer: environment/Dockerfile FROM local/tasksynth-base:2; COPY files/ /; COPY tasksynth/ /tasksynth-meta/; RUN setup.sh (build-time apt/pip as declared); optional /etc/tasksynth/services.sh started by tasksynth-entrypoint; WORKDIR /app",
        "task_package_source": "private harbor_ns task bundle: /data/aai/tbench/tasksynth/rounds/<round>/tasks/<task>/environment/{Dockerfile,files/,tasksynth/setup.sh,services.sh} or streams/<name>/chunks/NNNN.tar; not published in synth-data, aai-open-sft-v0 or deepseek-synthetic",
        "hardware": "2 CPU, 8192 MB RAM, 10240 MB disk, gpus=0, network_mode=no-network",
    },
    "tasksynth-sci": {
        "image": "local/tasksynth-sci:1",
        "source": f"rdolmedo/synth-data@{SYNTH_DATA_COMMIT}:m5/tbsci_lite/base_image/Dockerfile (FROM local/tasksynth-base:2, flattened in environments.py)",
        "workspace": "/app (data/, docs/, spec/, tools/, output/ as per task)",
        "setup": "same Harbor thin-layer recipe as tasksynth-base; per-task apt/pip and files/setup/services; base adds gfortran/OpenBLAS/LAPACK/HDF5/NetCDF/R/ngspice/gnuplot/graphviz and science pip stack",
        "task_package_source": "private harbor_ns task bundle: /data/aai/m5/tbsci_lite/rounds/<round>/tasks/<task_id>/environment/{Dockerfile,files/,tasksynth/setup.sh}; generator scripts and real-data Zenodo cache under /data/aai/m5/tbsci_lite/{rounds,production} and /data/aai/m5/shared/scidata; not published",
        "hardware": "2 CPU, 8192 MB RAM, 20480 MB disk, gpus=0, network_mode=no-network",
    },
    "deepswe-base": {
        "image": "local/deepswe-base:1 (+ per-repo local/dswenv-<repo>:<sha12>)",
        "source": f"rdolmedo/synth-data@{SYNTH_DATA_COMMIT}:task_synthesis/deepswe/base_image/Dockerfile; repo Dockerfile built by task_synthesis/deepswe/survey.py",
        "workspace": "/app = public repository checked out at pinned commit, dependencies installed, clean git status; task Dockerfile FROM local/dswenv-<repo>:<sha12> + WORKDIR /app",
        "setup": "survey repo layer: FROM local/deepswe-base:1; git fetch --depth 1 origin <pinned sha> + checkout in /app; install language deps with network at build time; published local/dswenv-<repo>:<sha12> squashfs; task layer adds no files",
        "task_package_source": "repo survey: /data/aai/deepswe-synth/survey/<round>/work/<repo>/env/Dockerfile; task: /data/aai/deepswe-synth/author/{r2,p1}/tasks/<task_id>/environment/Dockerfile; not published; repo and pinned commit are public (trace first calls show git log/status at /app)",
        "hardware": "2 CPU, 8192 MB RAM, 20480 MB disk, gpus=0, network_mode=no-network",
    },
    "swebench-pro": {
        "image": "local/dswenv-<repo>:<sha12> (DeepSWE survey shared base)",
        "source": f"rdolmedo/synth-data@{SYNTH_DATA_COMMIT}:task_synthesis/swebenchpro/author.py DOCKERFILE/PREPARE_SH",
        "workspace": "/app = public repository at the merged PR's parent commit, single 'Initial commit' with history stripped and later-code caches purged",
        "setup": "Dockerfile FROM {env_ref}\nWORKDIR /app\nCOPY prepare.sh /tmp/sbp-prepare.sh\nRUN bash /tmp/sbp-prepare.sh <parent> <language>; prepare.sh fetches parent commit from origin, resets tree, purges Go/pip/npm/uv/Bazel/Nx caches and builds deps; task repo/public PR public",
        "task_package_source": "private harbor_ns task bundle: /data/aai/swebenchpro-synth/rounds/<round>/tasks/<task_id>/environment/{Dockerfile,prepare.sh}; task_id org__repo-PR gives public parent commit via GitHub; not published",
        "hardware": "2 CPU, 8192 MB RAM, 20480 MB disk, gpus=0, network_mode=no-network",
    },
    "swesci-env": {
        "image": "local/swescienv-<repo>:<sha12>",
        "source": f"rdolmedo/synth-data@{SYNTH_DATA_COMMIT}:task_synthesis/swesci/survey.py + task_synthesis/swesci/author.py; built FROM local/deepswe-base:1",
        "workspace": "/app/source = public repository at the historical snapshot commit, editable-installed; task layer copies /app/reproduce.py, /app/fixtures/ (or data/), /app/notes/method.md (or other method material), optional /app/reproduction.md, then removes /app/source/.git and makes one baseline git commit",
        "setup": "survey Dockerfile FROM local/deepswe-base:1; git fetch/checkout snapshot into /app/source; editable install + deps/caches offline; task Dockerfile FROM local/swescienv-<repo>:<sha12>; COPY workspace/ /app/; strip source/.git; git init/commit baseline",
        "task_package_source": "private harbor_ns task bundle: /data/aai/swebench-science/author/<round>/tasks/<task_id>/environment/{Dockerfile,workspace/}; survey /data/aai/swebench-science/survey/<round>/work/<repo>/env/Dockerfile; not published; public repo@commit plus trace-visible reproduce.py/notes/fixtures",
        "hardware": "2 CPU, 8192 MB RAM, 20480 MB disk, gpus=0, network_mode=no-network",
    },
    "paperbench-base": {
        "image": "local/paperbench-base:3",
        "source": f"rdolmedo/synth-data@{SYNTH_DATA_COMMIT}:task_synthesis/paperbench/base_image/Dockerfile + limits.sh",
        "workspace": "/home/paper/{paper.md,paper.pdf,addendum.md,blacklist.txt}; /home/submission; WORKDIR /home",
        "setup": "every task FROM local/paperbench-base:3; COPY paper/ /home/paper/; BASH_ENV=/etc/paperbench/limits.sh caps agent bash at 300 CPU-seconds; Ubuntu 24.04 + CPU torch/torchvision/torchaudio + ML stack; 2 CPU, 8192 MB, 20480 MB, gpus=0, no-network",
        "task_package_source": f"private task bundle built by task_synthesis/paperbench/build_tasks.py; source papers public arXiv (task_id pb-YYMM_NNNNN), paper.md/addendum.md appear in trace; paper.pdf fetchable from arXiv; task bundle under /data/aai/paperbench-synth/.../tasks/<name>/environment; not published",
        "hardware": "2 CPU, 8192 MB RAM, 20480 MB disk, gpus=0, network_mode=no-network, 300 CPU-s per command",
    },
    "gdpval-sandbox": {
        "image": "aa-evals.local/gdpval-sandbox:v1-790795227164 (SIF sha256 79079522716486d27779ba4cef117859a999f661f702c08513dfce27fabb8d07)",
        "source": f"rdolmedo/aai-open@{AAI_OPEN_COMMIT}:aa_evals/gdpval/sandbox/gdpval.def + aa_apt_packages.txt (762 pins) + aa_pip_packages.txt (419 pins)",
        "workspace": "/home/user (cwd), inputs staged at /home/user/<name>, empty /home/user/outputs; offline",
        "setup": "shared GDPval sandbox for every task: Debian trixie, Python 3.13 venv /opt/venv, 762 apt + 419 pip pins, Chromium/Playwright, LibreOffice/PyMuPDF; task inputs come from private Harbor bundle (m5/gdpval/stage.py: inputs.tar generated by _make_inputs.py, real-lane docs from m5-gdppdf docpool); 2 CPU, 16384 MB, 20480 MB, gpus=0, no-network",
        "task_package_source": "private harbor_ns bundle: /data/aai/m5/gdpval/production/{p0,p1}/batches/bNNN/bundle.tar tasks/<pid>/environment + inputs.tar; generation scripts/real docs not published; zero-input tasks need only the shared sandbox",
        "hardware": "2 CPU, 16384 MB RAM, 20480 MB disk, gpus=0, network_mode=no-network",
    },
}
