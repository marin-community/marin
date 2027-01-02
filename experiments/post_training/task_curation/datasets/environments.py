# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grader environments shared by the catalog's declarations.

Exact pins carry the versions earlier grader images were validated with; the build compiles them to a
hash lock, so changing a pin here changes the environment's identity and rebuilds it.
"""

from dataclasses import replace
from pathlib import Path

from taskcompendium.importers.evalchemy.scorers.nltk_data import PUNKT_TAB_ENGLISH, PUNKT_TAB_SHA256, PUNKT_TAB_URL

from experiments.post_training.task_curation.environment import Archive, Environment

HERE = Path(__file__).resolve().parent
VERIFYIT_PACKAGE = HERE.parents[3] / "lib/verifyit"

SCIENTIFIC_STACK = (
    # Shared by the vendored scorers (Nemotron Ultra, SkyRL code and SQL, ARC).
    "numpy==2.3.5",
    "pandas==2.2.2",
    "scipy==1.17.0",
)
MATH_SCORERS = (
    # TaskTrove math uses verifyit's symbolic comparator in the grader sandbox.
    "math-verify==0.9.0",
    # The fixed latex2sympy2_extended build the workspace pins (pyproject.toml says why and when to
    # drop it), as a commit archive because the build compiles requirements to a hash lock.
    "latex2sympy2-extended @ https://github.com/XiaoyuanWang111/latex2sympy2_extended/archive/"
    "8178050ae0122dbe8ef711c8e7ee1b724b8e98c4.tar.gz",
    "sympy==1.13.3",
    "antlr4-python3-runtime==4.11.0",
)
CHEMISTRY_SCORERS = (
    # The Nemotron Ultra RDKit scorer canonicalizes molecules.
    "rdkit==2025.9.3",
)
REASONING_GYM_SCORERS = (
    # The Reasoning Gym grader regenerates each entry with the version that produced it.
    "reasoning-gym==0.1.25",
)
STRUCTURED_OUTPUT_SCORERS = (
    # Structured-output, tool-call and instruction-following scorers.
    "jsonschema==4.25.1",
    "pyyaml==6.0.3",
    "xmltodict==0.14.2",
    "openapi-schema-validator==0.6.3",
    "langdetect==1.0.9",
    "nltk==3.9.2",
    "absl-py==2.3.1",
    "immutabledict==4.3.0",
    "verifiable-instructions @ https://github.com/abukharin-nv/verifiable-instructions/archive/f46a5ac87b1400a4f8973039844b6be9b56e3faf.tar.gz",
)
NVARC_SANDBOX_CLIENT = (
    # The vendored NVARC sandbox client (arc/scorers/.../sandbox.py) imports requests.
    "requests==2.33.1",
)
PYTHON_TEST_GRADERS = (
    # Python test graders, and verifyit's own dependencies (verifyit is copied into the environment).
    "pytest==9.1.1",
    "pytest-json-report==1.5.0",
    "hypothesis==6.168.5",
    "tomli-w==1.2.0",
)
STACK_PYTEST_TASKS = (
    # The Stack Overflow Python-test tasks (tasktrove-stack_pytest): their hidden tests import mock, typer,
    # freezegun, fastapi, flask, scikit-learn and others. These are the packages, at the versions, of the
    # agent image those tasks are solved in, so a submission that runs there imports here too. Starlette's
    # TestClient now requires httpx2. Flask keeps the pin the grader image was validated with (the agent
    # image has 3.1.3).
    "aiohttp==3.14.4",
    "beautifulsoup4==4.15.0",
    "botocore==1.43.108",
    "cryptography==50.0.2",
    "dask==2026.8.0",
    "django==6.1.1",
    "faker==40.41.0",
    "fastapi==0.142.2",
    "httpx2==2.13.0",
    "flask==3.1.2",
    "freezegun==1.5.5",
    "importlib-metadata==9.0.1",
    "marshmallow==4.3.1",
    "mock==5.2.0",
    "networkx==3.7",
    "opencv-python-headless==5.0.0.93",
    "pathlib2==2.3.7.post1",
    "redis==8.1.0",
    "responses==0.26.3",
    "scikit-learn==1.9.1",
    "setuptools==84.0.0",
    "sqlalchemy==2.1.3",
    "typer==0.27.2",
    "xarray==2026.9.0",
)

PUNKT_TAB = Archive(PUNKT_TAB_URL, PUNKT_TAB_SHA256, PUNKT_TAB_ENGLISH)
"""The English Punkt sentence tokenizer the instruction-following scorers load through NLTK."""

GRADER_PACKAGES = Environment(
    requirements=(
        *SCIENTIFIC_STACK,
        *MATH_SCORERS,
        *CHEMISTRY_SCORERS,
        *REASONING_GYM_SCORERS,
        *STRUCTURED_OUTPUT_SCORERS,
        *NVARC_SANDBOX_CLIENT,
        *PYTHON_TEST_GRADERS,
        *STACK_PYTEST_TASKS,
    ),
    files={"/srv/nltk_data/tokenizers/punkt_tab/english": PUNKT_TAB},
    env={"NLTK_DATA": "/srv/nltk_data"},
)
"""The packages every grade script in the catalog imports, and the NLTK data they load.

NLTK reads ``NLTK_DATA`` for its data directory. Its default, ``/usr/local/share/nltk_data``, is
read-only inside the worker sandbox, so the data lives under ``/srv`` in both placements.
"""

COMPILER_GRADER_PACKAGES = replace(GRADER_PACKAGES, apt=("build-essential",))
"""The grader packages with a C++ toolchain, for graders that compile submissions."""

LEAN_GRADER_PACKAGES = replace(GRADER_PACKAGES, dockerfile=HERE / "nemotron_ultra/lean.Dockerfile")
"""The grader packages with Lean 4 and Mathlib, for the Nemotron Ultra Lean proof grader."""

LEAN_KERNEL_GRADER_PACKAGES = replace(GRADER_PACKAGES, dockerfile=HERE / "lean/lean.Dockerfile")
"""The grader packages with Lean, Mathlib and Prime Intellect's proof checker, for the Lean proof grader in
``lean/lean_grade.py``, which replays each accepted proof in the kernel."""

CURRICULUM_EASY_TEST_IMPORTS = (
    # TaskTrove curriculum-easy tests need these imports on Linux aarch64 and x86_64.
    "boto3==1.43.108",
    "gensim==4.4.0",  # the whatlies language task (5e030af33c00) imports it
    "pscript==0.8.1",  # the bokeh-like FuncTickFormatter task (02ba41a8ce8a) compares py2js output
    "pyarrow==26.0.1",
    "pytest-asyncio==1.4.0",
    "rasterio==1.5.2",  # the rio_cogeo task (55c14d5b441d)
    "shapely==2.2.0",
    "spacy==3.8.16",  # the medspacy task (cb0200d0d3c2)
    "tensorflow==2.21.0",
    "torch==2.14.1",
    "vcrpy==8.3.0",
)

CURRICULUM_EASY_GRADER_PACKAGES = replace(
    GRADER_PACKAGES,
    # The first PyArrow wheels with the Brotli fix shipped after the shared grader cutoff.
    exclude_newer_package={"pyarrow": "2026-11-04"},
    requirements=(
        *GRADER_PACKAGES.requirements,
        *CURRICULUM_EASY_TEST_IMPORTS,
    ),
)
"""A separate grader lock preserves the environment identity of the other sources."""

# The chip-design and scientific-simulator families are derived from the tool list of the
# hpretl/iic-osic-tools recipe, never from that multi-GB image: each declaration installs only what
# its own graders run and is sized for the disk of one Daytona sandbox
# (PER_SANDBOX_MAXIMUM in lib/shellbox/src/shellbox/backends/daytona/usage_cli.py). The layout image
# is the largest, and its first build must confirm the size before a sandbox relies on it.
CHIP_FRAGMENTS = HERE / "chip_sim"
CHIP_PDK_ROOT = "/opt/pdk"
"""Where the layout family installs the sky130 kit; the declaration's env exports it to the fragment."""

NETLIST_APT = (
    # Netlist simulation and synthesis, plus the SMT and word-level solvers: what both chip families
    # share, so an equivalence check of a placed netlist runs in the image that produced it. Debian
    # trixie, the pinned base image's distribution, has no `yices2` package; Boolector and Z3 cover the
    # SMT engines SBY drives.
    "boolector",
    "build-essential",
    "ca-certificates",
    "curl",
    "git",
    "iverilog",
    "verilator",
    "yosys",
    "z3",
)
CHIP_SYNTHESIS_BUILD_ENVIRONMENT = Environment(
    requirements=(
        # SBY is a Python driver for Yosys' SMT flow and imports click, which no apt package pins.
        "click==8.1.8",
        # Co-simulation graders drive Icarus Verilog and Verilator from Python.
        "cocotb==1.9.2",
    ),
    apt=NETLIST_APT,
    dockerfile=CHIP_FRAGMENTS / "synthesis.Dockerfile",
)
"""Chip-design tiers (a) and (b) build recipe: prove a formal property or an equivalence with SBY over Yosys."""

LAYOUT_APT = (
    # OpenROAD's build, the kit's layout, extraction and LVS steps, and the analog simulator. Debian
    # trixie, the pinned base image's distribution, has no `magic` package and open_pdks requires Magic
    # to generate the sky130 cell views, so the fragment builds Magic from source; these are the
    # libraries that build needs.
    "bison",
    "flex",
    "klayout",
    "libboost-all-dev",
    "libcairo2-dev",
    "libeigen3-dev",
    "libncurses-dev",
    "libreadline-dev",
    "libx11-dev",
    "netgen-lvs",
    "ngspice",
    "swig",
    "tcl-dev",
    "tk-dev",
    "unzip",
    "zlib1g-dev",
)
CHIP_LAYOUT_BUILD_ENVIRONMENT = Environment(
    requirements=SCIENTIFIC_STACK,
    apt=(*NETLIST_APT, *LAYOUT_APT),
    dockerfile=CHIP_FRAGMENTS / "layout.Dockerfile",
    env={"PDK": "sky130hd", "PDK_ROOT": CHIP_PDK_ROOT},
)
"""Chip-design tiers (c) and (d) build recipe: place and route through OpenROAD on the sky130 kit, or
size an analog topology until ngspice meets its simulated specs on the same kit."""

CHIP_SYNTHESIS_IMAGE = (
    "cr.hf.co/open-athena/chip-graders@sha256:" "210bcd5c3a3c1f2e23e6baca1eaf48230727f610c5af2c179e727769cfa277be"
)
"""Digest-pinned private HF image built in-region from the synthesis build recipe (linux/amd64)."""
CHIP_LAYOUT_IMAGE = (
    "cr.hf.co/open-athena/chip-graders@sha256:" "a4716d80a4d36c857c38af0ad9e7051673ebb0b64af9944c4201392aa79ab0b0"
)
"""Digest-pinned private HF image built in-region from the layout build recipe (linux/amd64)."""
CHIP_SYNTHESIS_ENVIRONMENT = Environment(image=CHIP_SYNTHESIS_IMAGE)
"""Chip-design tiers (a) and (b), graded in the pinned private HF image."""
CHIP_LAYOUT_ENVIRONMENT = Environment(image=CHIP_LAYOUT_IMAGE)
"""Chip-design tiers (c) and (d), graded in the pinned private HF image."""

QUANTUM_SCIENTIFIC_STACK = tuple(
    # Cirq 1.4.1 requires NumPy <2.0 and PennyLane 0.39 requires <2.1, so the quantum tier takes
    # the newest NumPy both accept while keeping the shared pandas and SciPy pins.
    "numpy==1.26.4" if requirement.startswith("numpy==") else requirement
    for requirement in SCIENTIFIC_STACK
)
QUANTUM_SIMULATOR_ENVIRONMENT = Environment(
    requirements=(
        *QUANTUM_SCIENTIFIC_STACK,
        # PennyLane 0.39 imports NumpyMimic, which autoray dropped after 0.6.12.
        "autoray==0.6.12",
        # Three circuit front ends, their simulators, and a density-matrix/steady-state stack.
        "cirq==1.4.1",
        "pennylane==0.39.0",
        "qiskit==1.3.1",
        "qiskit-aer==0.15.1",
        "qutip==5.0.4",
    ),
)
"""Scientific-simulator tier (f): grade a submitted circuit by simulating it locally, with no quantum backend."""

PHYSICS_SIMULATOR_ENVIRONMENT = Environment(
    requirements=(
        *SCIENTIFIC_STACK,
        # Rigid-body, molecular-dynamics and electronic-structure simulators, all CPU builds.
        "mujoco==3.2.3",
        "openmm==8.1.1",
        "pyscf==2.6.2",
    ),
)
"""Scientific-simulator tier (g): grade a submitted simulation by re-running it to a target observable on CPU."""

CHIP_SIM_ENVIRONMENTS = {
    "chip-layout": CHIP_LAYOUT_ENVIRONMENT,
    "chip-synthesis": CHIP_SYNTHESIS_ENVIRONMENT,
    "sim-physics": PHYSICS_SIMULATOR_ENVIRONMENT,
    "sim-quantum": QUANTUM_SIMULATOR_ENVIRONMENT,
}
"""Chip-design and scientific-simulator environments keyed by family name."""

BUILDABLE_ENVIRONMENTS = (
    GRADER_PACKAGES,
    COMPILER_GRADER_PACKAGES,
    LEAN_GRADER_PACKAGES,
    LEAN_KERNEL_GRADER_PACKAGES,
    CURRICULUM_EASY_GRADER_PACKAGES,
    CHIP_LAYOUT_BUILD_ENVIRONMENT,
    CHIP_SYNTHESIS_BUILD_ENVIRONMENT,
    PHYSICS_SIMULATOR_ENVIRONMENT,
    QUANTUM_SIMULATOR_ENVIRONMENT,
)
"""Explicit environment registrations for the images build CLI."""
