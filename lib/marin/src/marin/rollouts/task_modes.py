# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Chat-versus-agentic classification of a seed-pool task, decided per task rather than per source.

The seed-task manifest used to carry one ``agentic`` flag per source, so every row of a source ran the
same way. That is wrong in both directions. A mixed source (Ricardo Stage 3 carries SWE-Bench Pro,
Terminal-Bench, TB-Science, DeepSWE, PaperBench and critpt rows) has splits that only make sense with
tools, a sandbox and several turns, and a source marked agentic can still be plain single-turn generation
when its tools are fictional.

The rule (binding, user 2026-12-23): a task is agentic when we have, or could cheaply create, an
environment that lets the model run, compile, render or check its own work. Only tasks whose deliverable
is prose, knowledge or a judgement with nothing to execute stay chat.

Each source therefore carries a decision: the mode, the evidence, and the environment its rows bind to.
:attr:`ModeBasis.BLUEPRINT_READY` runs today, either because the pool row carries its own runnable
``ENVIRONMENT`` or because the blueprint is a build the fleet already runs. :attr:`ModeBasis.BLUEPRINT_PROPOSED`
names the environment to build; those rows are held, never rolled out as a single chat call.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

MODE_COLUMN = "MODE"
MODE_BASIS_COLUMN = "MODE_BASIS"

RICARDO_SOURCE = "Ricardo Stage 3"
RICARDO_BENCHMARK_COLUMN = "BENCHMARK"


class TaskMode(StrEnum):
    """How a task is rolled out."""

    CHAT = "chat"
    AGENTIC = "agentic"


class ModeBasis(StrEnum):
    """What the mode rests on."""

    ROW_ENVIRONMENT = "row_environment"
    SPECIAL_RUNNER = "special_runner"
    HOSTED_ENVIRONMENT = "hosted_environment"
    BLUEPRINT_READY = "blueprint_ready"
    BLUEPRINT_PROPOSED = "blueprint_proposed"
    NO_EXECUTOR = "no_executor"


@dataclass(frozen=True)
class EnvironmentBlueprint:
    """A sandbox build a pool row can carry as its own ``ENVIRONMENT`` spec."""

    key: str
    image: str
    dockerfile: str
    proven: bool
    note: str


@dataclass(frozen=True)
class ModeDecision:
    """One task's mode, with the environment it binds to."""

    mode: TaskMode
    basis: ModeBasis
    note: str
    blueprint: str | None = None
    hosted: str | None = None


BLUEPRINTS: Mapping[str, EnvironmentBlueprint] = {
    "python-math": EnvironmentBlueprint(
        key="python-math",
        image="python:3.12-slim",
        dockerfile=(
            "FROM python:3.12-slim\n" "RUN pip install --no-cache-dir sympy numpy scipy mpmath\n" "WORKDIR /workspace\n"
        ),
        proven=True,
        note="the exact build math_tir already runs on Daytona",
    ),
    "python-plain": EnvironmentBlueprint(
        key="python-plain",
        image="python:3.12-slim",
        dockerfile="FROM python:3.12-slim\nWORKDIR /app\n",
        proven=True,
        note="bare python image already in use by the tool-use and ds-1000 sources",
    ),
    "latex": EnvironmentBlueprint(
        key="latex",
        image="python:3.12-slim",
        dockerfile=(
            "FROM python:3.12-slim\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends texlive-latex-base "
            "texlive-pictures texlive-latex-recommended texlive-fonts-recommended "
            "&& rm -rf /var/lib/apt/lists/*\n"
            "WORKDIR /workspace\n"
        ),
        proven=False,
        note="pdflatex so a TikZ or notation answer compiles and the log is readable",
    ),
    "python-svg": EnvironmentBlueprint(
        key="python-svg",
        image="python:3.12-slim",
        dockerfile=(
            "FROM python:3.12-slim\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends librsvg2-bin "
            "&& rm -rf /var/lib/apt/lists/*\n"
            "RUN pip install --no-cache-dir svgpathtools numpy lxml\n"
            "WORKDIR /workspace\n"
        ),
        proven=False,
        note="parse and rasterize SVG so the model can measure or render its own drawing",
    ),
    "python-cad": EnvironmentBlueprint(
        key="python-cad",
        image="python:3.12-slim",
        dockerfile=(
            "FROM python:3.12-slim\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 "
            "libxrender1 libxext6 libsm6 libfontconfig1 && rm -rf /var/lib/apt/lists/*\n"
            "RUN pip install --no-cache-dir cadquery\n"
            "WORKDIR /workspace\n"
        ),
        proven=False,
        note="CadQuery import plus an export the model can measure; the grader already execs the script",
    ),
    "verilog": EnvironmentBlueprint(
        key="verilog",
        image="python:3.12-slim",
        dockerfile=(
            "FROM python:3.12-slim\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends iverilog verilator "
            "&& rm -rf /var/lib/apt/lists/*\n"
            "WORKDIR /workspace\n"
        ),
        proven=False,
        note="iverilog simulation and verilator lint, the two tools the partner grader runs",
    ),
    "rdkit": EnvironmentBlueprint(
        key="rdkit",
        image="python:3.12-slim",
        dockerfile="FROM python:3.12-slim\nRUN pip install --no-cache-dir rdkit\nWORKDIR /workspace\n",
        proven=False,
        note="RDKit canonicalizes a candidate SMILES so the model can check its own answer",
    ),
    "matplotlib": EnvironmentBlueprint(
        key="matplotlib",
        image="python:3.12-slim",
        dockerfile="FROM python:3.12-slim\nRUN pip install --no-cache-dir matplotlib pandas numpy\nWORKDIR /workspace\n",
        proven=False,
        note="render the requested chart and compare it with the reference",
    ),
    "lean-mathlib": EnvironmentBlueprint(
        key="lean-mathlib",
        image="ubuntu:24.04",
        dockerfile=(
            "FROM ubuntu:24.04\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends curl git ca-certificates "
            "&& rm -rf /var/lib/apt/lists/*\n"
            "RUN curl -sSfL https://github.com/leanprover/elan/releases/download/v4.2.4/"
            "elan-x86_64-unknown-linux-gnu.tar.gz | tar xz -C /usr/local/bin\n"
            "RUN elan toolchain install leanprover/lean4:v4.34.1 && elan default leanprover/lean4:v4.34.1\n"
            "WORKDIR /workspace\n"
        ),
        proven=False,
        note="Lean 4.34.1 plus a per-task Mathlib cache; the eval grader pins the same toolchain",
    ),
    "office": EnvironmentBlueprint(
        key="office",
        image="python:3.12-slim",
        dockerfile=(
            "FROM python:3.12-slim\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends libreoffice-calc libreoffice-impress"
            " poppler-utils && rm -rf /var/lib/apt/lists/*\n"
            "RUN pip install --no-cache-dir openpyxl python-pptx python-docx pypdf matplotlib pandas\n"
            "WORKDIR /workspace\n"
        ),
        proven=False,
        note="build and inspect the deliverable file (xlsx/pptx/docx) the way the rubric reads it",
    ),
    "threejs": EnvironmentBlueprint(
        key="threejs",
        image="node:20-slim",
        dockerfile=(
            "FROM node:20-slim\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends chromium "
            "&& rm -rf /var/lib/apt/lists/*\n"
            "RUN npm install --no-audit --no-fund three@0.160.0 puppeteer-core@23.11.1\n"
            "WORKDIR /workspace\n"
        ),
        proven=False,
        note="headless Chromium with three.js so a scene renders and a screenshot can be checked",
    ),
}


def _agentic_row() -> ModeDecision:
    return ModeDecision(TaskMode.AGENTIC, ModeBasis.ROW_ENVIRONMENT, "the pool row carries its own runnable environment")


def _agentic(basis: ModeBasis, note: str, *, blueprint: str | None = None, hosted: str | None = None) -> ModeDecision:
    return ModeDecision(TaskMode.AGENTIC, basis, note, blueprint=blueprint, hosted=hosted)


def _chat(note: str) -> ModeDecision:
    return ModeDecision(TaskMode.CHAT, ModeBasis.NO_EXECUTOR, note)


# One entry per source in the v4 pool. This table is the single authority: the pool builder writes the
# mode into the pool rows and the shard manifest from here, and the driver refuses a shard whose rows
# disagree with it.
SOURCE_MODES: Mapping[str, ModeDecision] = {
    "AI-Institute-BSC/SystemVerilog-RL-12k": _agentic(
        ModeBasis.BLUEPRINT_PROPOSED,
        "the model writes a self-checking testbench and has to simulate it",
        blueprint="verilog",
    ),
    "Alibaba-NLP/Open-DeepResearch": _agentic(
        ModeBasis.SPECIAL_RUNNER, "live web research through the search runner", hosted="odr-live-search"
    ),
    "ByteDance-Seed/BeyondAIME (fuzzed)": _agentic(
        ModeBasis.BLUEPRINT_READY, "competition math whose answers a sympy check confirms", blueprint="python-math"
    ),
    "ByteDance-Seed/DiscoX (fuzzed)": _chat("translation of financial prose; nothing to execute"),
    "CLI-Gym": _agentic_row(),
    "Calibforge": _agentic_row(),
    "EnvCommons/ADME": _chat("molecular property prediction against an experimental label; no program checks it"),
    "EnvCommons/BioActive": _chat("bioactivity label prediction; no program checks it"),
    "EnvCommons/EnigmaDecrypt": _agentic_row(),
    "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k": _agentic_row(),
    "FineEnvs/geoguesser-tasks": _agentic_row(),
    "Goedel v3": _agentic(
        ModeBasis.BLUEPRINT_PROPOSED,
        "Lean 4 proof with a shell tool; the kernel is the oracle",
        blueprint="lean-mathlib",
    ),
    "GoedelLM:RL_dataset_V2/lean4_completion": _agentic(
        ModeBasis.BLUEPRINT_PROPOSED, "Lean 4 proof completion checked by the kernel", blueprint="lean-mathlib"
    ),
    "GoedelLM:RL_dataset_V2/lean4_revision": _agentic(
        ModeBasis.BLUEPRINT_PROPOSED, "Lean 4 proof revision checked by the kernel", blueprint="lean-mathlib"
    ),
    "LiteFold/RetroEnv-Curated": _agentic_row(),
    "MBZUAI/medix-rl-data": _chat("medical image question answering; no executor"),
    "Nemotron:Nemotron-Cascade-2-RL-data/IF-RL": _chat("instruction following judged on the text alone"),
    "OpenMed/Medical-Reasoning-SFT-Qwen3-Next-80B": _chat("medical knowledge answers judged on the text alone"),
    "OpenSWE-OSS": _agentic_row(),
    "OpenStellarTeam/Chinese-SimpleQA (fuzzed)": _chat("factual question answering; no executor"),
    "Praha-Labs/tikz-qwen4-datikz-422k": _agentic(
        ModeBasis.BLUEPRINT_PROPOSED, "a TikZ answer has to compile and render", blueprint="latex"
    ),
    "ProgramGym/programgym-1648": _agentic_row(),
    RICARDO_SOURCE: _agentic(
        ModeBasis.HOSTED_ENVIRONMENT, "mixed source: one mode per benchmark split, see RICARDO_SPLIT_MODES"
    ),
    "SWE-Rebench v2.1": _agentic_row(),
    "Spreadsheet-RL/Spreadsheet-RL": _agentic_row(),
    "TIGER-Lab/WebInstruct-verified": _agentic(
        ModeBasis.BLUEPRINT_READY,
        "STEM instruction set whose answers a python and sympy check confirms",
        blueprint="python-math",
    ),
    "TaskTrove:laion__nemotron-gym-arc-agi-python-inductive-v2": _agentic_row(),
    "TaskTrove:laion__nemotron-gym-instruction-following-citation-v2": _agentic(
        ModeBasis.BLUEPRINT_READY,
        "its own prompt runs in a shell sandbox and the verifier reads /app/answer.txt",
        blueprint="python-plain",
    ),
    "TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2": _agentic(
        ModeBasis.BLUEPRINT_READY,
        "its own prompt runs in a shell sandbox and the verifier reads /app/answer.txt",
        blueprint="python-plain",
    ),
    "TaskTrove:laion__toolscale-v4": _agentic_row(),
    "WebUniverse-NSL/WebUniverse-Env (fuzzed)": _agentic_row(),
    "Zhanli-Li/DataWorld-Train-2k-part1": _agentic_row(),
    "abachaa/MEDEC (fuzzed)": _chat("medical error detection judged on the text alone"),
    "ai-and/termgrade-environments": _agentic_row(),
    "alea-institute/alea-web-svg": _agentic(
        ModeBasis.BLUEPRINT_PROPOSED,
        "geometry questions over an SVG the model can parse and measure",
        blueprint="python-svg",
    ),
    "artillerywu/DeepResearch-9K": _agentic_row(),
    "baidu-frontier-research/OfficeRL-500": _agentic_row(),
    "birdsql/six-gym-pg-1.5": _agentic_row(),
    "birdsql/six-gym-sqlite": _agentic_row(),
    "ccore/ThreeJS-3D-Scenes-v2": _agentic(
        ModeBasis.BLUEPRINT_PROPOSED,
        "the scene only counts once it renders; needs headless Chromium",
        blueprint="threejs",
    ),
    "crawlshark/text-to-svg": _agentic(
        ModeBasis.BLUEPRINT_PROPOSED, "the drawing only counts once it rasterizes", blueprint="python-svg"
    ),
    "cyberagent/AdTEC (fuzzed)": _chat("ad copy writing judged by a rubric"),
    "datajuicer/VeriSciQA": _chat("figure question answering; no executor"),
    "dattasid/draftforge-cad-engineering-drawings": _agentic(
        ModeBasis.BLUEPRINT_PROPOSED,
        "CadQuery script whose geometry the model builds and measures",
        blueprint="python-cad",
    ),
    "extreme1228/ScaleCUA": _agentic_row(),
    "facebook/AdvancedIF (fuzzed)": _chat("instruction following judged by a rubric"),
    "harness-hub/UltraCyber": _agentic_row(),
    "harness-hub/automation-adapter-envs": _agentic_row(),
    "kyhe/spec-first-geometry-tikz": _agentic(
        ModeBasis.BLUEPRINT_PROPOSED, "olympiad geometry compiled to TikZ and checked", blueprint="latex"
    ),
    "marcusm117:ProofNet-Verified (fuzzed)": _agentic(
        ModeBasis.BLUEPRINT_PROPOSED, "Lean 4 proof checked by the kernel", blueprint="lean-mathlib"
    ),
    "math_tir": _agentic_row(),
    "nvidia/Nemotron-Math-Proofs-v3-RL": _chat("informal proofs judged by an LLM; no prover accepts them"),
    "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1": _chat(
        "single-turn tool-call generation against fictional tools; the row image is bare python"
    ),
    "nvidia/Nemotron-RL-Agentic-Finance-v1": _agentic_row(),
    "nvidia/Nemotron-RL-Finance-Tool-Calling-v1": _agentic_row(),
    "nvidia/Nemotron-RL-Instruction-Following-Structured-Outputs-v2": _chat(
        "restructure text to a schema; a validator adds nothing the model cannot re-read"
    ),
    "nvidia/Nemotron-RL-SysBench-v1": _agentic(
        ModeBasis.SPECIAL_RUNNER, "needs the NeMo Gym SysBench server", hosted="sysbench-default"
    ),
    "nvidia/Nemotron-RL-litmus-bench-v0.3": _agentic_row(),
    "nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1": _chat("document-grounded answers judged on the text"),
    "nvidia/When2Call": _chat("a call-or-not decision on fictional tools; nothing runs"),
    "piyushgupta53/english-to-latex-notation-sft": _agentic(
        ModeBasis.BLUEPRINT_PROPOSED,
        "the expression compiles, so a LaTeX error is visible to the model",
        blueprint="latex",
    ),
    "project-numina/Kimina-Prover-Promptset": _agentic(
        ModeBasis.BLUEPRINT_PROPOSED, "Lean 4 proof checked by the kernel", blueprint="lean-mathlib"
    ),
    "ricdomolm/caselawqa-8k": _chat("legal judgement questions; no executor"),
    "sagawa/ZINC-canonicalized": _agentic(
        ModeBasis.BLUEPRINT_PROPOSED, "RDKit canonicalizes a candidate SMILES and proves it matches", blueprint="rdkit"
    ),
    "silicon-evol/SiliconGym-Data": _agentic_row(),
    "vinod-anbalagan/chart-reasoning-verified": _agentic(
        ModeBasis.BLUEPRINT_PROPOSED, "the chart only counts once it renders", blueprint="matplotlib"
    ),
    "wanglab/bioreason-pro-rl-reasoning-data": _chat("biology reasoning judged on the text"),
    "xlangai/CUA-Gym": _agentic_row(),
}

# Ricardo Stage 3's upstream benchmark splits, measured by the upstream scan of
# ricdomolm/deepseek-synthetic@68135eb2 (where the pool's TASK_ID indexes come from): 50,000 kept rows over
# 14 splits. A split whose corpus exists in the checkout is still held here: the pool row carries no
# environment, and binding it means joining these ids to the corpus task ids and running that corpus's
# own TaskSpec, which the standard shard driver does not do.
RICARDO_SPLIT_MODES: Mapping[str, ModeDecision] = {
    "scicode": _agentic(ModeBasis.BLUEPRINT_READY, "scientific code whose tests run", blueprint="python-math"),
    "healthbench": _chat("physician rubric grades the conversation; nothing to execute"),
    "hle": _chat("knowledge questions with no executable check"),
    "critpt": _agentic(
        ModeBasis.BLUEPRINT_READY, "physics research problems the upstream solved with tools", blueprint="python-math"
    ),
    "gdp_pdf": _chat("professional deliverable from a document, graded by rubric"),
    "terminal_bench": _agentic(
        ModeBasis.HOSTED_ENVIRONMENT,
        "terminal tasks; the checkout has terminal-bench-2.0/2.1 (89 tasks) but these ids are synthetic",
        hosted="harbor:terminal-bench",
    ),
    "gdpval": _agentic(
        ModeBasis.BLUEPRINT_PROPOSED,
        "occupational deliverable as a real file the model can open and check",
        blueprint="office",
    ),
    "deepswe": _agentic(
        ModeBasis.HOSTED_ENVIRONMENT,
        "DeepSWE exists only as the Harbor-registry selector deep-swe-litecontainer@1.1",
        hosted="harbor-registry:deep-swe-litecontainer",
    ),
    "imo_answerbench": _agentic(
        ModeBasis.BLUEPRINT_READY, "olympiad answers a sympy check confirms", blueprint="python-math"
    ),
    "imo_proofbench": _chat("informal proofs judged by an LLM; no prover accepts them"),
    "swebench_pro": _agentic(
        ModeBasis.HOSTED_ENVIRONMENT,
        "SWE-Bench Pro corpus exists (642 tasks) but these rows need a task-id binding",
        hosted="harbor:swebench-pro",
    ),
    "tb_science_lite": _agentic(
        ModeBasis.HOSTED_ENVIRONMENT,
        "Terminal-Bench Science is a Harbor-registry corpus only; no lite subset in the checkout",
        hosted="harbor-registry:terminal-bench-science",
    ),
    "paperbench": _agentic(
        ModeBasis.HOSTED_ENVIRONMENT,
        "reproducing a paper needs a repo and compute; the checkout has no PaperBench corpus",
        hosted="none:paperbench",
    ),
    "swebench_science": _agentic(
        ModeBasis.HOSTED_ENVIRONMENT,
        "SWE-bench Science corpus exists (OpenMOSS, 118 tasks) with its own id space",
        hosted="harbor:swebench-science",
    ),
}


def mode_for(source: str, benchmark: str | None = None) -> ModeDecision:
    """The decision for one task, raising rather than guessing a mode.

    A mixed source must name the split the task belongs to. An unknown source or split is an error: the
    alternative is silently rolling a task out the wrong way.
    """
    decision = SOURCE_MODES.get(source)
    if decision is None:
        raise KeyError(f"no mode rule for source {source!r}; add it to marin.rollouts.task_modes.SOURCE_MODES")
    if source == RICARDO_SOURCE:
        if not benchmark:
            raise ValueError(f"{source} is a mixed source: its tasks need their upstream benchmark split")
        split = RICARDO_SPLIT_MODES.get(benchmark)
        if split is None:
            raise KeyError(f"no mode rule for {source} split {benchmark!r}")
        return split
    return decision


def environment_document(decision: ModeDecision) -> dict[str, str] | None:
    """The row's ``ENVIRONMENT`` document for a blueprint decision, or None when the row supplies its own."""
    if decision.mode is TaskMode.CHAT:
        return None
    if decision.basis is not ModeBasis.BLUEPRINT_READY and decision.basis is not ModeBasis.BLUEPRINT_PROPOSED:
        return None
    if decision.blueprint is None:
        raise ValueError(f"a blueprint decision needs a blueprint: {decision}")
    blueprint = BLUEPRINTS[decision.blueprint]
    return {"type": "dockerfile", "image": blueprint.image, "dockerfile": blueprint.dockerfile}


def is_held(decision: ModeDecision) -> bool:
    """True when the task is agentic but cannot run yet: its environment is to be built or still unbound.

    A :attr:`ModeBasis.SPECIAL_RUNNER` task is not held: its manifest row sends it to a runner that owns
    the environment (live search, the SysBench server).
    """
    return decision.mode is TaskMode.AGENTIC and decision.basis in (
        ModeBasis.BLUEPRINT_PROPOSED,
        ModeBasis.HOSTED_ENVIRONMENT,
    )


# Pool revisions that predate the per-task mode column. A shard pinned to one of these still runs per
# source, which is the behaviour the mode audit is removing: its remaining mixed-source rows are recorded
# for discard rather than rerun under the wrong mode, so the revision boundary stays explicit.
LEGACY_POOL_REVISIONS = frozenset({"bb4ae0f9bcde881d11ac92a4c9671865e167a272031eeb7b60291e605c595fa8"})


def task_mode_of_row(row: Mapping[str, Any], *, pool_revision: str) -> ModeDecision | None:
    """The row's own mode, or None for a shard on a pool revision that predates per-task modes.

    The pool row carries the mode the pool builder derived from this table, so the check catches a stale
    pool as well as a shard that groups rows of two modes together.
    """
    key = row.get("POOL_TASK_KEY")
    source = row["SOURCE"]
    recorded = row.get(MODE_COLUMN)
    if recorded is None:
        if pool_revision not in LEGACY_POOL_REVISIONS:
            raise ValueError(
                f"pool row {key} has no {MODE_COLUMN} and pool revision {pool_revision} is not a frozen legacy revision"
            )
        return None
    decision = mode_for(source, row.get(RICARDO_BENCHMARK_COLUMN))
    if recorded != decision.mode.value:
        raise ValueError(
            f"pool row {key} records mode {recorded!r}, but {source!r} classifies as {decision.mode.value!r}"
        )
    return decision


def require_task_mode(row: Mapping[str, Any], *, agentic: bool, pool_revision: str) -> ModeDecision | None:
    """Check that one pool row runs the way its shard says, returning its decision.

    A row from a legacy pool revision returns None: the shard runs per source, and the manifest marks
    those shards for discard instead of pretending they were classified per task.
    """
    decision = task_mode_of_row(row, pool_revision=pool_revision)
    if decision is None:
        return None
    key = row.get("POOL_TASK_KEY")
    shard_mode = TaskMode.AGENTIC.value if agentic else TaskMode.CHAT.value
    if decision.mode.value != shard_mode:
        raise ValueError(f"pool row {key} is {decision.mode.value} but its shard runs as {shard_mode}")
    if agentic and is_held(decision):
        raise ValueError(f"pool row {key} is held until its environment exists: {decision.note}")
    return decision
