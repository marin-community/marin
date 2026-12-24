# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The rules that decide a seed-pool task's chat or agentic mode, per source and per mixed-source split.

A task is agentic when we have, or could cheaply create, an environment that lets the model run, compile,
render or check its own work. Only a task whose deliverable is prose, knowledge or a judgement with nothing
to execute stays chat. Each source therefore carries a decision: its mode, the evidence, and the environment
its rows bind to; a mixed source carries one decision per upstream split.

The pool builder turns these decisions into the pool's ``MODE`` and ``MODE_BASIS`` columns and, for a
blueprint, into the row's own ``ENVIRONMENT``. The driver only enforces what the pool published, through
``marin.rollouts.task_modes``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from marin.rollouts.task_modes import HELD_BASES, ModeBasis, TaskMode

RICARDO_SOURCE = "Ricardo Stage 3"
RICARDO_BENCHMARK_COLUMN = "BENCHMARK"


@dataclass(frozen=True)
class EnvironmentBlueprint:
    """A sandbox build a pool row can carry as its own ``ENVIRONMENT`` spec."""

    key: str
    image: str
    dockerfile: str
    check: str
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
    tools_enabled: bool | None = None


BLUEPRINTS: Mapping[str, EnvironmentBlueprint] = {
    "python-math": EnvironmentBlueprint(
        key="python-math",
        image="python:3.12-slim",
        dockerfile=(
            "FROM python:3.12-slim\n" "RUN pip install --no-cache-dir sympy numpy scipy mpmath\n" "WORKDIR /workspace\n"
        ),
        check="python -c 'import sympy, numpy, scipy, mpmath; print(sympy.__version__)'",
        proven=True,
        note="the exact build math_tir already runs on Daytona",
    ),
    "python-plain": EnvironmentBlueprint(
        key="python-plain",
        image="python:3.12-slim",
        dockerfile="FROM python:3.12-slim\nWORKDIR /app\n",
        check="python -c 'print(1)'",
        proven=True,
        note="bare python image already in use by the tool-use and ds-1000 sources",
    ),
    "latex": EnvironmentBlueprint(
        key="latex",
        image="python:3.12-slim",
        dockerfile=(
            "FROM python:3.12-slim\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends texlive-latex-base "
            "texlive-pictures texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended poppler-utils "
            "&& rm -rf /var/lib/apt/lists/*\n"
            "RUN pip install --no-cache-dir pillow\n"
            "WORKDIR /workspace\n"
        ),
        check=(
            "mkdir -p /tmp/check && cd /tmp/check && printf '%s\\n' "
            "'\\documentclass{article}' '\\pagestyle{empty}' '\\usepackage{tikz}' '\\usepackage{tkz-euclide}' "
            "'\\usetikzlibrary{arrows.meta,positioning,calc,intersections,through}' '\\begin{document}' "
            "'\\begin{tikzpicture}\\tkzDefPoint(0,0){A}\\tkzDefPoint(1,1){B}\\tkzDrawSegment(A,B)\\end{tikzpicture}' "
            "'\\end{document}' > check.tex "
            "&& pdflatex -interaction=nonstopmode -halt-on-error check.tex >/dev/null "
            "&& pdftoppm -r 72 -gray -png -singlefile check.pdf page && ls page.png "
            "&& python -c 'from PIL import Image; print(Image.open(\"page.png\").size)'"
        ),
        proven=False,
        note="pdflatex plus TikZ and a rasterizer, so a TikZ or notation answer compiles and is compared",
    ),
    "python-svg": EnvironmentBlueprint(
        key="python-svg",
        image="python:3.12-slim",
        dockerfile=(
            "FROM python:3.12-slim\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends librsvg2-bin "
            "&& rm -rf /var/lib/apt/lists/*\n"
            "RUN pip install --no-cache-dir svgpathtools numpy lxml pillow\n"
            "WORKDIR /workspace\n"
        ),
        check=(
            "python -c 'import svgpathtools, lxml, numpy, PIL; print(svgpathtools.__name__)' "
            '&& printf \'%s\' \'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">'
            '<rect width="10" height="10" fill="red"/></svg>\' > /tmp/check.svg '
            "&& rsvg-convert -o /tmp/check.png /tmp/check.svg && ls -l /tmp/check.png"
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
        check=(
            "python -c 'import cadquery as cq; "
            'box = cq.Workplane("XY").box(2, 3, 4); '
            "print(cq.__version__, round(box.val().Volume(), 3))'"
        ),
        proven=False,
        note="CadQuery import plus a solid it can measure; the grader execs the model's script",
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
        check=(
            "printf '%s\\n' 'module top; initial begin $display(\"ok\"); $finish; end endmodule' "
            "> /tmp/check.sv && iverilog -g2012 -o /tmp/check.out /tmp/check.sv && vvp /tmp/check.out "
            "&& iverilog -V 2>&1 | head -1 && verilator --version"
        ),
        proven=False,
        note="iverilog simulation and verilator lint, the two tools the partner grader runs",
    ),
    "rdkit": EnvironmentBlueprint(
        key="rdkit",
        image="python:3.12-slim",
        dockerfile="FROM python:3.12-slim\nRUN pip install --no-cache-dir rdkit\nWORKDIR /workspace\n",
        check="python -c 'from rdkit import Chem; print(Chem.MolToSmiles(Chem.MolFromSmiles(\"OCC\")))'",
        proven=False,
        note="RDKit canonicalizes a candidate SMILES so the model can check its own answer",
    ),
    "matplotlib": EnvironmentBlueprint(
        key="matplotlib",
        image="python:3.12-slim",
        dockerfile="FROM python:3.12-slim\nRUN pip install --no-cache-dir matplotlib pandas numpy\nWORKDIR /workspace\n",
        check=(
            'python -c \'import matplotlib; matplotlib.use("Agg"); '
            "import matplotlib.pyplot as plt; import pandas, numpy; "
            'plt.figure().savefig("/tmp/chart.png"); print(matplotlib.__version__)\''
        ),
        proven=False,
        note="plot the table behind a chart question and compare it with the reference chart",
    ),
    "lean-mathlib": EnvironmentBlueprint(
        key="lean-mathlib",
        image="ubuntu:24.04",
        dockerfile=(
            "FROM ubuntu:24.04\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends curl git ca-certificates xz-utils python3 "
            "&& rm -rf /var/lib/apt/lists/*\n"
            "ENV ELAN_HOME=/opt/elan\n"
            "ENV PATH=/opt/elan/bin:/opt/mathlib/.lake/build/bin:$PATH\n"
            "RUN curl -fsSL "
            "https://github.com/leanprover/elan/releases/download/v4.2.4/elan-x86_64-unknown-linux-gnu.tar.gz "
            "-o /tmp/elan.tar.gz "
            '&& echo "42b94d4244e8353142c456ec0e4ca6528fd898a6c604d4059f494e706e431f63  /tmp/elan.tar.gz" '
            "| sha256sum -c - "
            "&& tar -xzf /tmp/elan.tar.gz -C /tmp elan-init "
            "&& /tmp/elan-init -y --default-toolchain none --no-modify-path "
            "&& rm /tmp/elan.tar.gz /tmp/elan-init\n"
            "RUN git init -q /opt/mathlib && cd /opt/mathlib "
            "&& git fetch -q --depth 1 https://github.com/leanprover-community/mathlib4.git "
            "d13f23b723b8a846827a245b89c10fc7d3f11612 "
            "&& git checkout -q FETCH_HEAD "
            '&& test "$(cat lean-toolchain)" = "leanprover/lean4:v4.34.1" '
            '&& elan default "$(cat lean-toolchain)" '
            "&& lake exe cache get "
            "&& lake env printenv LEAN_PATH > /opt/mathlib/lean-path "
            '&& readlink -f "$(elan which lean)" > /opt/mathlib/lean-bin '
            "&& rm -rf .git && chmod -R a+rX /opt/elan /opt/mathlib\n"
            "WORKDIR /workspace\n"
        ),
        check=(
            "cd /tmp && printf '%s\\n' 'import Mathlib' 'theorem check (n : Nat) : n + 0 = n := by simp' > Check.lean "
            '&& env LEAN_PATH="$(cat /opt/mathlib/lean-path)" "$(cat /opt/mathlib/lean-bin)" Check.lean '
            "&& lean --version"
        ),
        proven=False,
        note="Lean 4.34.1 with the Mathlib cache, the toolchain the Lean eval grader pins",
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
        check="python -c 'import openpyxl, pptx, docx, pypdf, matplotlib, pandas; print(openpyxl.__version__)'",
        proven=False,
        note="build and inspect the deliverable file (xlsx/pptx/docx) the way the rubric reads it",
    ),
    "threejs": EnvironmentBlueprint(
        key="threejs",
        image="node:20-slim",
        dockerfile=(
            "FROM node:20-slim\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends chromium python3 curl xz-utils "
            "ca-certificates && rm -rf /var/lib/apt/lists/*\n"
            "RUN npm install --no-audit --no-fund --prefix /opt/scene three@0.160.0 puppeteer-core@23.11.1\n"
            "WORKDIR /workspace\n"
        ),
        check=(
            "node --input-type=module -e 'import * as THREE from "
            '"/opt/scene/node_modules/three/build/three.module.js";'
            "const scene = new THREE.Scene();"
            "scene.add(new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshBasicMaterial()));"
            "console.log(THREE.REVISION, scene.children.length)' "
            "&& chromium --version && python3 -V"
        ),
        proven=False,
        note="headless Chromium with three.js so a scene renders and a screenshot can be checked",
    ),
}


def _agentic_row(*, tools_enabled: bool | None = None) -> ModeDecision:
    return ModeDecision(
        TaskMode.AGENTIC,
        ModeBasis.ROW_ENVIRONMENT,
        "the pool row carries its own runnable environment",
        tools_enabled=tools_enabled,
    )


def _agentic(
    basis: ModeBasis,
    note: str,
    *,
    blueprint: str | None = None,
    hosted: str | None = None,
    tools_enabled: bool | None = None,
) -> ModeDecision:
    return ModeDecision(TaskMode.AGENTIC, basis, note, blueprint=blueprint, hosted=hosted, tools_enabled=tools_enabled)


def _chat(note: str) -> ModeDecision:
    return ModeDecision(TaskMode.CHAT, ModeBasis.NO_EXECUTOR, note)


def _cordoned(note: str, *, blueprint: str) -> ModeDecision:
    """A task whose input is an image: cordoned by the user until the image-input ruling is lifted."""
    return ModeDecision(TaskMode.AGENTIC, ModeBasis.IMAGE_INPUT_CORDON, note, blueprint=blueprint)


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
    "FineEnvs/geoguesser-tasks": ModeDecision(
        TaskMode.AGENTIC,
        ModeBasis.IMAGE_INPUT_CORDON,
        "the task is answered from a photograph, so it is cordoned with every image-input source",
    ),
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
    "dattasid/draftforge-cad-engineering-drawings": _cordoned(
        "the task is drawn in an engineering drawing image, so it is cordoned with every image-input source",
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
        ModeBasis.SPECIAL_RUNNER,
        "uses the SysBench direct-answer contract",
        hosted="sysbench-default",
        tools_enabled=False,
    ),
    "nvidia/Nemotron-RL-litmus-bench-v0.3": _agentic_row(tools_enabled=False),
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
    "vinod-anbalagan/chart-reasoning-verified": _cordoned(
        "the task asks about a chart image, so it is cordoned with every image-input source",
        blueprint="matplotlib",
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


def source_tools_enabled(source: str, *, agentic: bool) -> bool:
    """Report whether the source expects model-visible environment tools in this rollout mode."""
    decision = SOURCE_MODES.get(source)
    return agentic and (decision is None or decision.tools_enabled is not False)


def mode_for(source: str, benchmark: str | None = None) -> ModeDecision:
    """The decision for one task, raising rather than guessing a mode.

    A mixed source must name the split the task belongs to. An unknown source or split is an error: the
    alternative is silently rolling a task out the wrong way.
    """
    decision = SOURCE_MODES.get(source)
    if decision is None:
        raise KeyError(f"no mode rule for source {source!r}; add it to experiments.seed_rollouts.modes.SOURCE_MODES")
    if source == RICARDO_SOURCE:
        if not benchmark:
            raise ValueError(f"{source} is a mixed source: its tasks need their upstream benchmark split")
        split = RICARDO_SPLIT_MODES.get(benchmark)
        if split is None:
            raise KeyError(f"no mode rule for {source} split {benchmark!r}")
        return split
    return decision


def environment_document(decision: ModeDecision) -> dict[str, str] | None:
    """The ``ENVIRONMENT`` document a row must carry for a blueprint decision, or None when it needs none.

    A chat, hosted or special-runner decision adds no document: those rows either run no sandbox or get
    theirs from a runner that owns the environment.
    """
    if decision.basis not in (
        ModeBasis.BLUEPRINT_READY,
        ModeBasis.BLUEPRINT_PROPOSED,
        ModeBasis.IMAGE_INPUT_CORDON,
    ):
        return None
    if decision.blueprint is None:
        return None
    blueprint = BLUEPRINTS[decision.blueprint]
    return {"type": "dockerfile", "image": blueprint.image, "dockerfile": blueprint.dockerfile}


def is_held(decision: ModeDecision) -> bool:
    """True when the decision is agentic but cannot run yet: its environment is to be built or still unbound.

    A special-runner decision is not held: its manifest row sends it to a runner that owns the environment.
    """
    return decision.mode is TaskMode.AGENTIC and decision.basis in HELD_BASES
