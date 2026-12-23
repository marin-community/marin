# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The serialized graders of the held agentic sources, built from each source's own reference data.

A pool row's ``GRADER`` value is a ``TaskSpec`` grader: a ``VerifyitGrader`` (a registered mode and all
its parameters, graded in process) or a ``ScriptGrader`` (a command run in the agent's own machine,
which the environment blueprint equips with the toolchain). Every parameter a grader needs comes from
the upstream row — the reference answer, the reference figure, the composition RDKit reads from the
reference SMILES — so nothing is re-derived from the task text at grade time and nothing comes from a
side file. A source whose pool text embeds its own reference (the TikZ source renders the reference
code, the SMILES source states a composition its own regex computed) also carries the task text the row
should have.

The job that applies these is ``env_blueprints/build_graders.py``.
"""

import inspect
import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from experiments.seed_rollouts.env_blueprints.graders import cadquery_solid, latex_figure
from experiments.seed_rollouts.env_blueprints.graders import svg_figure as svg_grading
from experiments.seed_rollouts.env_blueprints.graders.svg_figure import canvas as svg_canvas

try:
    from rdkit import Chem as RdkitChem
    from rdkit import RDLogger as RdkitLogger
except ImportError:  # The job that builds the SMILES graders installs rdkit.
    RdkitChem = None
    RdkitLogger = None

logger = logging.getLogger("blueprint-grader-sources")

GRADER_TIMEOUT = 1800.0
ANSWER_PATH = "/workspace/answer.txt"
SCRIPT_CWD = "/workspace"


@dataclass(frozen=True)
class GradeRule:
    """One source's grader: its upstream dataset, its identifier join, and how its grader is built."""

    source: str
    repo: str
    revision: str
    shape: str
    build: str
    reference_fields: tuple[str, ...]


RULES: tuple[GradeRule, ...] = (
    GradeRule(
        source="sagawa/ZINC-canonicalized",
        repo="sagawa/ZINC-canonicalized",
        revision="5497e797c551617bc1d94a859e4f3429f3d0b32d",
        shape="parquet_by_index",
        build="smiles",
        reference_fields=("smiles",),
    ),
    GradeRule(
        source="dattasid/draftforge-cad-engineering-drawings",
        repo="dattasid/draftforge-cad-engineering-drawings",
        revision="c9bd71eaf44075f8a589f38297d5b4312cd9dafa",
        shape="server_by_id",
        build="cadquery",
        reference_fields=("id", "family", "meta"),
    ),
    GradeRule(
        source="crawlshark/text-to-svg",
        repo="crawlshark/text-to-svg",
        revision="83cc50128306547b9cd57db5cf962f427dcb553b",
        # Its 1,233 parquet shards each carry a preview PNG that a pool grader never needs, so the
        # identifier, prompt and reference SVG come from the dataset server, which serves the image as a
        # URL and the SVG as text.
        shape="server_by_id",
        build="svg_drawing",
        reference_fields=("id", "prompt", "svg"),
    ),
    GradeRule(
        source="ccore/ThreeJS-3D-Scenes-v2",
        repo="ccore/ThreeJS-3D-Scenes-v2",
        revision="370b2cf95727666a3ac570f7fdb3f63f4552d382",
        shape="parquet_by_index",
        build="threejs_scene",
        reference_fields=("id", "messages"),
    ),
    GradeRule(
        source="project-numina/Kimina-Prover-Promptset",
        repo="project-numina/Kimina-Prover-Promptset",
        revision="3009c548d90160d0f5e963d72238610c6732f812",
        shape="pool_text",
        build="lean_workspace",
        reference_fields=(),
    ),
    GradeRule(
        source="GoedelLM:RL_dataset_V2/lean4_completion",
        repo="Goedel-LM/RL_dataset_V2",
        revision="5c99dce377f387bd271d726f205e69380b792a9d",
        shape="pool_text",
        build="lean_workspace",
        reference_fields=(),
    ),
    GradeRule(
        source="GoedelLM:RL_dataset_V2/lean4_revision",
        repo="Goedel-LM/RL_dataset_V2",
        revision="5c99dce377f387bd271d726f205e69380b792a9d",
        shape="pool_text",
        build="lean_workspace",
        reference_fields=(),
    ),
    GradeRule(
        source="Goedel v3",
        repo="PrincetonPLI/Goedel-Prover-V3-train",
        revision="2205e193110016515f81a5a799e2526910159add",
        shape="pool_text",
        build="lean_workspace",
        reference_fields=(),
    ),
    GradeRule(
        source="marcusm117:ProofNet-Verified (fuzzed)",
        repo="marcusm117/ProofNet-Verified",
        revision="08d4c516eb92d2c1442612a1e5afd5d25d86f4e4",
        shape="pool_text",
        build="lean_workspace",
        reference_fields=(),
    ),
    GradeRule(
        source="vinod-anbalagan/chart-reasoning-verified",
        repo="vinod-anbalagan/chart-reasoning-verified",
        revision="05eaa0153e41abcdcc76879bbcc1f6b0db3e2f27",
        shape="jsonl_by_id",
        build="exact",
        reference_fields=("id", "question", "answer"),
    ),
    GradeRule(
        source="piyushgupta53/english-to-latex-notation-sft",
        repo="piyushgupta53/english-to-latex-notation-sft",
        revision="9301953a5c7928b4a6cc34f1eb5ac580bf2228b9",
        shape="parquet_by_id",
        build="latex_expression",
        reference_fields=("id", "input", "output"),
    ),
    GradeRule(
        source="Praha-Labs/tikz-qwen4-datikz-422k",
        repo="Praha-Labs/tikz-qwen4-datikz-422k",
        revision="e28d09cbdd717dfc0cb3e7b219135132fd446bf3",
        shape="parquet_by_id",
        build="tikz_figure",
        reference_fields=("id", "prompt", "code"),
    ),
    GradeRule(
        source="kyhe/spec-first-geometry-tikz",
        repo="kyhe/spec-first-geometry-tikz",
        revision="7656a85f9dedd2338c310cf5c85f37064757f8bb",
        shape="jsonl_by_scene",
        build="tikz_figure",
        reference_fields=("tikz", "description", "messages"),
    ),
    GradeRule(
        source="alea-institute/alea-web-svg",
        repo="alea-institute/alea-web-svg",
        revision="f09291b2fc865ffaab910faa1ca96d64dbd18d4d",
        shape="parquet_by_id",
        build="alea_gold",
        reference_fields=("id", "task", "text", "meta"),
    ),
)


def script_grader(module: Any, config: dict[str, Any]) -> dict[str, Any]:
    """A ScriptGrader whose command is ``module``'s own source, with ``config`` in its environment.

    The configuration carries the grader's ``answer_path``, so the file the runtime stages and the file
    the script reads are the same value by construction.
    """
    return {
        "kind": "script",
        "argv": ["python3", "-c", inspect.getsource(module)],
        "cwd": SCRIPT_CWD,
        "env": {"VERIFY_TASK_CONFIG": json.dumps({"answer_path": ANSWER_PATH, **config}, sort_keys=True)},
        "placement": {"kind": "agent_machine"},
        "answer_path": ANSWER_PATH,
        "reward": {"kind": "stdout"},
        "timeout": GRADER_TIMEOUT,
    }


def node_script_grader(script: Path, config: dict[str, Any]) -> dict[str, Any]:
    """A ScriptGrader whose command is a Node script from this package, with ``config`` in its environment."""
    return {
        "kind": "script",
        "argv": ["node", "-e", script.read_text()],
        "cwd": SCRIPT_CWD,
        "env": {"VERIFY_TASK_CONFIG": json.dumps({"answer_path": ANSWER_PATH, **config}, sort_keys=True)},
        "placement": {"kind": "agent_machine"},
        "answer_path": ANSWER_PATH,
        "reward": {"kind": "stdout"},
        "timeout": GRADER_TIMEOUT,
    }


def verifyit_grader(mode: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """An in-process VerifyitGrader of a registered mode, with every parameter the mode needs."""
    return {"kind": "verifyit", "mode": mode, "parameters": parameters}


def heavy_atoms(smiles: str) -> dict[str, int]:
    """The heavy-atom composition of a reference SMILES, as RDKit counts it."""
    if RdkitChem is None:
        raise RuntimeError("rdkit is required to read a reference SMILES composition")
    RdkitLogger.DisableLog("rdApp.*")
    molecule = RdkitChem.MolFromSmiles(smiles)
    if molecule is None:
        return {}
    counts: dict[str, int] = {}
    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum() > 1:
            counts[atom.GetSymbol()] = counts.get(atom.GetSymbol(), 0) + 1
    return counts


def composition(counts: dict[str, int]) -> str:
    """A heavy-atom composition in the Hill order the composition prompts use."""
    order = sorted(counts, key=lambda element: (element != "C", element != "H", element))
    return "".join(f"{element}{counts[element] if counts[element] > 1 else ''}" for element in order)


def smiles_grader(row: dict[str, Any]) -> tuple[dict[str, Any], str] | None:
    """A composition-to-SMILES grader whose composition RDKit reads from the reference SMILES."""
    counts = heavy_atoms(row.get("smiles") or "")
    if not counts:
        return None
    formula = composition(counts)
    prompt = f"Generate a valid canonical SMILES string matching the heavy-atom composition: {formula}"
    return verifyit_grader("smiles", {"heavy_atom_formula": formula, "require_canonical": True}), prompt


def exact_grader(row: dict[str, Any]) -> tuple[dict[str, Any], None] | None:
    """A short-answer grader whose reference is the source's own verified answer."""
    answer = str(row.get("answer") or "").strip()
    if not answer:
        return None
    return verifyit_grader("exact", {"expected": [answer], "ignore_case": True, "substring": True}), None


def latex_expression_grader(row: dict[str, Any]) -> tuple[dict[str, Any], None] | None:
    """The source's own toolchain check: the answer must be one LaTeX expression that compiles.

    The upstream row's ``target_compiles`` flag says the source itself scores an expression by whether
    it builds, so the grader holds the answer to that; the reference output is kept in the parameters
    for a render comparison that this lane has not calibrated against the source's own pass rate.
    """
    reference = str(row.get("output") or "").strip()
    if not reference:
        return None
    config = {"reference": reference, "form": "expression", "compile_only": True}
    return script_grader(latex_figure, config), None


def tikz_grader(row: dict[str, Any]) -> tuple[dict[str, Any], str | None] | None:
    """A render-comparison grader whose reference is the source's own TikZ, and the prompt without it."""
    reference = str(row.get("code") or row.get("tikz") or "").strip()
    if not reference:
        return None
    prompt = str(row.get("prompt") or "").strip()
    repaired = f"Create the TikZ diagram this specification describes.\n\n{prompt}" if prompt else None
    config = {"reference": reference, "form": "figure", "min_similarity": 0.75}
    return script_grader(latex_figure, config), repaired


def svg_grader(row: dict[str, Any]) -> tuple[dict[str, Any], None] | None:
    """A render grader that holds the drawing to the reference's own canvas and no embedded text."""
    reference = str(row.get("svg") or "").strip()
    if not reference:
        return None
    declared = svg_canvas(reference)
    if declared is None:
        return None
    config = {"canvas": [declared[0], declared[1]], "forbid_text": True}
    return script_grader(svg_grading, config), None


def alea_grader(row: dict[str, Any]) -> tuple[dict[str, Any], None] | None:
    """A numeric grader over the source's own gold, for the task types whose answer is one number."""
    task = str(row.get("task") or "")
    try:
        meta = json.loads(row.get("meta") or "{}")
    except json.JSONDecodeError:
        return None
    gold = meta.get("gold") or {}
    if task == "area" and isinstance(gold.get("area"), int | float):
        parameters = {"expected": f"{gold['area']:.2f}", "tolerance_abs": 0.51, "tolerance_rel": 0.001}
    elif task == "count" and isinstance(gold.get("n"), int | float):
        parameters = {"expected": f"{gold['n']}", "tolerance_abs": 0.0, "tolerance_rel": 0.0}
    else:
        return None
    return verifyit_grader("numeric", parameters), None


def cadquery_grader(row: dict[str, Any]) -> tuple[dict[str, Any], str | None] | None:
    """A part script graded by the geometry the source's own reference script measures.

    The pool's text for this source is its reference script, so the task the model is asked for is
    rebuilt from the row's own parameter table: the part family and the named dimensions the reference
    script reads. The grader's reference is the row's ``check`` block, never the script.
    """
    try:
        meta = json.loads(row.get("meta") or "{}")
    except json.JSONDecodeError:
        return None
    part = meta.get("part") or {}
    variables = meta.get("variables") or {}
    check = meta.get("check") or {}
    if not part.get("family") or not variables or not check.get("bbox_mm"):
        return None
    dimensions = "\n".join(f"- {name} = {value}" for name, value in sorted(variables.items()))
    prompt = (
        f"Write a CadQuery script that builds one {part['family']} from these dimensions in millimetres:\n"
        f"{dimensions}\n\n"
        "Bind the result to `result`, so the part can be measured. Use only cadquery and the Python "
        "standard library, and check the part's volume and bounding box before you answer."
    )
    config = {"check": {"volume_mm3": check["volume_mm3"], "bbox_mm": check["bbox_mm"]}}
    return script_grader(cadquery_solid, config), prompt


SCENE_PATH = "/workspace/scene.html"


def threejs_workspace_row(task: str) -> dict[str, Any] | None:
    """A render grader over the workspace file the model saves, and the prompt that names its path.

    The scene is the HTML file the model writes in its sandbox, not its closing message, so the row
    declares ``output_paths`` for that file and the grader renders it there.
    """
    script = Path(__file__).parent / "threejs_scene.js"
    grader = node_script_grader(script, {"answer_path": SCENE_PATH, "min_screenshot_bytes": 3000})
    grader["answer_path"] = None
    prompt = f"{task.rstrip()}\n\nSave the complete HTML file at `{SCENE_PATH}` in your workspace before you answer."
    return {
        "grader": grader,
        "environment": None,
        "verifier_resources": None,
        "output_paths": [SCENE_PATH],
        "answer_type": "file",
        "task": prompt,
    }


BUILDERS = {
    "smiles": smiles_grader,
    "exact": exact_grader,
    "latex_expression": latex_expression_grader,
    "tikz_figure": tikz_grader,
    "svg_drawing": svg_grader,
    "alea_gold": alea_grader,
    "cadquery": cadquery_grader,
}


def grader_for(rule: GradeRule, row: dict[str, Any]) -> tuple[dict[str, Any], str | None] | None:
    """The serialized grader of one upstream row, with the task text it should carry when that differs."""
    return BUILDERS[rule.build](row)


SERVER = "https://datasets-server.huggingface.co"
SERVER_PAGE = 100
PAGE_SPACING_SECONDS = 0.5


def server_rows(rule: GradeRule) -> Iterator[dict[str, Any]]:
    """Rows of a source whose parquet files are too heavy to download, read from the dataset server.

    A row's image column comes back as a URL, so this reads the identifier and the reference's own
    fields for every row of every per-family configuration without moving the drawings. Each
    configuration's split is paged on its own worker: the server answers one page at a time and a
    sequential scan of sixty splits takes most of an hour.
    """
    splits = json.loads(urllib.request.urlopen(f"{SERVER}/splits?dataset={rule.repo}", timeout=60).read())
    pairs = sorted(
        {(entry["config"], entry["split"]) for entry in splits["splits"]} - {("all", "train"), ("all", "test")}
    )

    def page(offset: int, config: str, split: str) -> dict[str, Any] | None:
        query = f"dataset={rule.repo}&config={config}&split={split}&offset={offset}&length={SERVER_PAGE}"
        for attempt in range(6):
            try:
                # The server rate-limits a sustained page scan, so reads are spaced and a refusal backs
                # off with room for the window to clear.
                time.sleep(PAGE_SPACING_SECONDS)
                return json.loads(urllib.request.urlopen(f"{SERVER}/rows?{query}", timeout=30).read())
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as error:
                if attempt == 5:
                    logger.warning("%s %s/%s page %d unreadable: %s", rule.source, config, split, offset, error)
                    return None
                time.sleep(2 ** (attempt + 2))
        return None

    def walk(config: str, split: str) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        offset = 0
        while True:
            answer = page(offset, config, split)
            if answer is None:
                break
            rows = answer["rows"]
            for entry in rows:
                kept.append({field: entry["row"].get(field) for field in rule.reference_fields})
            if len(rows) < SERVER_PAGE:
                break
            offset += SERVER_PAGE
        return kept

    with ThreadPoolExecutor(max_workers=1) as pool:
        for chunk in pool.map(lambda pair: walk(*pair), pairs):
            yield from chunk


def upstream_rows(rule: GradeRule) -> Iterator[dict[str, Any]]:
    """The upstream rows this rule needs, in the order the source stores them."""
    if rule.shape.startswith("server"):
        yield from server_rows(rule)
        return
    suffix = ".parquet" if rule.shape.startswith("parquet") else ".jsonl"
    files = sorted(
        name
        for name in HfApi().list_repo_files(rule.repo, repo_type="dataset", revision=rule.revision)
        if name.endswith(suffix)
    )
    if not files:
        raise ValueError(f"{rule.source} has no {suffix} files at {rule.revision}")
    for name in files:
        local = hf_hub_download(rule.repo, name, repo_type="dataset", revision=rule.revision)
        yield from rows_of_file(rule, name, local)


def rows_of_file(rule: GradeRule, name: str, local: str) -> Iterator[dict[str, Any]]:
    """One file's rows, keeping only the fields the rule's grader needs."""
    if name.endswith(".parquet"):
        parquet = pq.ParquetFile(local)
        wanted = [field for field in rule.reference_fields if field in parquet.schema_arrow.names]
        for batch in parquet.iter_batches(batch_size=8192, columns=wanted):
            yield from batch.to_pylist()
        return
    with open(local) as handle:
        for line in handle:
            if line.strip():
                document = json.loads(line)
                yield {field: document.get(field) for field in rule.reference_fields}
