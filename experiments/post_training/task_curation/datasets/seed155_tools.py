# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired seed-rollout tool-use, system-verilog and chemistry datasets at their full-upstream sizes.

Prebuilt sources import the full upstream training population published in private open-athena
releases under the #155 repair commit. ZINC is a CurationRecipe directly over the pinned upstream
train parquet files because its upstream split has 20.7M rows. License receipts quote the license
line recorded from the upstream source's license declaration.
"""

from collections import Counter
from functools import partial

from finestore.rl.curation import huggingface_dataset_url
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    GraderMachine,
    PlainText,
    ResourceGroups,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
)
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.seed155_pin_release import (
    UPSTREAM_RECIPE_BUILD_PATH,
    ReductionReason,
    docker_environment,
    license_receipt,
    release,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

RELEASE_VERSION = "2026.12.25.1"
RESOLVED_AT = "2026-12-25T18:00:00+00:00"
BUILD_PATH = "Pinned repaired seed-rollout TaskSpec release"

_release = partial(
    release,
    release_version=RELEASE_VERSION,
    resolved_at=RESOLVED_AT,
    build_path=BUILD_PATH,
)

ZINC = "sagawa/ZINC-canonicalized"
ZINC_PIN = "5497e797c551617bc1d94a859e4f3429f3d0b32d"
ZINC_README_SHA256 = "9597f0c1b1670020562bdab0ba9fa1706412fb2437d1ecc113e13d665340aa99"
ZINC_DOCKERFILE = "FROM python:3.12-slim\nRUN pip install --no-cache-dir rdkit\nWORKDIR /workspace\n"
ZINC_PROMPT = "Generate a valid canonical SMILES string matching the heavy-atom composition: {formula}"

ELEMENTS = frozenset(
    {
        "H",
        "He",
        "Li",
        "Be",
        "B",
        "C",
        "N",
        "O",
        "F",
        "Ne",
        "Na",
        "Mg",
        "Al",
        "Si",
        "P",
        "S",
        "Cl",
        "Ar",
        "K",
        "Ca",
        "Sc",
        "Ti",
        "V",
        "Cr",
        "Mn",
        "Fe",
        "Co",
        "Ni",
        "Cu",
        "Zn",
        "Ga",
        "Ge",
        "As",
        "Se",
        "Br",
        "Kr",
        "Rb",
        "Sr",
        "Y",
        "Zr",
        "Nb",
        "Mo",
        "Tc",
        "Ru",
        "Rh",
        "Pd",
        "Ag",
        "Cd",
        "In",
        "Sn",
        "Sb",
        "Te",
        "I",
        "Xe",
        "Cs",
        "Ba",
        "La",
        "Ce",
        "Pr",
        "Nd",
        "Pm",
        "Sm",
        "Eu",
        "Gd",
        "Tb",
        "Dy",
        "Ho",
        "Er",
        "Tm",
        "Yb",
        "Lu",
        "Hf",
        "Ta",
        "W",
        "Re",
        "Os",
        "Ir",
        "Pt",
        "Au",
        "Hg",
        "Tl",
        "Pb",
        "Bi",
        "Po",
        "At",
        "Rn",
        "Fr",
        "Ra",
        "Ac",
        "Th",
        "Pa",
        "U",
        "Np",
        "Pu",
    }
)
AROMATIC = {"b": "B", "c": "C", "n": "N", "o": "O", "p": "P", "s": "S"}
ORGANIC = frozenset("BCNOPSFI")


def heavy_atom_formula(smiles: str) -> str | None:
    """The Hill-order heavy-atom composition of a SMILES string.

    The conversion pipeline runs without RDKit, so this reads atom symbols from SMILES
    tokens directly while matching RDKit's heavy-atom counting for the ZINC source
    (organic subset, bracketed atoms, isotopes, aromatic atoms, two-letter elements).
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    counts: Counter[str] = Counter()
    index = 0
    length = len(smiles)
    while index < length:
        char = smiles[index]
        if char == "[":
            end = smiles.find("]", index + 1)
            if end < 0:
                return None
            content = smiles[index + 1 : end]
            position = 0
            while position < len(content) and content[position].isdigit():
                position += 1
            if position >= len(content):
                return None
            first = content[position]
            if first == "*":
                symbol = None
            elif first.islower():
                if content[position : position + 2] in ("se", "as"):
                    symbol = content[position : position + 2].capitalize()
                else:
                    symbol = AROMATIC.get(first, first.upper())
            else:
                symbol = first
                if position + 1 < len(content) and content[position + 1].islower():
                    candidate = content[position : position + 2]
                    if candidate in ELEMENTS:
                        symbol = candidate
            if symbol is not None:
                symbol = "H" if symbol in ("D", "T") else symbol
                if symbol != "H" and symbol in ELEMENTS:
                    counts[symbol] += 1
            index = end + 1
            continue
        if smiles[index : index + 2] in ("Cl", "Br"):
            counts[smiles[index : index + 2]] += 1
            index += 2
            continue
        if char in ORGANIC:
            counts[char] += 1
            index += 1
            continue
        if char in AROMATIC:
            counts[AROMATIC[char]] += 1
            index += 1
            continue
        index += 1
    if not counts:
        return None
    return "".join(
        f"{element}{counts[element] if counts[element] > 1 else ''}"
        for element in sorted(counts, key=lambda element: (element != "C", element != "H", element))
    )


def convert_zinc(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """One molecule row: prompt by heavy-atom composition, graded by the RDKit SMILES verifier."""
    smiles = str(row.data.get("smiles") or "").strip()
    formula = heavy_atom_formula(smiles)
    if formula is None:
        return source_defect("invalid_smiles", "row has no parseable SMILES")
    environment = docker_environment(ZINC_DOCKERFILE)
    return TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=ZINC_PROMPT.format(formula=formula)),)),
        environment_requirements=environment,
        resources=ResourceGroups(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        # The SMILES verifier imports RDKit, which only this image provides; grading in process would
        # raise a grading-infrastructure error for every row.
        grader=VerifyitGrader(
            mode="smiles",
            parameters={"heavy_atom_formula": formula, "require_canonical": True},
            placement=GraderMachine(environment=environment),
        ),
        tags=("agentic", "chemistry", "smiles"),
    )


def sources() -> list[RlDataSource]:
    return [
        _release(
            "AI-Institute-BSC:SystemVerilog-RL-12k",
            SourceOrigin.AI_INSTITUTE_BSC,
            "SystemVerilog-RL-12k",
            None,
            None,
            "AI-Institute-BSC/SystemVerilog-RL-12k",
            "hardware-design",
            ("agentic", "systemverilog", "verilog"),
            (
                "Full eligible population of AI-Institute-BSC/SystemVerilog-RL-12k converted to canonical"
                " TaskSpecs with the #155 repair: 11,902 upstream rows, 1,337 user-excluded rows and 2 Atlas QC BAD"
                " rows withheld,"
                " 10,563 published tasks. Upstream pin"
                " ['AI-Institute-BSC/SystemVerilog-RL-12k@68e44713d828dd25867b00303439c4f7044f6e5f']. Private"
                " canonical release"
                " open-athena/seed155-ai-institute-bsc-systemverilog-rl-12k@d20f2987a088fbf83fbc6b36a2a992d790e53903."
            ),
            "open-athena/seed155-ai-institute-bsc-systemverilog-rl-12k",
            "d20f2987a088fbf83fbc6b36a2a992d790e53903",
            10563,
            "65958632f416d9e5e02b2c5e53d4785ec58493150afa1ce0ebaf88e3f4d772f5",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
            upstream_rows=11902,
            filter_reason=ReductionReason.USER_EXCLUDED_ROWS,
            manifest_subset_rows=10565,
        ),
        _release(
            "TaskTrove:laion__nemotron-gym-instruction-following-citation-v2",
            SourceOrigin.TASKTROVE,
            "laion__nemotron-gym-instruction-following-citation-v2",
            None,
            None,
            "TaskTrove:laion__nemotron-gym-instruction-following-citation-v2",
            "instruction-following",
            ("agentic", "instruction-following"),
            (
                "Full upstream task population of"
                " TaskTrove:laion__nemotron-gym-instruction-following-citation-v2 converted to canonical"
                " TaskSpecs with the #155 repair: 9,033 upstream tasks, 9,033 published tasks, 0 dropped."
                " Upstream pin ['open-thoughts/TaskTrove@02923004846e4e73862c20962f823a6d05100e7a']. Private"
                " canonical release"
                " open-athena/seed155-tasktrove-laion-nemotron-gym-instruction-following-citation-v2@"
                "3fe864c221ffe2279f794390e64f73bb229363d1."
            ),
            "open-athena/seed155-tasktrove-laion-nemotron-gym-instruction-following-citation-v2",
            "3fe864c221ffe2279f794390e64f73bb229363d1",
            9033,
            "6649bf90c0957380cf627e30a7d7ef0c0e4331344acf00a970237885fb5aedda",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
            upstream_rows=9033,
            manifest_subset_rows=9033,
        ),
        _release(
            "TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2",
            SourceOrigin.TASKTROVE,
            "laion__nemotron-gym-instruction-following-freeform-v2",
            None,
            None,
            "TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2",
            "instruction-following",
            ("agentic", "instruction-following"),
            (
                "Full upstream task population of"
                " TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2 converted to canonical"
                " TaskSpecs with the #155 repair: 8,869 upstream tasks, 8,869 published tasks, 0 dropped."
                " Upstream pin ['open-thoughts/TaskTrove@02923004846e4e73862c20962f823a6d05100e7a']. Private"
                " canonical release"
                " open-athena/seed155-tasktrove-laion-nemotron-gym-instruction-following-freeform-v2@"
                "e1ce6767a1c9700e1e21b7af9abec76b148410ff."
            ),
            "open-athena/seed155-tasktrove-laion-nemotron-gym-instruction-following-freeform-v2",
            "e1ce6767a1c9700e1e21b7af9abec76b148410ff",
            8869,
            "83c83a43037499ff8fc6183fc780fb2be54ecb1cba0b944b0ff7bf364aa49cce",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
            upstream_rows=8869,
            manifest_subset_rows=8869,
        ),
        _release(
            "TaskTrove:laion__toolscale-v4",
            SourceOrigin.TASKTROVE,
            "laion__toolscale-v4",
            None,
            None,
            "TaskTrove:laion__toolscale-v4",
            "tool-use",
            ("agentic", "tool-use"),
            (
                "Full upstream task population of TaskTrove:laion__toolscale-v4 converted to canonical"
                " TaskSpecs with the #155 repair: 4,048 upstream tasks, 4,048 published tasks, 0 dropped."
                " Upstream pin ['open-thoughts/TaskTrove@02923004846e4e73862c20962f823a6d05100e7a']. Private"
                " canonical release"
                " open-athena/seed155-tasktrove-laion-toolscale-v4@194a6006e8d38c0405a7bd0a0d7bb5e618f91b51."
            ),
            "open-athena/seed155-tasktrove-laion-toolscale-v4",
            "194a6006e8d38c0405a7bd0a0d7bb5e618f91b51",
            4048,
            "73095c4935a620c8c8d43b41e3d6591a883d7e6310717829377c794f98bb8f54",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
            upstream_rows=4048,
            manifest_subset_rows=4048,
        ),
        _release(
            "Nvidia:Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1",
            SourceOrigin.NVIDIA,
            "Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1",
            None,
            None,
            "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1",
            "tool-use",
            ("agentic", "tool-use", "conversational"),
            (
                "Full upstream training split of"
                " nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1 converted to canonical TaskSpecs"
                " with the #155 conversational-tool repair: 100,000 upstream rows, 100,000 published tasks,"
                " 0 dropped. Upstream pin"
                " ['nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1@"
                "9715a833ae2de4863e321067211f25efe42f6ebe']."
                " Private canonical release"
                " open-athena/seed155-nvidia-nemotron-rl-agentic-conversational-tool-use-seed-v1@"
                "088063dcba7bedf124d761553acc915ea5295f5d."
            ),
            "open-athena/seed155-nvidia-nemotron-rl-agentic-conversational-tool-use-seed-v1",
            "088063dcba7bedf124d761553acc915ea5295f5d",
            100000,
            "186f15fc78063890b616796067d3f4d84e1a033bf4452037b6a23a9b783b4614",
            ["openmdw-1.1"],
            "license: openmdw-1.1",
            upstream_rows=100000,
            manifest_subset_rows=20000,
        ),
        RlDataSource(
            pipeline=process_rows,
            config=CurationRecipe(
                name="sagawa-zinc-canonicalized",
                source=HfSource(ZINC, ZINC_PIN, ("data/train-*.parquet",), SourceFormat.PARQUET),
                convert=convert_zinc,
                version=RELEASE_VERSION,
                intended_use=IntendedUse.TRAIN,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.SAGAWA,
                upstream_dataset="ZINC-canonicalized",
                upstream_name="sagawa/ZINC-canonicalized",
                build_path=UPSTREAM_RECIPE_BUILD_PATH,
                family="chemistry",
                tags=("agentic", "chemistry", "smiles"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                upstream_url=huggingface_dataset_url(ZINC, ZINC_PIN),
                license_receipt=license_receipt(
                    "sagawa:ZINC-canonicalized",
                    ZINC,
                    ZINC_PIN,
                    ZINC_README_SHA256,
                    ["apache-2.0"],
                    "- apache-2.0",
                    resolved_at=RESOLVED_AT,
                ),
                notes=(
                    "Full upstream training population of sagawa/ZINC-canonicalized: all 20,693,269 rows in the"
                    " pinned upstream train parquet files, each prompted by its RDKit heavy-atom composition and"
                    " graded by the pinned SMILES verifier; the 2,299,253-row validation split is an eval holdout."
                    " #155 manifest subset provenance: provenance only, not a cap."
                ),
            ),
        ),
    ]
