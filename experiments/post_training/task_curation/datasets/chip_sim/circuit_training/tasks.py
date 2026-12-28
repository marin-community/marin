# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Macro placement optimization tasks from google-research/circuit_training.

The released ``macro_tiles_10x10`` netlist states a 100-macro block: every macro's geometry, the
fixed ports on the boundary, and the nets between them. Each task asks for a macro placement file
and is graded on the three metrics the upstream environment reports — half-perimeter wirelength,
macro density and a routing-congestion proxy — under one of three objective weightings. The grader
scores a placement against the shelf packing every released netlist starts from and the reference
placement this source ships, so a legal but unimproved placement scores 0 and the reference scores 1.
"""

import json
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import grade_script, shipped_files
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    TextMessage,
)
from taskcompendium.models import TaskSpec as TaskCompendiumSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets.chip_sim.circuit_training import placement
from experiments.post_training.task_curation.datasets.environments import CHIP_LAYOUT_ENVIRONMENT
from experiments.post_training.task_curation.pipeline import CurationRecipe, UrlSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

HERE = Path(__file__).parent
REPO = "google-research/circuit_training"
COMMIT = "c417a3a13f40867b649c719c03daaf1b39a909bc"
FILENAME = "circuit_training-c417a3a1.tar.gz"
ARCHIVE_URL = f"https://codeload.github.com/{REPO}/tar.gz/{COMMIT}"
ARCHIVE_SHA256 = "7f95c1140eaa398f09d4d744edf151d6d9b6384b307415e3bb4e47e65127efbc"
LICENSE_URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/LICENSE"
LICENSE_SHA256 = "58d1e17ffe5109a7ae296caafcadfdbe6a7d176f0bc4ab01e12a689b0499d8bd"
DATASET = "circuit_training"
SOURCE_ID = source_identifier(SourceOrigin.GOOGLE_RESEARCH, DATASET, "macro-placement", None)
VERSION = "2026.12.28.1"
DESIGN = "macro_tiles_10x10"
NETLIST = f"circuit_training/environment/test_data/{DESIGN}/netlist.pb.txt"
GRADE_SCRIPT = grade_script(HERE / "grade.py", *shipped_files(HERE, "placement.py"))
GRADER_TIMEOUT = 300.0


@dataclass(frozen=True)
class Objective:
    """One weighting of the placement cost, named by what it emphasizes."""

    name: str
    weights: tuple[float, float, float]


OBJECTIVES = (
    Objective("wirelength", (1.0, 0.25, 0.25)),
    Objective("congestion", (1.0, 0.25, 2.0)),
    Objective("density", (1.0, 2.0, 0.25)),
)


def license_receipt() -> LicenseReceipt:
    """The repository's Apache-2.0 LICENSE at the pinned commit."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=FILENAME,
        revision=ARCHIVE_SHA256,
        resolved_at="2026-12-28T06:30:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=LICENSE_URL,
                kind="licence_file",
                sha256=LICENSE_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["Apache License", "Version 2.0, January 2004"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _netlist_text(archive: StoragePath) -> str:
    with TemporaryDirectory(prefix="circuit-training-") as _root:
        with archive.open("rb") as handle, tarfile.open(fileobj=handle, mode="r|gz") as tar:
            for member in tar:
                if member.isfile() and member.name.endswith(NETLIST):
                    extracted = tar.extractfile(member)
                    assert extracted is not None
                    return extracted.read().decode("utf-8")
    raise ValueError(f"The released archive has no {NETLIST}")


def _payload(netlist: placement.Netlist, objective: Objective) -> dict[str, Any]:
    baseline = placement.cost(netlist, placement.shelf_placement(netlist), objective.weights)
    reference = placement.reference_placement(netlist)
    target = placement.cost(netlist, reference, objective.weights)
    if not target.total < baseline.total:
        raise ValueError(f"The reference placement does not beat the shelf baseline on {objective.name}")
    return {
        "design": netlist.design,
        "canvas": [netlist.width, netlist.height],
        "macros": [{"name": macro.name, "width": macro.width, "height": macro.height} for macro in netlist.macros],
        "ports": [{"name": port.name, "x": port.x, "y": port.y} for port in netlist.ports],
        "pins": [{"name": pin.name, "macro": pin.macro, "dx": pin.dx, "dy": pin.dy} for pin in netlist.pins],
        "nets": [[source, target_name, weight] for source, target_name, weight in netlist.nets],
        "weights": list(objective.weights),
        "baseline": baseline.total,
        "target": target.total,
        "reference": placement.reference_csv(reference),
        "baseline_metrics": baseline.as_dict(),
        "reference_metrics": target.as_dict(),
    }


def read_archive(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Yield one row per objective weighting of the released design."""
    netlist = placement.read_netlist(_netlist_text(path), DESIGN)
    for objective in OBJECTIVES:
        yield {"objective": objective.name, **_payload(netlist, objective)}


def _prompt(payload: dict[str, Any]) -> str:
    netlist_file, placement_file = placement.NETLIST_FILE, placement.PLACEMENT_FILE
    macros = "\n".join(f"- `{macro['name']}`: {macro['width']} x {macro['height']} um" for macro in payload["macros"])
    ports = ", ".join(f"`{port['name']}` at ({port['x']}, {port['y']})" for port in payload["ports"])
    return f"""Place the {len(payload["macros"])} macros of the `{payload["design"]}` floorplan.

The canvas is {payload["canvas"][0]:.1f} x {payload["canvas"][1]:.1f} um. Every coordinate is the
macro's lower-left corner in microns. Macros must stay inside the canvas and must not overlap each
other or the fixed ports ({ports}). The nets between macros and ports are given in
`{netlist_file}` as `[source, target, weight]` rows.

Write `{placement_file}` with the header `name,x,y` and one row per macro:

{macros}

The placement is scored on half-perimeter wirelength, macro density and a routing-congestion proxy,
weighted as wirelength={payload["weights"][0]}, density={payload["weights"][1]},
congestion={payload["weights"][2]}. A legal placement is scored at 0 when its weighted cost is no
better than a shelf packing of the same macros, and at 1 when it reaches the reference placement's
cost.
"""


def convert(row: RawRow, context: ConversionContext) -> TaskCompendiumSpec | ImportRejection:
    payload = dict(row.data)
    objective = str(payload.get("objective") or "")
    if not objective or "reference" not in payload:
        return source_defect("missing_payload", "archive row has no placement payload")
    environment = required_grader_environment(context)
    grader = ScriptGrader(
        argv=("python3", "/tests/grade.py"),
        cwd="/",
        placement=AgentMachine(),
        answer_path=None,
        timeout=GRADER_TIMEOUT,
    )
    netlist = {
        "design": payload["design"],
        "macros": payload["macros"],
        "ports": payload["ports"],
        "pins": payload["pins"],
        "nets": payload["nets"],
    }
    return TaskCompendiumSpec(
        id=f"{DATASET}--{DESIGN}--{objective}",
        context=ConversationInput(events=(TextMessage(role="user", content=_prompt(payload)),)),
        environment_requirements=environment,
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=grader,
        source=row.source,
        resources=ResourceGroups(
            worker=(inline_resource("netlist.json", _json(netlist)),),
            verifier=(
                *GRADE_SCRIPT,
                inline_resource("config.json", _json(payload)),
            ),
        ),
        tags=("rlvr", "single-turn", "chip-layout", "macro-placement", objective),
    )


def _json(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.GOOGLE_RESEARCH,
                upstream_dataset=DATASET,
                upstream_name=REPO,
                subset="macro-placement",
                build_path="circuit_training macro-placement intake",
                family="chip-layout",
                tags=("rlvr", "single-turn", "chip-layout", "macro-placement", "license:apache-2.0"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "The released macro_tiles_10x10 netlist (100 macros, fixed boundary ports) under three "
                    "objective weightings: wirelength, congestion and density. Each task ships the netlist "
                    "and the reference placement's cost; a placement is graded on half-perimeter "
                    "wirelength, macro density and a routing-congestion proxy, and must beat a shelf "
                    "packing of the same macros. The released ariane netlist is 14 MB of text, above the "
                    "task resource budget."
                ),
            ),
            config=CurationRecipe(
                name="circuit-training-macro-placement",
                source=UrlSource(ARCHIVE_URL, ARCHIVE_SHA256, FILENAME, SourceFormat.GENERATED, read=read_archive),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                grader=CHIP_LAYOUT_ENVIRONMENT,
            ),
        )
    ]
