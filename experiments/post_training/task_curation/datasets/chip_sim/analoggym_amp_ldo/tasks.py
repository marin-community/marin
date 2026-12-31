# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Analog device-sizing tasks from AnalogGym's open sky130 amplifier and LDO topologies.

AnalogGym's open path runs ngspice on the SkyWater sky130 kit. Each task ships one released circuit
netlist, its released AC/DC testbench and its design variables, and asks for a value for every
variable. The grader simulates the sizing with the released testbench and reads the measurement files
it writes, scoring each specification by its target-attainment ratio (``measured / target`` for
``min`` specs, ``target / measured`` for ``max`` specs, capped at 1). Only the open-PDK AMP and LDO
topologies are ingested; AnalogGym's Spectre/HSPICE and closed-PDK circuits are not part of this
source.
"""

import tarfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import grade_script, shipped_files
from taskcompendium.models import AnswerType, ConversationInput, PlainText, ResourceGroups, TextMessage
from taskcompendium.models import TaskSpec as TaskCompendiumSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets.chip_sim import grading
from experiments.post_training.task_curation.datasets.chip_sim.analoggym_amp_ldo import sizing
from experiments.post_training.task_curation.datasets.environments import (
    CHIP_LAYOUT_ENVIRONMENT,
    CHIP_PDK_ROOT,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, UrlSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

HERE = Path(__file__).parent
REPO = "CODA-Team/AnalogGym"
COMMIT = "0a9d1390ade361e2b4a2d33181e22367edbb8afc"
FILENAME = "analoggym-0a9d1390.tar.gz"
ARCHIVE_URL = f"https://codeload.github.com/{REPO}/tar.gz/{COMMIT}"
ARCHIVE_SHA256 = "0d9712d2fbb92897b6ec6d1568c811dce88d0e12525c6d80fdf2d5fe75c4ef15"
LICENSE_URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/LICENSE"
LICENSE_SHA256 = "26df535d2169e286f42e66fe216c4d583de613ab1092c7e7672641f5a8ebc99f"
DATASET = "analoggym"
SOURCE_ID = source_identifier(SourceOrigin.CODA_TEAM, DATASET, "amp-ldo", None)
VERSION = "2026.12.28.1"
GRADE_SCRIPT = grade_script(HERE / "grade.py", *shipped_files(HERE, "sizing.py"))
GRADER_TIMEOUT = 1800.0
SIMULATION_DIRECTORY = "RGNN_RL/simulations"


@dataclass(frozen=True)
class Topology:
    """One released open-sky130 circuit with its testbench and the measurement files it writes."""

    name: str
    netlist: str
    testbench: str
    variables: str
    measurements: tuple[str, ...]
    specs: tuple[sizing.Spec, ...]


AMPLIFIER_SPECS = (
    sizing.Spec("gain_db", "min", 60.0, "dB"),
    sizing.Spec("ugbw_hz", "min", 10e6, "Hz"),
    sizing.Spec("phase_margin_deg", "min", 60.0, "degrees"),
    sizing.Spec("psrr_db", "min", 60.0, "dB"),
    sizing.Spec("power_mw", "max", 1.0, "mW"),
)
LDO_SPECS = (
    sizing.Spec("gain_db", "min", 40.0, "dB"),
    sizing.Spec("ugbw_hz", "min", 1e6, "Hz"),
    sizing.Spec("phase_margin_deg", "min", 60.0, "degrees"),
    sizing.Spec("psrr_db", "min", 40.0, "dB"),
    sizing.Spec("power_mw", "max", 10.0, "mW"),
    sizing.Spec("dropout_v", "max", 0.3, "V"),
)
TOPOLOGIES = (
    Topology(
        "amp",
        f"{SIMULATION_DIRECTORY}/AMP_NMCF_Pin_3_HSPICE_130.txt",
        f"{SIMULATION_DIRECTORY}/AMP_NMCF_ACDC.cir",
        f"{SIMULATION_DIRECTORY}/AMP_NMCF_vars.spice",
        (
            "AMP_NMCF_ACDC_AC",
            "AMP_NMCF_ACDC_GBW_PM",
            "AMP_NMCF_ACDC_DC",
        ),
        AMPLIFIER_SPECS,
    ),
    Topology(
        "ldo",
        f"{SIMULATION_DIRECTORY}/LDO_TB.txt",
        f"{SIMULATION_DIRECTORY}/LDO_TB_ACDC.cir",
        f"{SIMULATION_DIRECTORY}/LDO_TB_vars.spice",
        (
            "LDO_TB_Vdrop_maxload",
            "LDO_TB_ACDC_LR_Power_vos",
            "LDO_TB_ACDC_PSRR_dcgain_maxload",
            "LDO_TB_ACDC_GBW_PM_maxload",
        ),
        LDO_SPECS,
    ),
)


def license_receipt() -> LicenseReceipt:
    """The repository's BSD-3-Clause LICENSE at the pinned commit."""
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
                license_ids=["bsd-3-clause"],
                quoted_lines=["BSD 3-Clause License", "Copyright (c) 2024, CODA-Team"],
            )
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def _files(archive: StoragePath, names: tuple[str, ...]) -> dict[str, str]:
    found: dict[str, str] = {}
    with archive.open("rb") as handle, tarfile.open(fileobj=handle, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = member.name.split("/", 1)[-1]
            if name in names:
                extracted = tar.extractfile(member)
                assert extracted is not None
                found[name] = extracted.read().decode("utf-8")
                if len(found) == len(names):
                    break
    missing = sorted(set(names) - set(found))
    if missing:
        raise ValueError(f"The released archive has no {missing}")
    return found


def read_archive(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Yield one row per released open-sky130 topology."""
    names = tuple(name for topology in TOPOLOGIES for name in (topology.netlist, topology.testbench, topology.variables))
    files = _files(path, names)
    for topology in TOPOLOGIES:
        variables = sizing.parse_variables(files[topology.variables])
        yield {
            "topology": topology.name,
            "netlist": files[topology.netlist],
            "testbench": files[topology.testbench],
            "variables": [{"name": item.name, "value": item.value, "kind": item.kind} for item in variables],
            "oracle": {item.name: item.value for item in variables},
            "specs": [
                {"name": spec.name, "kind": spec.kind, "target": spec.target, "unit": spec.unit}
                for spec in topology.specs
            ],
            "measurements": list(topology.measurements),
            "pdk_root": CHIP_PDK_ROOT,
        }


def _unit_of(kind: str) -> str:
    return {"multiplier": "multiplicity", "dimension": "microns"}.get(kind, "amperes")


def _prompt(payload: dict[str, Any]) -> str:
    variables = "\n".join(
        f"- `{item['name']}` ({_unit_of(item['kind'])}): released value {item['value']:.6g}"
        for item in payload["variables"]
    )
    specs = "\n".join(
        f"- `{spec['name']}` {'at least' if spec['kind'] == 'min' else 'at most'} {spec['target']:.6g} {spec['unit']}"
        for spec in payload["specs"]
    )
    return f"""Size the released AnalogGym `{payload["topology"]}` circuit on the open sky130 kit.

The released circuit netlist is at `/app/circuit.txt`, its starting variable values are at
`/app/vars.spice`, and its ngspice AC/DC testbench is at `/app/tb.cir`. The sky130 ngspice models
are installed under `$PDK_ROOT` (`/opt/pdk`).

The circuit is simulated with ngspice at 1.8 V with the released AC/DC testbench. Write
`/app/sizes.json` as a JSON object naming every design variable:

{variables}

A width or length must be 0.15-100 um, a device multiplicity 1-2000, and the bias current 1 nA-10 mA.
The simulation must meet these specifications:

{specs}

Each specification scores its target-attainment ratio (`measured / target` for at-least specs,
`target / measured` for at-most specs, capped at 1), and the reward is their mean. A sizing whose
simulation fails, or that omits or misnames a variable, scores 0.
"""


def convert(row: RawRow, context: ConversionContext) -> TaskCompendiumSpec | ImportRejection:
    payload = dict(row.data)
    topology = str(payload.get("topology") or "")
    if topology not in {item.name for item in TOPOLOGIES}:
        return source_defect("unknown_topology", f"archive row names {topology!r}")
    environment = required_grader_environment(context)
    grader = grading.workspace_grader(GRADER_TIMEOUT)
    return TaskCompendiumSpec(
        id=f"{DATASET}--{topology}",
        context=ConversationInput(events=(TextMessage(role="user", content=_prompt(payload)),)),
        environment_requirements=environment,
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=grader,
        source=row.source,
        resources=ResourceGroups(
            worker=(
                inline_resource("circuit.txt", payload["netlist"].encode("utf-8")),
                inline_resource(
                    "tb.cir",
                    sizing.rewrite_testbench(
                        payload["testbench"],
                        "circuit.txt",
                        "vars.spice",
                        pdk_ngspice=f"{CHIP_PDK_ROOT}/sky130A/libs.tech/ngspice",
                    ).encode("utf-8"),
                ),
                inline_resource("vars.spice", sizing.render_variables(payload["oracle"]).encode("utf-8")),
            ),
            verifier=(
                *GRADE_SCRIPT,
                inline_resource("config.json", grading.json_bytes(payload)),
            ),
        ),
        tags=("rlvr", "single-turn", "chip-layout", "analog-sizing", topology),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.CODA_TEAM,
                upstream_dataset=DATASET,
                upstream_name=REPO,
                subset="amp-ldo",
                build_path="AnalogGym open-sky130 AMP and LDO intake",
                family="chip-layout",
                tags=("rlvr", "single-turn", "chip-layout", "analog-sizing", "license:bsd-3-clause"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "The two AnalogGym circuits with a released ngspice testbench and sky130 models: the "
                    "Leung_NMCF amplifier and the Basic_LDO. Each task ships the released netlist, testbench "
                    "and design variables, and is graded by re-simulating the submitted sizing and reading "
                    "the measurement files the released .control block writes (gain, unity-gain bandwidth, "
                    "phase margin, PSRR, power, and dropout for the LDO). The Spectre/HSPICE and closed-PDK "
                    "topologies are not ingested: they cannot run on the open sky130 kit."
                ),
            ),
            config=CurationRecipe(
                name="analoggym-amp-ldo",
                source=UrlSource(ARCHIVE_URL, ARCHIVE_SHA256, FILENAME, SourceFormat.GENERATED, read=read_archive),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                grader=CHIP_LAYOUT_ENVIRONMENT,
            ),
        )
    ]
