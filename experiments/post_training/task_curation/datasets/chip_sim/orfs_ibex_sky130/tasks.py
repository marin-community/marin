# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""PPA optimization tasks over the ibex blocks OpenROAD-flow-scripts carries on sky130hd.

Each task fixes one ibex block, a clock period and the sky130hd platform, and asks for the ORFS flow
configuration and constraints that place and route it. The grader runs the installed flow through
route, finish, DRC and LVS, restores the block's RTL from the image so the circuit's function cannot
change, and scores the run's worst slack, cell area and total power against the task's targets. The
design sources come from the ORFS pin the grader image builds.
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

from experiments.post_training.task_curation.datasets.chip_sim.orfs_ibex_sky130 import flow
from experiments.post_training.task_curation.datasets.environments import CHIP_LAYOUT_ENVIRONMENT
from experiments.post_training.task_curation.pipeline import CurationRecipe, UrlSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

HERE = Path(__file__).parent
REPO = "The-OpenROAD-Project/OpenROAD-flow-scripts"
COMMIT = "20253ba8421cf2d9e57001da128d8b7e37b40468"
FILENAME = "openroad-flow-scripts-20253ba8.tar.gz"
ARCHIVE_URL = f"https://codeload.github.com/{REPO}/tar.gz/{COMMIT}"
ARCHIVE_SHA256 = "15aa23f3e00f0962db28685929654f21083567dbbbfd2313ebc458b34d776a4a"
BSD_LICENSE_URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/LICENSE_BUILD_RUN_SCRIPTS"
BSD_LICENSE_SHA256 = "fae0db7a4c00c3125f037e5818e8cd0c8aa5c67fff2e8c558312068e9f2d1592"
IBEX_LICENSE_URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/flow/designs/src/ibex_sv/LICENSE"
IBEX_LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
DATASET = "OpenROAD-flow-scripts"
SOURCE_ID = source_identifier(SourceOrigin.OPENROAD_PROJECT, DATASET, "ibex-sky130", None)
VERSION = "2026.12.28.1"
PLATFORM = "sky130hd"
SOURCE_TREE = "flow/designs/src/ibex_sv"
GRADE_SCRIPT = grade_script(HERE / "grade.py", *shipped_files(HERE, "flow.py"))
GRADER_TIMEOUT = 7200.0
DESIGN_DIRECTORY = flow.DESIGN_DIRECTORY
REWARD = (
    f"{flow.TIMING_WEIGHT} x timing + {flow.AREA_WEIGHT} x area + {flow.POWER_WEIGHT} x power, "
    "0 unless the flow finishes with clean DRC and LVS"
)

CONFIG_MK = """export DESIGN_NAME = {design_name}
export DESIGN_NICKNAME = {directory}
export PLATFORM    = {platform}

export VERILOG_FILES = $(sort $(wildcard $(DESIGN_HOME)/src/ibex_sv/*.sv)) \\
    $(DESIGN_HOME)/src/ibex_sv/syn/rtl/prim_clock_gating.v
export VERILOG_INCLUDE_DIRS = $(DESIGN_HOME)/src/ibex_sv/vendor/lowrisc_ip/prim/rtl/
export SYNTH_HDL_FRONTEND = slang
export SDC_FILE = $(DESIGN_HOME)/$(PLATFORM)/{directory}/constraint.sdc

export CORE_UTILIZATION = 40
export PLACE_DENSITY_LB_ADDON = 0.20
export TNS_END_PERCENT = 100
"""

CONSTRAINT_SDC = """create_clock -name clk -period {period} [get_ports clk_i]
set_input_delay 0.5 -clock clk [remove_from_collection [all_inputs] [get_ports clk_i]]
set_output_delay 0.5 -clock clk [all_outputs]
set_driving_cell -lib_cell sky130_fd_sc_hd__buf_2 -pin Z [remove_from_collection [all_inputs] [get_ports clk_i]]
set_load 0.05 [all_outputs]
"""


@dataclass(frozen=True)
class Block:
    """One ibex block, its clock period, and the PPA the reference flow run reaches."""

    key: str
    design_name: str
    period_ns: float
    targets: dict[str, float]
    notes: str


BLOCKS = (
    Block(
        "counter",
        "ibex_counter",
        4.0,
        {"area_um2": 0.0, "power_mw": 0.0},
        "the ibex performance counter: small, sequential, and routed in minutes",
    ),
    Block(
        "multdiv_fast",
        "ibex_multdiv_fast",
        10.0,
        {"area_um2": 0.0, "power_mw": 0.0},
        "the ibex fast multiply/divide datapath: the family's largest realistic grade",
    ),
)


def license_receipt() -> LicenseReceipt:
    """ORFS' BSD-3-Clause build/run scripts and the Apache-2.0 ibex sources they carry."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=FILENAME,
        revision=ARCHIVE_SHA256,
        resolved_at="2026-12-28T06:30:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=BSD_LICENSE_URL,
                kind="licence_file",
                sha256=BSD_LICENSE_SHA256,
                license_ids=["bsd-3-clause"],
                quoted_lines=["BSD 3-Clause License"],
            ),
            LicenseEvidence(
                url=IBEX_LICENSE_URL,
                kind="licence_file",
                sha256=IBEX_LICENSE_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["Apache License", "Version 2.0, January 2004"],
            ),
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def _design_sources(archive: StoragePath) -> set[str]:
    """The ibex_sv file names the pinned archive carries under the flow's source tree."""
    prefix = f"{SOURCE_TREE}/"
    names: set[str] = set()
    with TemporaryDirectory(prefix="orfs-") as _root:
        with archive.open("rb") as handle, tarfile.open(fileobj=handle, mode="r|gz") as tar:
            for member in tar:
                relative = member.name.split("/", 1)[-1]
                if member.isfile() and relative.startswith(prefix):
                    names.add(relative.removeprefix(prefix))
    if not names:
        raise ValueError(f"The pinned ORFS archive has no {SOURCE_TREE} sources")
    return names


def read_archive(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Yield one row per ibex block, after checking the archive carries its RTL."""
    sources = _design_sources(path)
    for block in BLOCKS:
        if f"{block.design_name}.sv" not in sources:
            raise ValueError(f"The pinned ORFS archive carries no {block.design_name}.sv")
        yield {
            "block": block.key,
            "design_name": block.design_name,
            "period_ns": block.period_ns,
            "platform": PLATFORM,
            "config_mk": CONFIG_MK.format(design_name=block.design_name, platform=PLATFORM, directory=DESIGN_DIRECTORY),
            "constraint_sdc": CONSTRAINT_SDC.format(period=block.period_ns),
            "targets": block.targets,
            "notes": block.notes,
        }


def _prompt(payload: dict[str, Any]) -> str:
    return f"""Place and route the ibex `{payload["design_name"]}` block on the sky130hd platform.

The toolchain is installed at `/opt/orfs` with the sky130 kit at `/opt/pdk`. The block's RTL, the
platform files and the flow are already there, and `{SOURCE_TREE}` holds the ibex sources. The task's
starting configuration is

```make
{payload["config_mk"]}```

with this SDC for a {payload["period_ns"]} ns clock:

```tcl
{payload["constraint_sdc"]}```

Write `/app/design/config.mk` and `/app/design/constraint.sdc` with the flow configuration and
constraints you want graded. The design's RTL is restored from the image before the run, so only the
configuration and constraints change: choose utilization, placement density, repair and timing-repair
settings, routing options and clock constraints.

The grader runs `make finish drc lvs` on your configuration. The design must finish with route and
finish reports, zero DRC violations and a unique LVS match; a run that fails any of those scores 0.
A finished run is scored on:

- timing: full credit at non-negative worst slack, degrading to 0 at {0.2 * payload["period_ns"]:.2f} ns
  of negative slack ({REWARD}),
- cell area against {payload["targets"]["area_um2"]:.0f} um^2,
- total power against {payload["targets"]["power_mw"]:.2f} mW.

{payload["notes"]}
"""


def _json(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")


def convert(row: RawRow, context: ConversionContext) -> TaskCompendiumSpec | ImportRejection:
    payload = dict(row.data)
    block = str(payload.get("block") or "")
    if block not in {item.key for item in BLOCKS}:
        return source_defect("unknown_block", f"archive row names {block!r}")
    if not payload.get("targets"):
        return source_defect("uncalibrated_block", f"{block} has no PPA targets")
    environment = required_grader_environment(context)
    grader = ScriptGrader(
        argv=("python3", "/tests/grade.py"),
        cwd="/",
        placement=AgentMachine(),
        answer_path=None,
        timeout=GRADER_TIMEOUT,
    )
    return TaskCompendiumSpec(
        id=f"{DATASET}--ibex-{block}",
        context=ConversationInput(events=(TextMessage(role="user", content=_prompt(payload)),)),
        environment_requirements=environment,
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=grader,
        source=row.source,
        resources=ResourceGroups(
            worker=(inline_resource("design.json", _json(payload)),),
            verifier=(*GRADE_SCRIPT, inline_resource("config.json", _json(payload))),
        ),
        tags=("rlvr", "single-turn", "chip-layout", "physical-design", "openroad", block),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.OPENROAD_PROJECT,
                upstream_dataset=DATASET,
                upstream_name=REPO,
                subset="ibex-sky130",
                build_path="ORFS ibex sky130hd PPA intake",
                family="chip-layout",
                tags=(
                    "rlvr",
                    "single-turn",
                    "chip-layout",
                    "physical-design",
                    "license:bsd-3-clause",
                    "license:apache-2.0",
                ),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "PPA optimization of two ibex blocks through OpenROAD-flow-scripts on sky130hd: "
                    "ibex_counter at a 4 ns clock and ibex_multdiv_fast at 10 ns. Each task ships the flow "
                    "configuration and SDC, and the grader re-runs the flow with the submitted configuration "
                    "(RTL restored from the image), requires a finished route with zero DRC violations and a "
                    "unique LVS match, and scores worst slack, cell area and total power. The full ibex_core "
                    "design is not ingested: one place-and-route pass exceeds a grade's time budget."
                ),
            ),
            config=CurationRecipe(
                name="orfs-ibex-sky130",
                source=UrlSource(ARCHIVE_URL, ARCHIVE_SHA256, FILENAME, SourceFormat.GENERATED, read=read_archive),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                grader=CHIP_LAYOUT_ENVIRONMENT,
            ),
        )
    ]
