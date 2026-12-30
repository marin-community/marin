# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The three chip-layout source declarations, their generators and their grader contracts."""

import io
import json
import tarfile
from pathlib import Path

import pytest
from finestore.rl.licenses import LicenseClass, check_license
from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import CommandSemantics
from taskcompendium.models import EnvironmentRequirements, Source
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.chip_sim.analoggym_amp_ldo import sizing
from experiments.post_training.task_curation.datasets.chip_sim.analoggym_amp_ldo import tasks as analoggym
from experiments.post_training.task_curation.datasets.chip_sim.circuit_training import placement
from experiments.post_training.task_curation.datasets.chip_sim.circuit_training import tasks as circuit_training
from experiments.post_training.task_curation.datasets.chip_sim.orfs_ibex_sky130 import flow
from experiments.post_training.task_curation.datasets.chip_sim.orfs_ibex_sky130 import tasks as orfs

IMAGE = "ghcr.io/marin-community/rollout-images@sha256:" + "0" * 64
ENVIRONMENT = EnvironmentRequirements(docker_image=IMAGE, command_semantics=CommandSemantics.LINUX_PROCESS)
CONTEXT = ConversionContext({}, ENVIRONMENT)
ROW = Source(dataset="pinned", revision="1", row="0", importer_revision="1")
MODULES = (orfs, circuit_training, analoggym)


def _tarball(tmp_path: Path, name: str, files: dict[str, str]) -> StoragePath:
    path = tmp_path / name
    with tarfile.open(path, "w:gz") as tar:
        for member, text in files.items():
            data = text.encode("utf-8")
            info = tarfile.TarInfo(f"pinned-archive/{member}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return StoragePath(str(path))


def _netlist(names: list[str], nets: list[tuple[str, str]] | None = None) -> str:
    """A released-shaped netlist: one macro and pin per name, and the driver ``input`` entries."""
    links = nets if nets is not None else [(names[index - 1], names[index]) for index in range(1, len(names))]
    edges = {sink: driver for driver, sink in links}
    nodes = []
    for name in names:
        nodes.append(
            f"""node {{
  name: "{name}"
  attr {{ key: "type" value {{ placeholder: "macro" }} }}
  attr {{ key: "width" value {{ f: 20 }} }}
  attr {{ key: "height" value {{ f: 20 }} }}
  attr {{ key: "x" value {{ f: 0 }} }}
  attr {{ key: "y" value {{ f: 0 }} }}
}}"""
        )
        driver = edges.get(name)
        input_line = f'  input: "{driver}/P"\n' if driver else ""
        nodes.append(
            f"""node {{
  name: "{name}/P"
{input_line}  attr {{ key: "type" value {{ placeholder: "macro_pin" }} }}
  attr {{ key: "macro_name" value {{ placeholder: "{name}" }} }}
  attr {{ key: "x_offset" value {{ f: -10 }} }}
  attr {{ key: "y_offset" value {{ f: 0 }} }}
}}"""
        )
    return "# FP bbox: {0.0 0.0} {200.0 200.0}\n" + "\n".join(nodes) + "\n"


def test_every_source_is_a_permissive_train_declaration_over_the_layout_image():
    for module in MODULES:
        (source,) = module.sources()
        receipt = source.info.license_receipt
        assert receipt is not None
        assert receipt.classification is LicenseClass.PERMISSIVE
        assert check_license(receipt).verdict.name == "PASS"
        source.require_license()
        assert source.config is not None
        assert source.config.intended_use is IntendedUse.TRAIN
        assert source.config.version


def test_a_macro_placement_is_legal_bounded_and_improves_on_the_shelf_packing():
    netlist = placement.read_netlist(
        _netlist(["A", "B", "C", "D", "E", "F"], [("A", "D"), ("D", "B"), ("B", "E"), ("E", "C"), ("C", "F")]), "toy"
    )
    assert [macro.name for macro in netlist.macros] == ["A", "B", "C", "D", "E", "F"]
    shelf = placement.shelf_placement(netlist)
    reference = placement.reference_placement(netlist)
    baseline = placement.cost(netlist, shelf).total
    target = placement.cost(netlist, reference).total
    assert target < baseline
    assert placement.reward(target, baseline, target) == pytest.approx(1.0)
    assert placement.reward(baseline, baseline, target) == pytest.approx(0.0)
    assert placement.reward(baseline * 2, baseline, target) == pytest.approx(0.0)
    resubmitted = placement.parse_placement(placement.reference_csv(reference), netlist)
    assert placement.cost(netlist, resubmitted).total == pytest.approx(target, rel=1e-4)


def test_a_placement_with_a_missing_or_overlapping_macro_is_rejected():
    netlist = placement.read_netlist(_netlist(["A", "B"]), "toy")
    with pytest.raises(placement.NetlistError, match="not placed"):
        placement.parse_placement("name,x,y\nA,0,0\n", netlist)
    with pytest.raises(placement.NetlistError, match="non-finite"):
        placement.parse_placement("name,x,y\nA,nan,0\nB,20,0\n", netlist)
    with pytest.raises(placement.NetlistError, match="non-finite"):
        placement.parse_placement("name,x,y\nA,inf,0\nB,20,0\n", netlist)
    with pytest.raises(placement.NetlistError, match="overlap"):
        placement.cost(netlist, placement.parse_placement("name,x,y\nA,10,10\nB,10,10\n", netlist))
    with pytest.raises(placement.NetlistError, match="outside the canvas"):
        placement.cost(netlist, placement.parse_placement("name,x,y\nA,190,190\nB,0,0\n", netlist))


def test_the_placement_generator_ships_three_objectives_from_the_released_netlist(tmp_path):
    netlist = _netlist(["A", "B", "C", "D"], [("A", "D"), ("D", "B"), ("B", "C")])
    archive = _tarball(tmp_path, "circuit_training.tar.gz", {circuit_training.NETLIST: netlist})
    rows = list(circuit_training.read_archive(archive, CONTEXT))
    assert [row["objective"] for row in rows] == ["wirelength", "congestion", "density"]
    for row in rows:
        assert row["baseline"] > row["target"]
        assert row["ports"] == []
        task = circuit_training.convert(RawRow(id="0", source=ROW, data=row), CONTEXT)
        assert not isinstance(task, ImportRejection)
        assert task.grader.placement.kind == "agent_machine"
        assert any(resource.path == "config.json" for resource in task.resources.verifier)
        assert "placement.csv" in task.context.events[0].content


def test_a_stateless_sizing_is_rejected_with_its_reason():
    variables = sizing.parse_variables(".param W_A=1.0 L_A=0.5 M_A=3")
    with pytest.raises(sizing.SizingError, match="omits"):
        sizing.validate_sizing(json.dumps({"W_A": 1.0}), variables)
    with pytest.raises(sizing.SizingError, match="not a design variable"):
        sizing.validate_sizing(json.dumps({"W_A": 1.0, "L_A": 0.5, "M_A": 3, "W_B": 1.0}), variables)
    with pytest.raises(sizing.SizingError, match="between"):
        sizing.validate_sizing(json.dumps({"W_A": 0.01, "L_A": 0.5, "M_A": 3}), variables)
    values = sizing.validate_sizing(json.dumps({"W_A": 1.0, "L_A": 0.5, "M_A": 2.6}), variables)
    assert values["M_A"] == 3
    assert sizing.render_variables({"W_A": 1.5}) == ".param W_A=1.5\n"


def test_the_released_testbench_is_pointed_at_the_grader_files_and_kit():
    released = (
        "Test OpAmp\n"
        ".include ../simulations/AMP_NMCF_Pin_3_HSPICE_130.txt\n"
        ".include ../mosfet_model/sky130_pdk/libs.tech/ngspice/corners/tt.spice\n"
        ".include ../simulations/AMP_NMCF_vars.spice\n"
        ".include ../simulations/AMP_NMCF_dev_params.spice\n"
        ".control\nop\n.endc\n.end\n"
    )
    rewritten = sizing.rewrite_testbench(released, "circuit.txt", "vars.spice")
    assert ".include circuit.txt" in rewritten
    assert ".include vars.spice" in rewritten
    assert "../mosfet_model/sky130_pdk" in rewritten
    assert "dev_params" not in rewritten
    assert ".control\nop\n.endc" in rewritten
    worker_tb = sizing.rewrite_testbench(released, "circuit.txt", "vars.spice", "/opt/pdk/sky130A/libs.tech/ngspice")
    assert ".include /opt/pdk/sky130A/libs.tech/ngspice/corners/tt.spice" in worker_tb


def test_the_released_measurement_files_give_the_graded_specifications():
    amp = sizing.read_measurements(
        "amp",
        {
            "AMP_NMCF_ACDC_AC": "0.1 60 0.1 -45 0.1 -45 0.1 -62\n",
            "AMP_NMCF_ACDC_GBW_PM": "0.1 1.2e7 0.1 -118\n",
            "AMP_NMCF_ACDC_DC": "0.1 0.2 0.1 2e-3 0.1 1e-4\n",
        },
    )
    assert amp["gain_db"] == pytest.approx(62)
    assert amp["ugbw_hz"] == pytest.approx(1.2e7)
    assert amp["phase_margin_deg"] == pytest.approx(62)
    assert amp["psrr_db"] == pytest.approx(45)
    assert amp["power_mw"] == pytest.approx(2e-3)
    ldo = sizing.read_measurements(
        "ldo",
        {
            "LDO_TB_ACDC_PSRR_dcgain_maxload": "0.1 -41 0.1 38\n",
            "LDO_TB_ACDC_GBW_PM_maxload": "0.1 2.5e6 0.1 -130\n",
            "LDO_TB_ACDC_LR_Power_vos": "0.1 0.5 0.1 4e-3 0.1 4e-3 0.1 1e-3 0.1 2e-3\n",
            "LDO_TB_Vdrop_maxload": "1.5 1.59\n1.6 1.6\n1.7 1.7\n1.8 1.8\n1.9 1.9\n",
        },
    )
    assert ldo["dropout_v"] == pytest.approx(0.0)
    assert ldo["power_mw"] == pytest.approx(4.0)
    with pytest.raises(sizing.SizingError, match="did not write"):
        sizing.read_measurements("amp", {})


def test_each_specification_scores_the_ratio_of_measured_to_target():
    specs = (sizing.Spec("gain_db", "min", 60.0, "dB"), sizing.Spec("power_mw", "max", 1.0, "mW"))
    reward, ratios = sizing.score({"gain_db": 60.0, "power_mw": 0.5}, specs)
    assert reward == pytest.approx(1.0)
    reward, ratios = sizing.score({"gain_db": 30.0, "power_mw": 2.0}, specs)
    assert ratios == {"gain_db": 0.5, "power_mw": 0.5}
    assert reward == pytest.approx(0.5)
    reward, _ = sizing.score({"gain_db": 30.0}, specs)
    assert reward == pytest.approx(0.25)


def test_the_analoggym_generator_keeps_only_the_open_sky130_topologies(tmp_path):
    netlist = ".subckt Leung_NMCF_Pin_3 gnda vdda vinn vinp vout Ib\n.ends\n"
    files = {
        f"{analoggym.SIMULATION_DIRECTORY}/AMP_NMCF_Pin_3_HSPICE_130.txt": netlist,
        f"{analoggym.SIMULATION_DIRECTORY}/AMP_NMCF_ACDC.cir": (
            ".include ../simulations/AMP_NMCF_Pin_3_HSPICE_130.txt\n.end\n"
        ),
        f"{analoggym.SIMULATION_DIRECTORY}/AMP_NMCF_vars.spice": ".param W_A=1.0 L_A=0.5 M_A=3\n",
        f"{analoggym.SIMULATION_DIRECTORY}/LDO_TB.txt": netlist,
        f"{analoggym.SIMULATION_DIRECTORY}/LDO_TB_ACDC.cir": ".include ../simulations/LDO_TB.txt\n.end\n",
        f"{analoggym.SIMULATION_DIRECTORY}/LDO_TB_vars.spice": ".param W_A=1.0 L_A=0.5 M_A=3\n",
    }
    rows = list(analoggym.read_archive(_tarball(tmp_path, "analoggym.tar.gz", files), CONTEXT))
    assert [row["topology"] for row in rows] == ["amp", "ldo"]
    assert {spec["name"] for spec in rows[0]["specs"]} == {
        "gain_db",
        "ugbw_hz",
        "phase_margin_deg",
        "psrr_db",
        "power_mw",
    }
    assert "dropout_v" in {spec["name"] for spec in rows[1]["specs"]}
    task = analoggym.convert(RawRow(id="0", source=ROW, data=rows[0]), CONTEXT)
    assert not isinstance(task, ImportRejection)
    assert {resource.path for resource in task.resources.worker} == {"circuit.txt", "tb.cir", "vars.spice"}
    assert "/app/circuit.txt" in task.context.events[0].content
    assert "spectre" not in rows[0]["testbench"].lower()
    assert {row["topology"] for row in rows} == {"amp", "ldo"}


def test_the_orfs_generator_requires_each_block_source_in_the_pinned_archive(tmp_path):
    files = {
        f"flow/designs/src/ibex_sv/{block}.sv": "module x; endmodule\n"
        for block in ("ibex_counter", "ibex_multdiv_fast")
    }
    rows = list(orfs.read_archive(_tarball(tmp_path, "orfs.tar.gz", files), CONTEXT))
    assert [row["block"] for row in rows] == ["counter", "multdiv_fast"]
    assert "export DESIGN_NAME = ibex_counter" in rows[0]["config_mk"]
    assert "create_clock -name clk -period 10.0" in rows[1]["constraint_sdc"]
    with pytest.raises(ValueError, match=r"ibex_counter\.sv"):
        list(orfs.read_archive(_tarball(tmp_path, "sparse.tar.gz", {"flow/designs/src/ibex_sv/other.sv": ""}), CONTEXT))


def test_the_orfs_converter_refuses_a_block_without_measured_targets():
    payload = {
        "block": "counter",
        "design_name": "ibex_counter",
        "period_ns": 4.0,
        "platform": "sky130hd",
        "config_mk": "export DESIGN_NAME = ibex_counter\n",
        "constraint_sdc": "create_clock -name clk -period 4.0 [get_ports clk_i]\n",
        "targets": {},
        "notes": "",
    }
    rejection = orfs.convert(RawRow(id="0", source=ROW, data=payload), CONTEXT)
    assert isinstance(rejection, ImportRejection)
    payload["targets"] = {"area_um2": 1000.0, "power_mw": 1.0}
    task = orfs.convert(RawRow(id="0", source=ROW, data=payload), CONTEXT)
    assert not isinstance(task, ImportRejection)
    assert any(resource.path == "design.json" for resource in task.resources.worker)
    assert "/app/design/config.mk" in task.context.events[0].content


def test_a_finished_flow_is_scored_on_slack_area_and_power_and_fails_without_drc_and_lvs():
    log = """
report_worst_slack -max: -0.20
worst slack max -0.20
tns max -1.20
Design area 1000.00 u^2 40% utilization.
Total power 1.0e-03 Watts
"""
    metrics = flow.final_metrics(log)
    assert metrics == {"wns_ns": -0.2, "tns_ns": -1.2, "area_um2": 1000.0, "power_mw": 1.0}
    reward, ratios = flow.score(metrics, {"area_um2": 1000.0, "power_mw": 1.0}, 4.0)
    assert ratios == {"timing": pytest.approx(0.75), "area": 1.0, "power": 1.0}
    assert reward == pytest.approx(0.6 * 0.75 + 0.25 + 0.15)
    assert flow.drc_violations("<report><items><item/><item/></items></report>") == 2
    assert flow.lvs_matches("Result: Circuits match uniquely.")
    assert not flow.lvs_matches("Result: Netlists do not match.")
    with pytest.raises(flow.FlowError):
        flow.final_metrics("no summary here")


def test_orfs_submission_keeps_block_and_clock_invariants_fixed():
    golden_mk = orfs.CONFIG_MK.format(design_name="ibex_counter", platform="sky130hd", directory=flow.DESIGN_DIRECTORY)
    golden_sdc = orfs.CONSTRAINT_SDC.format(period=4.0)

    tuned = flow.sanitize_config_mk(golden_mk.replace("CORE_UTILIZATION = 40", "CORE_UTILIZATION = 55"), golden_mk)
    assert "export DESIGN_NAME = ibex_counter" in tuned
    assert "export CORE_UTILIZATION = 55" in tuned

    tuning_only = flow.sanitize_config_mk("export CORE_UTILIZATION = 55\n", golden_mk)
    assert "export DESIGN_NAME = ibex_counter" in tuning_only
    assert "export CORE_UTILIZATION = 55" in tuning_only

    with pytest.raises(flow.FlowError, match="invariant DESIGN_NAME"):
        flow.sanitize_config_mk(golden_mk.replace("ibex_counter", "other_block"), golden_mk)
    with pytest.raises(flow.FlowError, match="invariant VERILOG_FILES"):
        flow.sanitize_config_mk("export VERILOG_FILES = /tmp/trivial.v\n", golden_mk)
    with pytest.raises(flow.FlowError, match="disallowed syntax"):
        flow.sanitize_config_mk("export CORE_UTILIZATION = $(shell echo 40)\n", golden_mk)
    with pytest.raises(flow.FlowError, match="SKIP_DRC"):
        flow.sanitize_config_mk("export SKIP_DRC = 1\n", golden_mk)

    assert flow.validate_constraint_sdc(golden_sdc, 4.0) == golden_sdc
    with pytest.raises(flow.FlowError, match=r"must stay at 4\.0 ns"):
        flow.validate_constraint_sdc(golden_sdc.replace("-period 4.0", "-period 10.0"), 4.0)
    with pytest.raises(flow.FlowError, match="not allowed"):
        flow.validate_constraint_sdc(golden_sdc + "set_false_path -from [all_inputs]\n", 4.0)
    with pytest.raises(flow.FlowError, match="may not relax"):
        flow.validate_constraint_sdc(golden_sdc.replace("set_input_delay 0.5", "set_input_delay 0.0"), 4.0)
    with pytest.raises(flow.FlowError, match="exactly once"):
        flow.validate_constraint_sdc("set_load 0.05 [all_outputs]\n", 4.0)
