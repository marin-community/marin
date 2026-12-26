# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from finestore.rl.licenses import LicenseCheckVerdict, check_license
from taskcompendium.models import Source
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow

from experiments.post_training.task_curation.datasets import silicon_gym
from experiments.post_training.task_curation.datasets import silicon_gym_grade as grade
from experiments.post_training.task_curation.datasets.silicon_gym import sources

ROW_SOURCE = Source(dataset="silicon-evol/SiliconGym-Data", revision="1", row="0", importer_revision="1")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _design(root: Path, name: str) -> Path:
    design = root / name
    instance = design / "subdesigns" / "top" / "tasks" / "rtl" / "instances" / "reference"
    _write(instance / "agent-files" / "task.md", "# Task\n\nWrite exactly one file, `rtl/FSM.v`.\n")
    _write(
        instance / "agent-interface.yaml",
        "sources:\n- guest_path: /source/flow\n  relative_path: flow\n",
    )
    _write(design / "assets" / "flow" / "report.txt", "report")
    return design


def test_license_receipt_admits_only_the_permissive_families():
    receipt = sources()[0].info.license_receipt
    assert receipt is not None
    assert set(receipt.license_ids) == {"cc-by-sa-4.0", "apache-2.0", "cc-by-4.0", "mit"}
    assert check_license(receipt).verdict is LicenseCheckVerdict.PASS


def test_archive_rows_keep_permissive_families_stage_sources_and_drop_nvdla(tmp_path):
    root = tmp_path / "designs"
    _design(root, "alwaysblock1")
    _design(root, "nvdla")
    rows = list(silicon_gym._iter_design_rows(root))
    assert [row["design"] for row in rows] == ["alwaysblock1"]
    row = rows[0]
    assert row["payload"] == {"lang": "compile", "module": None, "path": "rtl/FSM.v"}
    paths = {resource["path"]: resource["data"] for resource in row["resources"]}
    assert paths["source/flow/report.txt"] == b"report"
    assert "task/candidate-interface.yaml" in paths

    raw = RawRow(id="0", source=ROW_SOURCE, data=row)
    task = silicon_gym.convert(raw, ConversionContext({}, None))
    assert task.id == row["id"]
    assert any(resource.path == "source/flow/report.txt" for resource in task.resources.worker)


def test_codev_reference_preserves_reset_sync_metadata(tmp_path):
    design = tmp_path / "codev-1"
    reference = design / "snapshots" / "original" / "assets" / "references.json"
    document = {
        "references": [
            {
                "code": "module top(input clk, input rst); endmodule",
                "input_port_width": {"batches": [[["clk", 1], ["rst", 1]]]},
                "output_port_width": {"batches": [[["out", 4]]]},
                "clock_port_polarity": {"batches": [[["clk", 1]]]},
                "reset_port_polarity_sync": {"batches": [[["rst", 1, True]]]},
            }
        ]
    }
    _write(reference, json.dumps(document))
    instance = design / "subdesigns" / "top" / "tasks" / "rtl" / "instances" / "default"
    _write(instance / "agent-files" / "prompt.json", json.dumps([{"role": "user", "content": "Solve."}]))
    row = next(iter(silicon_gym._iter_design_rows(tmp_path)))
    assert row["payload"]["reset_port_polarity_sync"] == [["rst", 1, True]]


def test_edaflowqa_grader_requires_the_exact_reference_json(tmp_path):
    info = {"lang": "json", "expected": {"tapcells": 83, "endcaps": 328}}
    assert grade.grade([{"role": "assistant", "content": '{"tapcells": 83, "endcaps": 328}'}], info, tmp_path) is True
    assert grade.grade([{"role": "assistant", "content": '{"tapcells": 1, "endcaps": 2}'}], info, tmp_path) is False
    assert grade.grade([{"role": "assistant", "content": ""}], info, tmp_path) is False
    assert grade.grade_json('{"tapcells": true, "endcaps": 328}', info, tmp_path) is False
