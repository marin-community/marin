# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from finestore.rl.licenses import LicenseCheckVerdict, check_license
from taskcompendium.models import Source
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets import rtl_single_rl_pool
from experiments.post_training.task_curation.datasets import rtl_single_rl_pool_grade as grade
from experiments.post_training.task_curation.datasets.rtl_single_rl_pool import sources

ROW_SOURCE = Source(dataset="yil384/rtl-single-rl-pool", revision="1", row="0", importer_revision="1")
PYTHON_INFO = {
    "lang": "python",
    "top": "passthrough",
    "ports": [
        {"name": "a", "dir": "input", "width": 4, "signed": False},
        {"name": "y", "dir": "output", "width": 4, "signed": False},
    ],
    "inputs": [{"a": 1}, {"a": 15}],
    "trace": [{"y": "0010"}, {"y": "0000"}],
}


def _raw(row: dict) -> RawRow:
    return RawRow(id="0", source=ROW_SOURCE, data=row)


def test_license_receipt_covers_only_the_permissive_parents():
    receipt = sources()[0].info.license_receipt
    assert receipt is not None
    assert set(receipt.license_ids) == {"cc-by-sa-4.0", "cc-by-4.0", "mit"}
    assert check_license(receipt).verdict is LicenseCheckVerdict.PASS


def test_python_pool_keeps_permissive_sources_and_rejects_unlicensed_sources():
    accepted = {
        "id": "verimm:fixture",
        "lang": "python",
        "source": "verimm",
        "prompt": [{"role": "user", "content": "Write a model."}],
        "ground_truth": PYTHON_INFO,
        "_pool": "python",
    }
    task = rtl_single_rl_pool.convert(_raw(accepted), ConversionContext({}, None))
    assert task.id == "verimm:fixture"

    rejected = {**accepted, "id": "vericoder:fixture", "source": "vericoder"}
    rejection = rtl_single_rl_pool.convert(_raw(rejected), ConversionContext({}, None))
    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "non_permissive_source"


def test_python_grader_accepts_the_golden_computation_and_rejects_empty_or_wrong(tmp_path):
    good = "```python\nclass TopModule:\n    def eval(self, inputs):\n        return {'y': (inputs['a'] + 1) & 15}\n```"
    bad = "```python\nclass TopModule:\n    def eval(self, inputs):\n        return {'y': 0}\n```"
    assert grade.grade_python(good, PYTHON_INFO, tmp_path / "good") is True
    assert grade.grade_python(bad, PYTHON_INFO, tmp_path / "bad") is False
    assert grade.grade([], PYTHON_INFO, tmp_path / "empty") is False
    assert grade.grade_python("no code fence", PYTHON_INFO, Path(tmp_path / "none")) is False
