# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Copyright The Authors
# SPDX-License-Identifier: Apache-2.0

"""The upstream provenance survey reads package metadata at the pinned archive only."""

import io
import tarfile

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.post_training.task_curation.upstream_provenance_survey import survey, survey_cohort


def _package(instruction: str, files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in {"instruction.md": instruction, **files}.items():
            payload = data.encode()
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


def _cohort(directory, packages: list[bytes]) -> str:
    table = pa.table(
        {
            "path": pa.array([f"task-{index}" for index in range(len(packages))]),
            "task_binary": pa.array(packages, type=pa.binary()),
        }
    )
    path = directory / "tasks.parquet"
    pq.write_table(table, path)
    return str(path)


def test_survey_counts_task_toml_source_datasets(tmp_path, monkeypatch):
    packages = [
        _package("solve it", {"task.toml": '[metadata]\nsource_dataset = "nvidia/Nemotron-RL-SysBench-v1"\n'}),
        _package("solve it too", {"task.toml": '[metadata]\nsource_dataset = "nvidia/Nemotron-RL-SysBench-v1"\n'}),
        _package("plain", {"task.toml": '[verifier]\ncommand = "pytest"\n'}),
    ]
    path = _cohort(tmp_path, packages)
    monkeypatch.setattr(
        "experiments.post_training.task_curation.upstream_provenance_survey.hf_hub_download",
        lambda **kwargs: path,
    )
    report = survey_cohort("open-thoughts/TaskTrove", "a" * 40, "laion__nemotron-gym-sysbench-v4")
    assert report["rows"] == 3
    assert report["rows_with_task_toml"] == 3
    assert report["task_toml_source_datasets"] == {"nvidia/Nemotron-RL-SysBench-v1": 2}
    assert report["rows_with_source_dataset_in_other_files"] == 0


def test_survey_finds_the_declaration_in_other_package_files(tmp_path, monkeypatch):
    packages = [
        _package(
            "solve it",
            {"tests/package.json": '{"name":"x","source_dataset":"nvidia/Nemotron-RL-SysBench-v1"}'},
        ),
    ]
    path = _cohort(tmp_path, packages)
    monkeypatch.setattr(
        "experiments.post_training.task_curation.upstream_provenance_survey.hf_hub_download",
        lambda **kwargs: path,
    )
    report = survey_cohort("open-thoughts/TaskTrove", "b" * 40, "laion__nemotron-gym-cfbench-v4")
    assert report["task_toml_source_datasets"] == {}
    assert report["rows_with_source_dataset_in_other_files"] == 1
    assert report["other_file_source_datasets"] == {"nvidia/Nemotron-RL-SysBench-v1": 1}


def test_survey_refuses_an_empty_cohort_and_names_it(tmp_path, monkeypatch):
    path = _cohort(tmp_path, [])
    monkeypatch.setattr(
        "experiments.post_training.task_curation.upstream_provenance_survey.hf_hub_download",
        lambda **kwargs: path,
    )
    try:
        survey("open-thoughts/TaskTrove", "c" * 40, ["laion__nemotron-gym-sysbench-v4"])
    except ValueError as error:
        assert "cohort laion__nemotron-gym-sysbench-v4 declares no rows" in str(error)
    else:
        raise AssertionError("an empty cohort must refuse")
