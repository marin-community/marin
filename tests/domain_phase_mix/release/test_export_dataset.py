# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from experiments.domain_phase_mix.release import context, export_dataset, naming, paths, public_names, tables

pytestmark = pytest.mark.skipif(not paths.MIXSEL.exists(), reason="sources absent")
CONFIGS = {
    "partition",
    "tasks",
    "swarm_qwen3_360m_1p6b",
    "swarm_llama_160m_1p2b",
    "swarm_llama_200m_6b",
    "heldout",
    "validation_3e18",
    "ladder",
    "ladder_accuracy",
    "starcoder",
    "domain_sweeps",
    "fits",
    "large_scale",
    "run_sets",
}
# What must never reach the upload: GCS paths, user paths, e-mail addresses, 64-hex policy hashes and Fieldbook ids.
INTERNAL = [
    re.compile(r"gs://|/Users/|pinlin_calvin_xu"),
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    re.compile(r"[0-9a-f]{64}"),
    re.compile(r"(?:exp|run|job)_01[a-z0-9]{24}"),
]
SPECIAL_CONFIGS = {"deferred", "constant"}  # figures_tables.csv entries that name no config
# The tables with one row per training run, which carry the 58 per-task BPB columns and the two aggregates.
RUN_TABLES = {
    "swarm_qwen3_360m_1p6b",
    "swarm_llama_160m_1p2b",
    "swarm_llama_200m_6b",
    "heldout",
    "validation_3e18",
    "ladder",
    "ladder_unimax_cap_sweep",
}


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    root = tmp_path_factory.mktemp("release")
    export_dataset.main(
        ["--out", str(root / "build"), "--private-dir", str(root / "private"), "--aliases", str(root / "aliases.csv")]
    )
    return root


def test_committed_aliases_match_the_export(build):
    # The repository's record of the renamed values must be the one the current export produces.
    assert (build / "aliases.csv").read_text() == public_names.ALIASES.read_text()


@pytest.fixture(scope="module")
def manifest(build):
    return json.loads((build / "build/MANIFEST.json").read_text())


@pytest.mark.timeout(1800)
def test_full_export_writes_every_config(build, manifest):
    out = build / "build"
    assert {t["config"] for t in manifest["tables"]} >= CONFIGS
    assert manifest["consistency_problems"] == []
    for t in manifest["tables"]:
        path = out / t["path"]
        assert t["path"] == f"data/{t['config']}/{t['table']}.{t['format']}"
        assert path.stat().st_size == t["bytes"] and hashlib.sha256(path.read_bytes()).hexdigest() == t["sha256"]
        assert t["rows"] > 0 and t["keying"]
    layout = {t["table"]: (t["config"], t["format"]) for t in manifest["tables"]}
    assert layout["starcoder_dense_grid"] == ("starcoder", "parquet")
    assert layout["starcoder_observations"] == ("starcoder", "csv")
    assert layout["domain_sweeps_olmix_fits"] == ("domain_sweeps", "csv")
    assert layout["ladder_accuracy"] == ("ladder_accuracy", "csv")
    parquet = {name for name, (_, form) in layout.items() if form == "parquet"}
    assert parquet == {name for name in layout if name.startswith("fits_")} | {
        "starcoder_dense_grid",
        "starcoder_trajectories",
    }
    # One aggregate scheme: a run table's BPB columns are the 58 tasks, bpb__uncheatable and bpb__obe_easy.
    run_tables = {t["table"]: t["columns"] for t in manifest["tables"] if "components_available" in t["columns"]}
    assert set(run_tables) == RUN_TABLES
    bpb = [*(f"bpb__{task}" for task in naming.TASKS), "bpb__uncheatable", "bpb__obe_easy"]
    for name, columns in run_tables.items():
        assert [c for c in columns if c.startswith("bpb__")] == bpb, name
    # The published index is the repository's without the builder column, which names our internal scripts.
    published = tables.read_csv(out / "figures_tables.csv", keep_default_na=False)
    index = tables.read_csv(export_dataset.FIGURES_TABLES, keep_default_na=False)
    pd.testing.assert_frame_equal(published, index.drop(columns="builder"))
    # The absolute source paths stay in the private directory, never in the upload.
    sources = json.loads((build / "private/SOURCES.json").read_text())
    assert set(sources["tables"]) == set(layout) and all(p.startswith("/") for p in sources["context"])
    assert not [p for p in out.rglob("*") if p.name == "SOURCES.json"]


@pytest.mark.timeout(1800)
def test_written_files_hold_the_exported_values_exactly(build, manifest):
    # Every value survives its file bit for bit.
    built, _ = export_dataset.build_tables(context.build())
    assert set(built) == {t["table"] for t in manifest["tables"]}
    for t in manifest["tables"]:
        path = build / "build" / t["path"]
        written = pd.read_parquet(path) if t["format"] == "parquet" else tables.read_csv(path)
        assert list(written.columns) == t["columns"] and len(written) == t["rows"]
        pd.testing.assert_frame_equal(written, built[t["table"]], check_dtype=False, check_exact=True)


def test_manifest_and_figure_index_name_nothing_internal(build, manifest):
    # File digests and the commit are hex by design; every other string must pass.
    public = {key: value for key, value in manifest.items() if key != "commit"}
    public["tables"] = [{k: v for k, v in t.items() if k != "sha256"} for t in manifest["tables"]]
    text = json.dumps(public) + (build / "build/figures_tables.csv").read_text()
    for pattern in INTERNAL:
        assert not pattern.search(text), pattern.search(text)
    # Only the private SOURCES.json names the files the export read, not even by their repository-relative paths.
    record = json.loads((build / "private/SOURCES.json").read_text())
    published = json.dumps(manifest)
    for source in map(Path, {*record["context"], *(p for ps in record["tables"].values() for p in ps)}):
        root = paths.REPO if source.is_relative_to(paths.REPO) else paths.MIXSEL
        assert source.relative_to(root).as_posix() not in published, source


def test_figures_tables_lists_every_figure_and_table_of_the_paper(manifest):
    index = tables.read_csv(export_dataset.FIGURES_TABLES, keep_default_na=False)
    assert index.label.is_unique and index.kind.value_counts().to_dict() == {"figure": 31, "table": 22}
    configs = {t["config"] for t in manifest["tables"]}
    assert {c for cell in index.configs for c in cell.split(";")} <= configs | SPECIAL_CONFIGS
    sections = paths.DRIVE / "sections"
    if not sections.exists():
        pytest.skip("paper folder absent")
    tex = "\n".join(path.read_text() for path in sorted(sections.glob("*.tex")))
    assert set(index.label) == set(re.findall(r"\\label\{((?:fig|tab):[^}]+)\}", tex))
    for stem in index.file[index.kind == "figure"]:
        assert re.search(rf"\\includegraphics(?:\[[^]]*\])?\{{{stem}(?:\.pdf)?\}}", tex), stem


def test_write_refuses_to_replace_a_data_folder_it_did_not_write(tmp_path):
    stray = tmp_path / "build/data/notes.txt"
    stray.parent.mkdir(parents=True)
    stray.write_text("not an export")
    with pytest.raises(ValueError, match=r"MANIFEST\.json"):
        export_dataset.write({}, tmp_path / "build", tmp_path / "private")
    assert stray.read_text() == "not an export"


@pytest.mark.parametrize("private", ["private", "."], ids=["inside", "same"])
def test_private_dir_must_lie_outside_the_build(tmp_path, private):
    # SOURCES.json, which holds absolute local paths, must never reach the uploaded tree.
    out = tmp_path / "build"
    with pytest.raises(ValueError, match="inside the build"):
        export_dataset.main(["--out", str(out), "--private-dir", str(out / private)])
    with pytest.raises(ValueError, match="inside the build"):
        export_dataset.write({}, out, out / private)
    assert not out.exists()  # refused before any file was written
