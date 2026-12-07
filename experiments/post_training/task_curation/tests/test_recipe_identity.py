# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grader identity follows executable dependencies, not source registration prose."""

import hashlib
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.release_stages.qualification_freshness import replay_frozen_digests
from experiments.post_training.task_curation.release_stages.recipe_identity import recipe_identity
from experiments.post_training.task_curation.release_stages.reverification import FrozenDefinition
from experiments.post_training.task_curation.release_stages.reverification_evidence import stage_verified
from experiments.post_training.task_curation.release_stages.reverification_plan import (
    ReverificationPlan,
    SourceReverification,
    code_archive,
    definition_digest,
    qualification_population,
)
from experiments.post_training.task_curation.release_stages.reverification_prepare import RegionalPreparation

MODULE = "experiments.post_training.task_curation.datasets.fixture"
FOLDER = Path("experiments/post_training/task_curation/datasets")


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


@pytest.fixture
def recipe_repo(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "fixture")
    git(tmp_path, "config", "user.email", "fixture@example.org")
    (tmp_path / FOLDER).mkdir(parents=True)
    (tmp_path / FOLDER / "fixture.py").write_text(
        'from .fixture_helper import score\nOWNER = "old catalog owner"\nconfig = "unused global"\n'
        "def grade(answer):\n    config = 1\n    return score(answer) * config\n"
    )
    (tmp_path / FOLDER / "fixture_helper.py").write_text('def score(answer):\n    return int(answer == "yes")\n')
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "Seal the fixture recipe")
    return tmp_path, git(tmp_path, "rev-parse", "HEAD")


def test_catalog_owner_and_shadowed_global_changes_do_not_demote_a_grader(recipe_repo):
    repo, sealed = recipe_repo
    path = repo / FOLDER / "fixture.py"
    path.write_text(
        path.read_text().replace("old catalog owner", "new catalog owner").replace("unused global", "new prose")
    )
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Update catalog metadata")
    identity = recipe_identity(repo, MODULE, "grade", sealed, git(repo, "rev-parse", "HEAD"))
    assert identity.sealed_sha256 == identity.main_sha256


def test_compressed_definition_archive_replays_the_frozen_tree_after_checkout_changes(recipe_repo, tmp_path):
    repo, sealed = recipe_repo
    source = repo / FOLDER / "fixture.py"
    original = source.read_text()
    source.write_text(original.replace("config = 1", "config = 2"))
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Change the executable converter")
    reference = code_archive(repo, sealed, str(tmp_path / "artifacts"), write=True)
    staged = stage_verified(reference, tmp_path / "worker/download.tar")
    restored = tmp_path / "worker/code"
    with tarfile.open(staged) as bundle:
        bundle.extractall(restored, filter="data")
    assert (restored / FOLDER / "fixture.py").read_text() == original
    current = code_archive(repo, git(repo, "rev-parse", "HEAD"), str(tmp_path / "artifacts"), write=True)
    assert current.sha256 != reference.sha256


def test_definition_environments_do_not_sync_into_the_activated_iris_driver(recipe_repo, tmp_path, monkeypatch):
    repo, _ = recipe_repo
    (repo / "pyproject.toml").write_text(
        '[project]\nname="definition-environment-fixture"\nversion="0.0.0"\nrequires-python=">=3.12"\ndependencies=[]\n'
    )
    subprocess.run(
        ["uv", "lock", "--project", str(repo), "--offline", "--python", sys.executable],
        env={**os.environ, "UV_FROZEN": "0"},
        check=True,
    )
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Freeze an executable fixture environment")
    old = git(repo, "rev-parse", "HEAD")
    path = repo / FOLDER / "fixture.py"
    path.write_text(path.read_text().replace("config = 1", "config = 2"))
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Advance the fixture definition")
    revisions = (old, git(repo, "rev-parse", "HEAD"))
    archives = [code_archive(repo, revision, str(tmp_path / "artifacts"), write=True) for revision in revisions]
    foreign = tmp_path / "driver-environment"
    subprocess.run(["uv", "venv", str(foreign), "--python", sys.executable, "--offline"], check=True)
    driver_config = (foreign / "pyvenv.cfg").read_bytes()
    (foreign / "driver-marker").write_text("owned by Iris")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(foreign))
    monkeypatch.setenv("VIRTUAL_ENV", str(foreign))
    preparation = RegionalPreparation(None, tmp_path / "worker", str(tmp_path / "output"))
    prefixes = []
    for revision, reference in zip(revisions, archives, strict=True):
        definition = FrozenDefinition(
            revision=revision,
            tree_sha=git(repo, "rev-parse", f"{revision}^{{tree}}"),
            definition_sha256=reference.sha256,
            code=reference,
        )
        root = preparation.environment(definition)
        prefix = subprocess.check_output(
            [str(root / ".venv/bin/python"), "-c", "import sys; print(sys.prefix)"], text=True
        ).strip()
        assert Path(prefix) == root / ".venv"
        prefixes.append(prefix)
    assert prefixes[0] != prefixes[1]
    assert (foreign / "driver-marker").read_text() == "owned by Iris"
    assert (foreign / "pyvenv.cfg").read_bytes() == driver_config


def test_grader_helper_change_is_detected_even_when_the_converter_file_is_unchanged(recipe_repo):
    repo, sealed = recipe_repo
    (repo / FOLDER / "fixture_helper.py").write_text('def score(answer):\n    return int(answer.strip() == "yes")\n')
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Fix grader normalization")
    identity = recipe_identity(repo, MODULE, "grade", sealed, git(repo, "rev-parse", "HEAD"))
    assert identity.sealed_sha256 != identity.main_sha256
    assert identity.sealed_definitions[MODULE + ":grade"] == identity.main_definitions[MODULE + ":grade"]


def test_bare_regional_recipe_comparison_covers_workspace_library_dependencies(recipe_repo, tmp_path):
    repo, _ = recipe_repo
    library = repo / "lib/verifyit/src/verifyit"
    library.mkdir(parents=True)
    (library / "__init__.py").write_text("")
    helper = library / "grader.py"
    helper.write_text('def score(answer):\n    return int(answer == "yes")\n')
    (repo / FOLDER / "fixture.py").write_text(
        "from verifyit.grader import score\ndef grade(answer):\n    return score(answer)\n"
    )
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Seal library grader")
    sealed = git(repo, "rev-parse", "HEAD")
    helper.write_text('def score(answer):\n    return int(answer.strip() == "yes")\n')
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Repair library grader")
    main = git(repo, "rev-parse", "HEAD")
    bare = tmp_path / "regional.git"
    git(repo, "clone", "-q", "--bare", str(repo), str(bare))
    identity = recipe_identity(bare, MODULE, "grade", sealed, main)
    assert "verifyit.grader:score" in identity.drift_definitions
    assert identity == recipe_identity(repo, MODULE, "grade", sealed, main)


def test_embedded_grader_resource_change_is_in_the_recipe_identity(recipe_repo):
    repo, _ = recipe_repo
    (repo / FOLDER / "fixture.py").write_text(
        'from pathlib import Path\ndef grade():\n    return Path(__file__).with_name("grade.sh").read_text()\n'
    )
    (repo / FOLDER / "grade.sh").write_text("echo 0\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Seal script grader")
    sealed = git(repo, "rev-parse", "HEAD")
    (repo / FOLDER / "grade.sh").write_text("echo 1\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Fix script grader")
    identity = recipe_identity(repo, MODULE, "grade", sealed, git(repo, "rev-parse", "HEAD"))
    assert identity.sealed_sha256 != identity.main_sha256


def test_runtime_package_copy_binds_package_bytes_instead_of_missing_dunder_file(recipe_repo):
    repo, _ = recipe_repo
    library = repo / "lib/verifyit/src/verifyit"
    library.mkdir(parents=True)
    (library / "__init__.py").write_text("")
    helper = library / "grader.py"
    helper.write_text("VALUE = 1\n")
    (repo / FOLDER / "fixture.py").write_text(
        "from pathlib import Path\nimport verifyit\ndef grade():\n    return Path(verifyit.__file__).parent\n"
    )
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Seal copied runtime package")
    sealed = git(repo, "rev-parse", "HEAD")
    helper.write_text("VALUE = 2\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Repair copied runtime package")
    identity = recipe_identity(repo, MODULE, "grade", sealed, git(repo, "rev-parse", "HEAD"))
    assert identity.sealed_sha256 != identity.main_sha256
    assert "package:verifyit" in identity.sealed_definitions


def test_module_qualified_grader_dependency_is_not_skipped(recipe_repo):
    repo, _ = recipe_repo
    (repo / FOLDER / "fixture.py").write_text(
        "import experiments.post_training.task_curation.datasets.fixture_helper as helper\n"
        "def grade(answer):\n    return helper.score(answer)\n"
    )
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Seal module-qualified grader")
    sealed = git(repo, "rev-parse", "HEAD")
    (repo / FOLDER / "fixture_helper.py").write_text('def score(answer):\n    return int(answer.lower() == "yes")\n')
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Fix imported module grader")
    identity = recipe_identity(repo, MODULE, "grade", sealed, git(repo, "rev-parse", "HEAD"))
    assert identity.sealed_sha256 != identity.main_sha256


def test_python_type_alias_dependency_is_bound_without_importing_the_recipe(recipe_repo):
    repo, _ = recipe_repo
    (repo / FOLDER / "fixture.py").write_text(
        "type RecipeInput = str | bytes\ndef grade(answer: RecipeInput):\n    return len(answer)\n"
    )
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Seal typed converter input")
    sealed = git(repo, "rev-parse", "HEAD")
    (repo / FOLDER / "fixture.py").write_text(
        "type RecipeInput = str\ndef grade(answer: RecipeInput):\n    return len(answer)\n"
    )
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Change converter input contract")
    identity = recipe_identity(repo, MODULE, "grade", sealed, git(repo, "rev-parse", "HEAD"))
    assert identity.sealed_sha256 != identity.main_sha256


def test_integration_only_recipe_still_detects_a_shared_main_grader_fix(recipe_repo):
    repo, base = recipe_repo
    new_module = MODULE.replace("fixture", "new_fixture")
    (repo / FOLDER / "new_fixture.py").write_text(
        "from .fixture_helper import score\ndef grade(answer):\n    return score(answer)\n"
    )
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Add a newly qualified recipe")
    sealed = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "-b", "main-fix", base)
    unchanged = recipe_identity(repo, new_module, "grade", sealed, base)
    assert unchanged.sealed_sha256 == unchanged.main_sha256
    assert unchanged.unmerged_definitions[new_module + ":grade"] == sealed
    (repo / FOLDER / "fixture_helper.py").write_text('def score(answer):\n    return int(answer.strip() == "yes")\n')
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Fix shared grader on main")
    changed = recipe_identity(repo, new_module, "grade", sealed, git(repo, "rev-parse", "HEAD"))
    assert changed.sealed_sha256 != changed.main_sha256


def test_deleted_main_grader_definition_is_drift(recipe_repo):
    repo, sealed = recipe_repo
    (repo / FOLDER / "fixture.py").write_text('OWNER = "catalog only"\n')
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Remove the supported grader")
    identity = recipe_identity(repo, MODULE, "grade", sealed, git(repo, "rev-parse", "HEAD"))
    assert identity.sealed_sha256 != identity.main_sha256
    assert not identity.unmerged_definitions


def test_recipe_change_already_sealed_on_integration_does_not_demote_against_older_main(recipe_repo):
    repo, old_main = recipe_repo
    (repo / FOLDER / "fixture_helper.py").write_text('def score(answer):\n    return int(answer.strip() == "yes")\n')
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Seal an integration grader fix")
    sealed = git(repo, "rev-parse", "HEAD")
    identity = recipe_identity(repo, MODULE, "grade", sealed, old_main)
    assert identity.main_sha256 != identity.sealed_sha256
    assert not identity.drift_definitions


def test_qualification_freshness_ignores_runtime_tests_but_detects_runtime_and_dependency_changes(recipe_repo):
    repo, _ = recipe_repo
    files = {
        "experiments/post_training/task_curation/calibration_inventory.py": "def task_blockers(task):\n    return []\n",
        "experiments/post_training/task_curation/ingest_stages/backend.py": (
            "def sampled_task_controls(task):\n    return True\n"
        ),
        "taskcompendium/pipeline/controls.py": "def run_controls(task):\n    return True\n",
        "vendor/harbor/src/fixture.py": "def execute():\n    return 1\n",
        "vendor/harbor/tests/test_fixture.py": "def test_fixture():\n    assert True\n",
        "vendor/harbor/README.md": "Runtime documentation\n",
        "uv.lock": "version = 1\n",
    }
    for name, content in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Seal executable qualification fixture")
    baseline = git(repo, "rev-parse", "HEAD")
    legacy = definition_digest(repo, baseline, MODULE, "grade", "controls", qualification=True)
    executable = definition_digest(
        repo, baseline, MODULE, "grade", "controls", qualification=True, runtime_code_only=True
    )
    (repo / "vendor/harbor/tests/test_fixture.py").write_text("def test_fixture():\n    assert 1 == 1\n")
    (repo / "vendor/harbor/README.md").write_text("Improved documentation\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Update tests and documentation")
    current = git(repo, "rev-parse", "HEAD")
    assert definition_digest(repo, current, MODULE, "grade", "controls", qualification=True) != legacy
    assert (
        definition_digest(repo, current, MODULE, "grade", "controls", qualification=True, runtime_code_only=True)
        == executable
    )
    for name, text in [("vendor/harbor/src/fixture.py", "def execute():\n    return 0\n"), ("uv.lock", "version = 2\n")]:
        before = definition_digest(
            repo, current, MODULE, "grade", "controls", qualification=True, runtime_code_only=True
        )
        (repo / name).write_text(text)
        git(repo, "add", ".")
        git(repo, "commit", "-q", "-m", "Change executable qualification inputs")
        current = git(repo, "rev-parse", "HEAD")
        assert (
            definition_digest(repo, current, MODULE, "grade", "controls", qualification=True, runtime_code_only=True)
            != before
        )


def test_qualification_hashes_are_independent_of_other_sources_and_replay_historical_seals(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "fixture")
    git(tmp_path, "config", "user.email", "fixture@example.org")
    files = {
        str(
            FOLDER / "fixture.py"
        ): 'def grade(answer):\n    return answer == "yes"\n\ndef other(answer):\n    return answer == "no"\n',
        "experiments/post_training/task_curation/calibration_inventory.py": "def task_blockers(task):\n    return []\n",
        "uv.lock": "version = 1\n",
    }
    for name, body in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "Seal two converter callbacks")
    revision = git(tmp_path, "rev-parse", "HEAD")
    reference = ArtifactRef(uri="https://example.org/plan", sha256="a" * 64)
    # Recorded from the original shared-cache algorithm on these exact files.
    # Its third source carries definitions leaked from the preceding callback.
    historical = (
        (
            "grade",
            "9fd2686887b76a28051a6adb5054d93b28340b5332fbffa754aabd2aa30964b5",
            "37fe5279fcb795a232a44e0dda7ed93651ba8d86f8887b5117f6729bd6823245",
        ),
        (
            "other",
            "37fe5279fcb795a232a44e0dda7ed93651ba8d86f8887b5117f6729bd6823245",
            "5d3790645b183be0f046253b4ed1b979cf7f927259fe2c321c9a5d99dcb39d84",
        ),
        (
            "grade",
            "5d3790645b183be0f046253b4ed1b979cf7f927259fe2c321c9a5d99dcb39d84",
            "20c009067f129ed7f8c6c0f3110243688632d00814ffe0a3cc541886e15d9025",
        ),
    )
    sources = []
    for number, (callback, old_digest, current_digest) in enumerate(historical):
        frozen = FrozenDefinition(
            revision=revision,
            tree_sha=git(tmp_path, "rev-parse", "HEAD^{tree}"),
            definition_sha256=old_digest,
            code=reference,
        )
        sources.append(
            SourceReverification(
                source_id=f"Fixture:{number}",
                mode="static",
                declaration={},
                population={},
                current_input={},
                recipe={"callback": {"kind": "function", "module": MODULE, "name": callback}},
                old_definition=frozen,
                current_definition=frozen.model_copy(update={"definition_sha256": current_digest}),
            )
        )
    plan = ReverificationPlan(
        triggers=reference,
        bindings=reference,
        current_revision=revision,
        current_tree_sha=git(tmp_path, "rev-parse", "HEAD^{tree}"),
        artifact_root=str(tmp_path / "artifacts"),
        cluster="fixture",
        prepare_job="prepare",
        controls_job="controls",
        controls_concurrency=1,
        sources=tuple(sources),
        unavailable={},
        pending=(),
        out_of_scope=(),
    )
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(plan.model_dump_json())
    reference = ArtifactRef(uri=str(plan_file), sha256=hashlib.sha256(plan_file.read_bytes()).hexdigest())
    importer = {"module": MODULE, "name": "grade"}

    def digest(source):
        return definition_digest(
            tmp_path,
            revision,
            MODULE,
            "grade",
            "static",
            qualification=True,
            importer=importer,
            configuration=source.recipe,
        )

    first = digest(sources[0])
    digest(sources[1])
    assert digest(sources[0]) == first
    recipe_names = {source.source_id: {"recipe_definition": {"module": MODULE, "symbol": "grade"}} for source in sources}
    importers = {source.source_id: importer for source in sources}
    replay = replay_frozen_digests(tmp_path, reference, plan, recipe_names, importers)
    assert set(replay) == set(importers)
    assert replay["Fixture:2"].current_definition_sha256 != first
    assert digest(sources[0]) == first
    reversed_plan = plan.model_copy(update={"sources": tuple(reversed(sources))})
    with pytest.raises(ValueError, match="immutable ordered plan"):
        replay_frozen_digests(tmp_path, reference, reversed_plan, recipe_names, importers)
    foreign = sources[2].model_copy(
        update={"current_definition": sources[2].current_definition.model_copy(update={"definition_sha256": "f" * 64})}
    )
    foreign_plan = plan.model_copy(update={"sources": (*sources[:2], foreign)})
    foreign_file = tmp_path / "foreign-plan.json"
    foreign_file.write_text(foreign_plan.model_dump_json())
    foreign_ref = ArtifactRef(uri=str(foreign_file), sha256=hashlib.sha256(foreign_file.read_bytes()).hexdigest())
    assert "Fixture:2" not in replay_frozen_digests(tmp_path, foreign_ref, foreign_plan, recipe_names, importers)


def test_current_static_binding_outweighs_stale_cached_counts_without_accepting_foreign_pins():
    actor = {"dataset_id": "fixture/current", "dataset_revision": "new-pin", "task_specs_sha256": "a" * 64}
    declaration = {
        "actor_census_input": actor,
        "no_oracle_static_retention": {"current_input": dict(actor), "retained_count": 32, "static_retained_count": 32},
    }
    stale = {"input": {**actor, "dataset_revision": "old-pin"}, "oracle_tasks": 32, "static_audit": None}
    selected = qualification_population(declaration, stale)
    assert selected.mode == "static" and selected.current_input == actor and selected.static_audit is None
    assert stale["input"]["dataset_revision"] == "old-pin"
    audit = {"uri": "https://example.test/current-static-audit", "sha256": "b" * 64}
    current = {**stale, "input": dict(actor), "oracle_tasks": 0, "static_audit": audit}
    assert qualification_population(declaration, current).static_audit == ArtifactRef.model_validate(audit)
    mixed = {
        **declaration,
        "no_oracle_static_retention": {"current_input": dict(actor), "retained_count": 32, "static_retained_count": 16},
    }
    assert qualification_population(mixed, None).mode == "controls"
    foreign = {
        **declaration,
        "no_oracle_static_retention": {"current_input": stale["input"], "oracle_retained_count": 0},
    }
    with pytest.raises(ValueError, match="current-input counts"):
        qualification_population(foreign, stale)


def test_sealed_oracle_admission_qualifies_a_first_release_source_at_its_exact_pin():
    actor = {
        "dataset_id": "fixture/admitted",
        "dataset_revision": "new-pin",
        "task_specs_sha256": "a" * 64,
        "measured_tasks": 32,
    }
    admission = {
        "filtered_release": {"repo": "fixture/admitted", "revision": "new-pin"},
        "admitted_count": 32,
        "original_count": 40,
        "exclusion_counts": {"oracle_failed": 8},
    }
    declaration = {"actor_census_input": {**actor, "measured_tasks": 32}, "oracle_filtration": admission}
    selected = qualification_population(declaration, None)
    assert selected.mode == "controls" and selected.current_input == declaration["actor_census_input"]
    assert selected.static_audit is None
    # a foreign pin never qualifies, even with an admission recorded
    foreign_pin = {
        **declaration,
        "actor_census_input": {**actor, "dataset_revision": "other-pin", "measured_tasks": 32},
    }
    with pytest.raises(ValueError, match="current-input counts"):
        qualification_population(foreign_pin, None)
    # a non-conserving admission is not a qualification
    unbalanced = {
        **declaration,
        "oracle_filtration": {**admission, "admitted_count": 33},
    }
    with pytest.raises(ValueError, match="current-input counts"):
        qualification_population(unbalanced, None)
