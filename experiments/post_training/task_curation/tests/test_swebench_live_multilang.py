# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from taskcompendium.models import AnswerType, GraderMachine, ScriptGrader, Source
from taskcompendium.pipeline.fingerprints import callable_identity
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets import swebench_live_multilang
from experiments.post_training.task_curation.datasets.swebench_live_multilang import (
    LANGUAGES,
    LANGUAGES_BY_SPLIT,
    convert,
    sources,
)
from experiments.post_training.task_curation.datasets.swebench_live_multilang_grade import evaluate

REVISION = "dd79647e74fd1db6297b636edbed3a528bf0ef05"
GOLD_PATCH = "diff --git a/src/a.cpp b/src/a.cpp\n"
TEST_PATCH = "diff --git a/test/t.cc b/test/t.cc\n"
PARSER = "def parser(log):\n    return {'buffer.move': 'PASSED', 'format.round': 'PASSED'}\n"
TEST_FILE_PATCH = (
    "diff --git a/test/t.cc b/test/t.cc\n--- a/test/t.cc\n+++ b/test/t.cc\n" "@@ -1 +1 @@\n-original\n+updated\n"
)


def _row(**overrides: Any) -> RawRow:
    data: dict[str, Any] = {
        "instance_id": "fmtlib__fmt-4490",
        "repo": "fmtlib/fmt",
        "base_commit": "ae8cb1e8e6b788aaaaf45db829a37e319ee0c169",
        "docker_image": "starryzhang/sweb.eval.x86_64.fmtlib_1776_fmt-4490",
        "patch": GOLD_PATCH,
        "test_patch": TEST_PATCH,
        "problem_statement": "A memory buffer is not movable.",
        "rebuild_cmds": ["cmake --build build --parallel 2"],
        "test_cmds": ["ctest --test-dir build -V"],
        "print_cmds": ["cat test-output.log"],
        "log_parser": PARSER,
        "FAIL_TO_PASS": ["buffer.move"],
        "PASS_TO_PASS": ["format.round"],
    }
    data.update(overrides)
    return RawRow("row-1", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


def _convert(**overrides: Any):
    return convert(_row(**overrides), ConversionContext({}, None), language=LANGUAGES_BY_SPLIT["cpp"])


def _task(monkeypatch: pytest.MonkeyPatch, **overrides: Any):
    monkeypatch.setattr(swebench_live_multilang, "_pinned_image", lambda reference: f"{reference}@sha256:" + "1" * 64)
    task = _convert(**overrides)
    assert not isinstance(task, ImportRejection), task
    return task


def _resources(task) -> dict[str, bytes]:
    return {item.path: resource_bytes(item) for item in (*task.resources.verifier, *task.resources.oracle)}


def test_conversion_binds_the_row_image_and_the_workspace_patch_path(monkeypatch):
    task = _task(monkeypatch)
    image = "starryzhang/sweb.eval.x86_64.fmtlib_1776_fmt-4490@sha256:" + "1" * 64
    assert task.id == "fmtlib__fmt-4490"
    assert task.environment_requirements.docker_image == image
    assert task.answer_type is AnswerType.WORKSPACE_STATE
    assert task.output_paths == (swebench_live_multilang.SUBMISSION_PATH,)
    assert isinstance(task.grader, ScriptGrader)
    assert task.grader.argv == ("bash", "/tests/evaluate.sh", swebench_live_multilang.SUBMISSION_PATH)
    assert task.grader.timeout == swebench_live_multilang.GRADER_TIMEOUT
    assert task.grader.reward.kind == "exit_code"
    assert isinstance(task.grader.placement, GraderMachine)
    collect = task.grader.placement.collect[0]
    assert collect.argv[1:3] == ("-c", swebench_live_multilang.COLLECT_PATCH)
    assert collect.argv[4] == swebench_live_multilang.COLLECTED_PATH
    assert [artifact.source for artifact in task.grader.placement.artifacts] == [swebench_live_multilang.COLLECTED_PATH]


def test_conversion_ships_the_hidden_patch_the_ids_and_the_rows_own_parser(monkeypatch):
    resources = _resources(_task(monkeypatch))
    assert resources["test_patch.diff"] == TEST_PATCH.encode()
    assert resources["log_parser.py"] == PARSER.encode()
    assert json.loads(resources["config.json"]) == {
        "FAIL_TO_PASS": ["buffer.move"],
        "PASS_TO_PASS": ["format.round"],
    }


def test_the_oracle_submits_the_gold_patch_where_a_collected_patch_lands(monkeypatch):
    task = _task(monkeypatch)
    assert set(_resources(task)) == {
        "evaluate.sh",
        "grade.py",
        "log_parser.py",
        "test_patch.diff",
        "config.json",
        "solution/gold.patch",
    }
    control = swebench_live_multilang.golden_control(task)
    assert control.files == {swebench_live_multilang.SUBMISSION_PATH: GOLD_PATCH.encode()}


def test_setup_replays_the_rebuild_with_the_network_on_and_resets_the_tracked_tree(monkeypatch):
    task = _task(monkeypatch)
    environment = task.environment_requirements
    setup = environment.setup_commands
    assert environment.network == "deny"
    assert environment.offline_after_setup is not True
    assert environment.required_backend == "local"
    assert environment.storage_mb is None
    assert environment.cpus == LANGUAGES_BY_SPLIT["cpp"].environment.cpus
    assert environment.memory_mb == LANGUAGES_BY_SPLIT["cpp"].environment.memory_mb
    assert environment.storage_mb == LANGUAGES_BY_SPLIT["cpp"].environment.storage_mb
    assert any("cmake --build build --parallel 2" in command for command in setup)
    assert any(command.endswith("|| true") for command in setup)
    bookkeeping = next(command for command in setup if command.startswith("if git -C /testbed rev-parse"))
    assert "git -C /testbed reset --hard HEAD" in bookkeeping
    assert "git -C /testbed update-ref refs/taskcompendium/base HEAD" in bookkeeping
    assert "ls-files --others --exclude-standard" in bookkeeping
    assert bookkeeping.endswith("else : > /tmp/taskcompendium/preexisting-untracked.txt; fi")
    assert all("\n" not in command for command in setup)


@pytest.mark.parametrize(
    ("repo", "instance_id"),
    [
        ("dragonflydb/dragonfly", "dragonflydb__dragonfly-7422"),
        ("CleverRaven/Cataclysm-DDA", "CleverRaven__Cataclysm-DDA-86096"),
        ("root-project/root", "root-project__root-22854"),
    ],
)
def test_a_license_banned_repository_is_rejected_with_its_license(repo, instance_id):
    rejection = _convert(instance_id=instance_id, repo=repo)
    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "license_banned_repo"
    assert LANGUAGES_BY_SPLIT["cpp"].banned_repositories[repo] in rejection.detail


def test_a_reference_patch_outside_the_split_language_is_rejected_with_what_it_touches():
    rejection = _convert(patch="diff --git a/tools/gen.py b/tools/gen.py\n")
    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "outside_language"
    assert ".py" in rejection.detail


@pytest.mark.parametrize(
    ("language", "patch"),
    [
        ("c", "diff --git a/src/decode.c b/src/decode.c\n"),
        ("rust", "diff --git a/src/lib.rs b/src/lib.rs\n"),
        ("java", "diff --git a/src/Main.java b/src/Main.java\n"),
        ("cs", "diff --git a/src/App.cs b/src/App.cs\n"),
        ("go", "diff --git a/server.go b/server.go\n"),
        ("js", "diff --git a/lib/index.js b/lib/index.js\n"),
        ("cpp", "diff --git a/src/detail.hpp b/src/detail.hpp\n"),
    ],
)
def test_each_language_accepts_its_own_source_suffixes(language: str, patch: str):
    task = convert(_row(patch=patch), ConversionContext({}, None), language=LANGUAGES_BY_SPLIT[language])
    assert not isinstance(task, ImportRejection), task
    assert LANGUAGES_BY_SPLIT[language].tag in task.tags


def test_the_suffixes_of_one_language_do_not_accept_another(monkeypatch):
    monkeypatch.setattr(swebench_live_multilang, "_pinned_image", lambda reference: reference)
    for language in LANGUAGES:
        other = "rust" if language.split != "rust" else "java"
        rejection = convert(
            _row(
                patch="diff --git a/src/lib.rs b/src/lib.rs\n" if other == "rust" else "diff --git a/A.java b/A.java\n"
            ),
            ConversionContext({}, None),
            language=language,
        )
        assert isinstance(rejection, ImportRejection), language.split


def test_a_recorded_digest_is_used_without_asking_the_registry(monkeypatch):
    reference, digest = next(iter(swebench_live_multilang.IMAGE_DIGESTS.items()))

    def refuse(_: str) -> str:
        raise AssertionError("a recorded image must not reach the registry")

    monkeypatch.setattr(swebench_live_multilang, "resolve_image_digest", refuse)
    swebench_live_multilang._image_digest.cache_clear()
    assert swebench_live_multilang._pinned_image(reference) == f"{reference}@{digest}"
    swebench_live_multilang._image_digest.cache_clear()


def test_a_busy_registry_is_retried_instead_of_dropping_a_sound_row(monkeypatch):
    attempts: list[str] = []

    def busy_then_ready(reference: str) -> str:
        attempts.append(reference)
        if len(attempts) < 3:
            raise RuntimeError("toomanyrequests: rate limit exceeded")
        return "sha256:" + "2" * 64

    monkeypatch.setattr(swebench_live_multilang, "resolve_image_digest", busy_then_ready)
    monkeypatch.setattr(swebench_live_multilang, "DIGEST_BACKOFF", 0.0)
    swebench_live_multilang._image_digest.cache_clear()
    assert swebench_live_multilang._pinned_image("starryzhang/sweb.eval:1") == (
        "starryzhang/sweb.eval:1@sha256:" + "2" * 64
    )
    assert len(attempts) == 3
    swebench_live_multilang._image_digest.cache_clear()


def test_an_image_the_registry_does_not_serve_is_not_retried(monkeypatch):
    attempts: list[str] = []

    def deny(reference: str) -> str:
        attempts.append(reference)
        raise RuntimeError("requested access to the resource is denied")

    monkeypatch.setattr(swebench_live_multilang, "resolve_image_digest", deny)
    monkeypatch.setattr(swebench_live_multilang, "DIGEST_BACKOFF", 0.0)
    swebench_live_multilang._image_digest.cache_clear()
    with pytest.raises(RuntimeError, match="denied"):
        swebench_live_multilang._pinned_image("starryzhang/swebench.eval:2")
    assert len(attempts) == 1
    swebench_live_multilang._image_digest.cache_clear()


def test_a_row_whose_image_the_registry_does_not_serve_is_a_source_defect(monkeypatch):
    def refuse(reference: str) -> str:
        raise RuntimeError("manifest unknown: no such manifest")

    monkeypatch.setattr(swebench_live_multilang, "_image_digest", refuse)
    rejection = _convert()
    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "unresolvable_image"
    assert "manifest unknown" in rejection.detail


def test_a_busy_registry_fails_the_stage_rather_than_dropping_the_row(monkeypatch):
    def busy(reference: str) -> str:
        raise RuntimeError("toomanyrequests: rate limit exceeded")

    monkeypatch.setattr(swebench_live_multilang, "_image_digest", busy)
    with pytest.raises(RuntimeError, match="toomanyrequests"):
        _convert()


def test_a_row_whose_tests_need_the_network_is_dropped_with_its_measurement():
    language = dataclasses.replace(
        LANGUAGES_BY_SPLIT["cpp"],
        offline_unrunnable=(("fmtlib__fmt-4490", "the test connects to a server it starts"),),
    )
    rejection = convert(_row(), ConversionContext({}, None), language=language)
    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "requires_internet"
    assert "connects to a server" in rejection.detail


@pytest.mark.parametrize(
    "overrides",
    [
        {"test_patch": ""},
        {"FAIL_TO_PASS": []},
        {"log_parser": "def other(log):\n    return {}\n"},
        {"base_commit": "HEAD"},
        {"test_cmds": "ctest"},
    ],
)
def test_a_row_the_grader_could_not_run_is_a_source_defect(overrides):
    rejection = _convert(**overrides)
    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "malformed_swebench_live_row"


def test_every_language_records_ordered_counts_and_one_source_per_split():
    assert len(LANGUAGES) == 7
    assert [language.split for language in LANGUAGES] == ["c", "cpp", "rust", "java", "cs", "go", "js"]
    for language in LANGUAGES:
        assert language.raw_rows >= language.language_rows >= language.retained_rows > 0
        assert language.banned_rows == language.language_rows - language.retained_rows
        assert language.banned_rows == 0 or language.banned_repositories
        assert language.suffixes and all(suffix.startswith(".") for suffix in language.suffixes)


def test_the_declared_bans_reproduce_the_cpp_cohort_reviewed_for_the_earlier_declaration():
    """The generalised screen must not silently gain or lose a C++ ban against the reviewed list."""
    assert set(LANGUAGES_BY_SPLIT["cpp"].banned_repositories) == {
        "CleverRaven/Cataclysm-DDA",
        "OpenRCT2/OpenRCT2",
        "TrenchBroom/TrenchBroom",
        "canonical/multipass",
        "dragonflydb/dragonfly",
        "esphome/esphome",
        "musescore/MuseScore",
        "root-project/root",
    }
    assert LANGUAGES_BY_SPLIT["cpp"].retained_rows == 99


def test_the_declaration_pins_the_upstream_revision_the_card_license_and_the_golden_control():
    declared = {source.info.id: source for source in sources()}
    assert set(declared) == {
        "SWE-bench-Live:SWE-bench-Live/MultiLang/c",
        "SWE-bench-Live:SWE-bench-Live/MultiLang/cpp",
        "SWE-bench-Live:SWE-bench-Live/MultiLang/rust",
        "SWE-bench-Live:SWE-bench-Live/MultiLang/java",
        "SWE-bench-Live:SWE-bench-Live/MultiLang/cs",
        "SWE-bench-Live:SWE-bench-Live/MultiLang/go",
        "SWE-bench-Live:SWE-bench-Live/MultiLang/js",
    }
    for source in declared.values():
        assert source.config.dataset.revision == REVISION
        assert source.config.version == swebench_live_multilang.VERSION
        controls = source.config.controls
        assert controls is not None
        shape = LANGUAGES_BY_SPLIT[source.info.subset]
        assert controls.memory_mb == shape.environment.memory_mb
        assert controls.storage_mb == shape.environment.storage_mb
        source.require_license()
        receipt = source.info.license_receipt
        assert receipt is not None and receipt.license_ids == ("mit",)
        assert receipt.source_id == source.info.id
        # Each retained row embeds its upstream repository's patch and test code, so the record must
        # say it carries third-party material rather than only the card's data licence.
        assert receipt.bundled_third_party


def test_each_language_converter_has_its_own_identity():
    identities = {json.dumps(callable_identity(source.config.convert), sort_keys=True) for source in sources()}
    assert len(identities) == len(sources())


def test_a_rebuild_job_count_is_bounded_to_what_the_sandbox_holds():
    bound = swebench_live_multilang._bounded_parallelism
    assert bound("cmake --build build --parallel 8") == "cmake --build build --parallel 2"
    assert bound("cmake --build build --parallel") == "cmake --build build --parallel 2"
    assert bound("cmake --build build --parallel 1") == "cmake --build build --parallel 1"
    assert bound("make -j4 && cargos --parallelism 9") == "make -j4 && cargos --parallelism 9"


def test_the_grader_resolves_a_row_whose_ids_all_pass():
    config = {"FAIL_TO_PASS": ["buffer.move"], "PASS_TO_PASS": ["format.round"]}
    parser = lambda _: {"buffer.move": "PASSED", "format.round": "PASSED"}  # noqa: E731
    assert evaluate(config, "", parser)["resolved"] is True


def test_the_grader_fails_a_row_whose_declared_id_did_not_run():
    config = {"FAIL_TO_PASS": ["buffer.move"], "PASS_TO_PASS": ["format.round"]}
    parser = lambda _: {"buffer.move": "PASSED"}  # noqa: E731
    report = evaluate(config, "", parser)
    assert report["resolved"] is False
    assert report["pass_to_pass"]["unresolved"] == ["format.round"]


def test_the_grader_fails_a_row_whose_regression_test_failed():
    config = {"FAIL_TO_PASS": ["buffer.move"], "PASS_TO_PASS": ["format.round"]}
    parser = lambda _: {"buffer.move": "PASSED", "format.round": "FAILED"}  # noqa: E731
    report = evaluate(config, "", parser)
    assert report["resolved"] is False
    assert report["pass_to_pass"]["failure"] == ["format.round"]


def test_a_legacy_id_resolves_only_when_its_matches_agree():
    agreeing = lambda _: {"test_x[a b]": "PASSED"}  # noqa: E731
    disagreeing = lambda _: {"test_x[a b]": "PASSED", "test_x[a c]": "FAILED"}  # noqa: E731
    config = {"FAIL_TO_PASS": ["test_x[a"], "PASS_TO_PASS": []}
    assert evaluate(config, "", agreeing)["resolved"] is True
    assert evaluate(config, "", disagreeing)["resolved"] is False


@pytest.fixture
def fixture_repository(tmp_path: Path) -> Path:
    repository = tmp_path / "testbed"
    (repository / "src").mkdir(parents=True)
    (repository / "test").mkdir()
    (repository / "src" / "a.cpp").write_text("broken\n")
    (repository / "test" / "t.cc").write_text("original\n")
    for command in (
        ("git", "init", "-q"),
        ("git", "config", "user.name", "Fixture"),
        ("git", "config", "user.email", "fixture@example.test"),
        ("git", "add", "."),
        ("git", "commit", "-qm", "base"),
    ):
        subprocess.run(command, cwd=repository, check=True, capture_output=True)
    return repository


def _stage(
    tmp_path: Path,
    task,
    *,
    rebuild: str = "",
    test: str = "true",
    print_log: str = "true",
    test_patch: str = "",
    parser: str = PARSER,
) -> tuple[Path, Path]:
    """Lay out the grader's /tests directory beside a fixture repository."""
    tests = tmp_path / "tests"
    tests.mkdir()
    for name, data in _resources(task).items():
        if not name.startswith("solution/"):
            (tests / name).write_bytes(data)
    (tests / "test_patch.diff").write_text(test_patch)
    (tests / "log_parser.py").write_text(parser)
    (tests / "config.json").write_text(json.dumps({"FAIL_TO_PASS": ["buffer.move"], "PASS_TO_PASS": []}))
    script = tests / "evaluate.sh"
    script.write_text(swebench_live_multilang._eval_script(rebuild, test, print_log))
    return tests, script


def _model_patch(tmp_path: Path, before: str = "broken", after: str = "fixed") -> Path:
    patch = tmp_path / "model.patch"
    patch.write_text(
        "diff --git a/src/a.cpp b/src/a.cpp\n--- a/src/a.cpp\n+++ b/src/a.cpp\n" f"@@ -1 +1 @@\n-{before}\n+{after}\n"
    )
    return patch


def test_the_rendered_grader_tolerates_a_file_the_image_already_wrote(tmp_path, fixture_repository, monkeypatch):
    """The images were built by running the tests, so an upstream patch collides with their output."""
    task = _task(monkeypatch)
    (fixture_repository / "test-output.log").write_text("from the image build\n")
    tests, script = _stage(
        tmp_path,
        task,
        test_patch="diff --git a/test-output.log b/test-output.log\nnew file mode 100644\n--- /dev/null\n"
        "+++ b/test-output.log\n@@ -0,0 +1 @@\n+from the patch\n",
    )
    result = _run_grader(tmp_path, fixture_repository, tests, script, _model_patch(tmp_path))
    assert result.returncode == 0, result.stderr
    assert (fixture_repository / "test-output.log").read_text() == "from the image build\n"


def test_collect_takes_the_agents_changes_and_not_the_images_own_output(tmp_path, fixture_repository):
    preexisting = tmp_path / "preexisting.txt"
    (fixture_repository / "test-output.log").write_text("from the image build\n")
    preexisting.write_text("test-output.log\n")
    (fixture_repository / "src" / "a.cpp").write_text("fixed\n")
    (fixture_repository / "src" / "added.cpp").write_text("added\n")
    patch = tmp_path / "model.patch"
    script = swebench_live_multilang.COLLECT_PATCH.replace(
        "/tmp/taskcompendium/preexisting-untracked.txt", str(preexisting)
    )
    result = subprocess.run(
        ("bash", "-c", script, "collect-patch", str(patch), "HEAD"),
        cwd=fixture_repository,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    collected = patch.read_text()
    assert "src/a.cpp" in collected and "src/added.cpp" in collected
    assert "test-output.log" not in collected


def _run_grader(tmp_path: Path, repository: Path, tests: Path, script: Path, patch: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(script), str(patch)],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "SWEBENCH_WORKDIR": str(repository),
            "SWEBENCH_TESTS": str(tests),
            "SWEBENCH_LOG": str(tmp_path / "log.txt"),
            "SWEBENCH_COLLECTED": str(tmp_path / "absent-collected.patch"),
        },
    )


def test_the_rendered_grader_passes_an_applied_patch_whose_ids_resolve(tmp_path, fixture_repository, monkeypatch):
    task = _task(monkeypatch)
    tests, script = _stage(
        tmp_path,
        task,
        test_patch=TEST_FILE_PATCH,
    )
    result = _run_grader(tmp_path, fixture_repository, tests, script, _model_patch(tmp_path))
    assert result.returncode == 0, result.stderr
    assert (fixture_repository / "src" / "a.cpp").read_text() == "fixed\n"
    assert (fixture_repository / "test" / "t.cc").read_text() == "updated\n"


def test_the_rendered_grader_fails_when_the_submitted_patch_does_not_apply(tmp_path, fixture_repository, monkeypatch):
    task = _task(monkeypatch)
    tests, script = _stage(tmp_path, task, test_patch=TEST_FILE_PATCH)
    patch = tmp_path / "model.patch"
    patch.write_text(
        "diff --git a/src/absent.cpp b/src/absent.cpp\n--- a/src/absent.cpp\n+++ b/src/absent.cpp\n"
        "@@ -1 +1 @@\n-x\n+y\n"
    )
    result = _run_grader(tmp_path, fixture_repository, tests, script, patch)
    assert result.returncode != 0
    assert "the submitted patch does not apply" in result.stderr


def test_the_rendered_grader_fails_when_the_hidden_test_patch_does_not_apply(tmp_path, fixture_repository, monkeypatch):
    task = _task(monkeypatch)
    tests, script = _stage(
        tmp_path,
        task,
        test_patch="diff --git a/test/absent.cc b/test/absent.cc\n--- a/test/absent.cc\n+++ b/test/absent.cc\n"
        "@@ -1 +1 @@\n-x\n+y\n",
    )
    result = _run_grader(tmp_path, fixture_repository, tests, script, _model_patch(tmp_path))
    assert result.returncode != 0
    assert "the hidden test patch does not apply" in result.stderr


def test_the_rendered_grader_fails_when_the_rebuild_fails(tmp_path, fixture_repository, monkeypatch):
    task = _task(monkeypatch)
    tests, script = _stage(tmp_path, task, rebuild="exit 7", test_patch=TEST_FILE_PATCH)
    result = _run_grader(tmp_path, fixture_repository, tests, script, _model_patch(tmp_path))
    assert result.returncode != 0
    assert "the rebuild command failed" in result.stderr


def test_the_rendered_grader_fails_when_the_row_does_not_resolve(tmp_path, fixture_repository, monkeypatch):
    task = _task(monkeypatch)
    tests, script = _stage(
        tmp_path,
        task,
        test_patch=TEST_FILE_PATCH,
        parser="def parser(log):\n    return {'buffer.move': 'FAILED'}\n",
    )
    result = _run_grader(tmp_path, fixture_repository, tests, script, _model_patch(tmp_path))
    assert result.returncode != 0
    assert json.loads(result.stdout.strip().splitlines()[-1])["resolved"] is False
