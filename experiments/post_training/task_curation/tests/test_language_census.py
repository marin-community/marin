# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import base64
import io
import tarfile

from experiments.post_training.task_curation.language_census import (
    ArchiveReference,
    CohortSource,
    EvidenceStrength,
    FrozenLoad,
    LanguageVerdict,
    SourceCensus,
    archive_files,
    classify_archive,
    classify_task,
    created_implementation_language,
    find_resource,
    gold_patch_language,
    supported_totals,
)


def test_a_declared_file_deliverable_names_the_language():
    task = {"answer_type": "file", "output_paths": ["/workspace/app/index.ts"]}

    verdict = classify_task(task, "Implement the widget.", "fixture:source")

    assert verdict == LanguageVerdict("typescript", EvidenceStrength.STRUCTURED, "deliverable_file")


def test_a_declared_tag_outranks_prompt_text():
    task = {"tags": ["agentic", "language:javascript"]}

    verdict = classify_task(task, "Write the program in Python.", "fixture:source")

    assert verdict.language == "javascript"
    assert verdict.evidence == "declared_tag"


def test_a_node_gold_patch_separates_javascript_from_typescript():
    patch = b"--- a/src/a.js\n+++ b/src/a.js\n--- a/src/b.mjs\n+++ b/src/b.mjs\n"

    assert gold_patch_language(patch) == "javascript"
    assert gold_patch_language(b"+++ b/src/a.ts\n+++ b/src/b.tsx\n") == "typescript"


def test_a_node_task_without_a_gold_patch_stays_unresolved():
    task = {"labels": {"swe_rebench_base_group": "node"}}

    verdict = classify_task(task, "Fix the Node.js bug.", "fixture:source")

    assert verdict.language == "node_unknown"
    assert verdict.strength is EvidenceStrength.STRUCTURED


def test_only_the_implementation_path_a_task_creates_counts():
    requested = "Create the module at /app/lib/render.js and keep the API stable."
    listed = "The repository contains src/a.js, src/b.js, and src/c.js."

    assert created_implementation_language(requested) == "javascript"
    assert created_implementation_language(listed) is None


def test_threejs_javascript_needs_the_required_module():
    javascript = "Build it with Three.js from cdnjs in one HTML file."
    html_only = "Clothespin grip demonstration\n\nSave the complete HTML file at `/workspace/scene.html`."

    assert classify_task({}, javascript, "ccore:ThreeJS-3D-Scenes-v2").language == "javascript"
    assert classify_task({}, html_only, "ccore:ThreeJS-3D-Scenes-v2").language == "html"


def test_prompt_only_evidence_is_recorded_separately():
    verdict = classify_task({}, "Write this utility in JavaScript.", "fixture:source")

    assert verdict == LanguageVerdict("javascript", EvidenceStrength.PROMPT, "prompt_javascript")


def _archive(names: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, payload in names.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


def test_a_legacy_archive_is_classified_from_the_file_it_asks_for():
    files = archive_files(
        _archive(
            {
                "instruction.md": b"Create a CommonJS module at /app/index.js that exports the helper.",
                "tests/test_solution.js": b"require('/app/index.js');",
            }
        )
    )

    verdict = classify_archive(files, "TaskTrove:laion__exp_rpt_stack-jest-v5")

    assert verdict == LanguageVerdict("javascript", EvidenceStrength.STRUCTURED, "created_implementation_path")


def test_an_archive_reference_round_trips_repo_revision_and_path():
    reference = ArchiveReference.parse("open-thoughts/TaskTrove@abc123:config/tasks.parquet")

    assert reference == ArchiveReference("open-thoughts/TaskTrove", "abc123", "config/tasks.parquet")


def test_totals_skip_folded_sources_and_non_executable_graders():
    def source(source_id: str, parent: str | None) -> CohortSource:
        return CohortSource(source_id, "Available", "train", None, None, "unit-tests", parent)

    load = FrozenLoad(
        "load", 67, {name: source(name, parent) for name, parent in (("top", None), ("folded", "top"), ("judged", None))}
    )
    top = SourceCensus(source_id="top", artifact=None, executable=True)
    top.structured["javascript"] = 7
    top.javascript_positive_controls = 2
    folded = SourceCensus(source_id="folded", artifact=None, executable=True)
    folded.structured["javascript"] = 5
    judged = SourceCensus(source_id="judged", artifact=None, executable=False)
    judged.structured["javascript"] = 11

    totals = supported_totals([top, folded, judged], load)

    assert totals["javascript_structured"] == 7
    assert totals["javascript_with_positive_control"] == 2
    assert totals["top_level_sources"] == ["top"]


def test_a_node_task_resolves_its_inline_gold_patch():
    patch = b"diff --git a/src/a.js b/src/a.js\n+++ b/src/a.js\n"
    task = {
        "labels": {"swe_rebench_base_group": "node"},
        "resources": {
            "oracle": [
                {
                    "path": "solution/gold.patch",
                    "source": {"kind": "inline_file", "content_base64": base64.b64encode(patch).decode()},
                }
            ]
        },
    }

    assert find_resource(task, "solution/gold.patch") == patch
    assert classify_task(task, "", "SWE-rebench:fixture").language == "javascript"
