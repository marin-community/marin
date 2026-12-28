# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The language facet a frozen task resolves, and the facets the source API serves."""

import base64
import json
from typing import Any

import pytest
from finestore.rl.curation import LanguageFacetCounts, LanguageFacetReceipt, LanguageRole
from finestore.rl.language_facets import (
    DETECTOR_VERSION,
    LanguageEvidence,
    TaskLanguage,
    UpstreamLanguageIndex,
    build_language_receipt,
    canonical_language,
    detect_task_language,
    language_tag,
    population_digest,
    project_language_tags,
    serve_language_facets,
)


def frozen_row(
    task: dict[str, Any], raw: dict[str, Any] | None = None, *, task_id: str = "task-1", tags: tuple[str, ...] = ()
) -> dict[str, Any]:
    """One curation export row: the normalized task beside its retained source row."""
    return {
        "task_id": task_id,
        "task_json": json.dumps(task),
        "raw_json": json.dumps(raw or {}),
        "tags": list(tags),
        "labels": {},
        "admission": "admitted",
    }


def inline(path: str, payload: Any) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return {
        "path": path,
        "source": {"content_base64": base64.b64encode(text.encode()).decode()},
    }


def patch(*paths: str) -> str:
    return "".join(f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n" for path in paths)


def test_a_gold_patch_names_the_language_the_task_changes():
    """The sealed SWE-rebench package carries its gold patch; its extensions are the target."""
    row = frozen_row({"tags": []}, {"patch": patch("src/lib.rs", "src/main.rs", "tests/it.rs")})
    assert detect_task_language(row) == TaskLanguage("Rust", LanguageEvidence.GOLD_PATCH)


def test_a_test_patch_is_weaker_than_the_gold_patch():
    """A repository task's own change decides before the tests written against it."""
    row = frozen_row({}, {"patch": patch("src/Main.java"), "test_patch": patch("src/MainTest.py")})
    assert detect_task_language(row).language == "Java"
    only_tests = frozen_row({}, {"test_patch": patch("cmd/server/main.go")})
    assert detect_task_language(only_tests) == TaskLanguage("Go", LanguageEvidence.TEST_PATCH)


def test_a_repository_language_is_weaker_than_a_patch():
    """Repository metadata resolves a task whose own patches are absent."""
    row = frozen_row({"tags": []}, {"instance_id": "acme__widget-12", "primary_language": "Rust"})
    assert detect_task_language(row) == TaskLanguage("Rust", LanguageEvidence.REPOSITORY_METADATA)


def test_javascript_and_typescript_stay_distinct():
    """The sealed package keeps the two web languages apart by extension."""
    javascript = frozen_row({"tags": []}, {"patch": patch("web/app.jsx")})
    typescript = frozen_row({"tags": []}, {"patch": patch("web/app.tsx")})
    assert detect_task_language(javascript).language == "JavaScript"
    assert detect_task_language(typescript).language == "TypeScript"


def test_a_verifier_input_language_field_resolves_each_row():
    """The RTL pool's verifier payload names the row's language, so one source carries two."""
    task = {
        "tags": ["rlvr", "single-turn", "verilog"],
        "answer_type": "text",
        "resources": {
            "verifier": [inline("task.json", {"lang": "verilog", "source": "codev_r1"})],
            "assemble": {"source": "```verilog\nmodule m; endmodule\n```"},
        },
    }
    row = frozen_row(task, {"ground_truth": {"code": "module m; endmodule"}})
    assert detect_task_language(row) == TaskLanguage("Verilog", LanguageEvidence.STRUCTURED_TARGET)
    python_row = frozen_row(
        {"resources": {"verifier": [inline("task.json", {"lang": "python"})]}},
        {"prompt": [{"role": "user", "content": "replay the trace"}]},
    )
    assert detect_task_language(python_row).language == "Python"


def test_a_completion_target_names_the_language_of_a_completion_task():
    """CrossCodeEval asks for a required file; its extension is the target, not the prompt's fence."""
    row = frozen_row(
        {"output_paths": ["completion.cs"], "tags": []},
        {"prompt": "Complete the method.\n```python\nprint(1)\n```"},
    )
    assert detect_task_language(row) == TaskLanguage("C#", LanguageEvidence.OUTPUT_CONTRACT)
    python_dominant = frozen_row({"output_paths": ["answer.py"], "tags": []}, {})
    assert detect_task_language(python_dominant).language == "Python"


def test_a_retained_patch_resolves_openswe_rows():
    """OpenSWE keeps its patches, so repository variety adds no language of its own."""
    row = frozen_row({}, {"patch": patch("pkg/module.py", "pkg/tests/test_module.py")})
    assert detect_task_language(row).language == "Python"


def test_a_repack_resolves_through_the_upstream_release_not_its_prompt():
    """A Nemotron SWE repack keeps only an identity; the join supplies the verified target."""
    upstream = [
        frozen_row({"tags": []}, {"patch": patch("django/db/models.py")}, task_id="django__django-1234"),
    ]
    index = UpstreamLanguageIndex.from_rows(upstream)
    repack = frozen_row(
        {"tags": ["agentic", "multi-turn"]},
        {
            "instance_id": "django__django-1234",
            "prompt": "Fix the failing tests.\n```python\nraise ValueError\n```",
        },
    )
    resolved = detect_task_language(repack, upstream=index)
    assert resolved == type(resolved)("Python", LanguageEvidence.UPSTREAM_JOIN)
    unmatched = frozen_row(
        {"tags": ["agentic", "multi-turn"]},
        {"instance_id": "unknown__repo-9", "prompt": "Fix the failing tests.\n```python\nraise ValueError\n```"},
    )
    assert detect_task_language(unmatched, upstream=index) == type(resolved)(None, LanguageEvidence.UNRESOLVED)


def test_a_terminal_harness_is_not_a_language():
    """A command-oriented interaction publishes a terminal facet, not a Bash target."""
    task = {"tags": ["terminal"], "answer_type": "workspace_state", "output_paths": []}
    row = frozen_row(task, {"prompt": "Install the server and leave it running."}, tags=("terminal",))
    assert detect_task_language(row) == TaskLanguage(None, LanguageEvidence.TERMINAL)


def test_an_authored_shell_answer_is_bash():
    """The nl2bash contract answers in a shell program, which is a Bash target."""
    row = frozen_row({"output_paths": ["solution.sh"], "answer_type": "file"}, {"prompt": "List the largest files."})
    assert detect_task_language(row) == TaskLanguage("Shell", LanguageEvidence.OUTPUT_CONTRACT)


def test_a_structured_language_field_outranks_a_patch():
    """An explicit target is the strongest evidence a task carries."""
    row = frozen_row({"labels": {"target_language": "Lean"}}, {"patch": patch("Proof.lean")})
    assert detect_task_language(row) == TaskLanguage("Lean", LanguageEvidence.STRUCTURED_TARGET)


def test_a_corrupt_frozen_row_fails_the_census_rather_than_resolving_nothing():
    """A row whose frozen JSON does not parse is an export defect, not a task without evidence."""
    row = {"task_id": "one", "task_json": "{not json", "raw_json": "{}", "tags": [], "labels": {}}
    with pytest.raises(ValueError, match="task_json"):
        detect_task_language(row)


def test_an_unresolved_row_records_no_facet():
    row = frozen_row({"tags": []}, {"prompt": "Rewrite the failing function."})
    assert detect_task_language(row) == TaskLanguage(None, LanguageEvidence.UNRESOLVED)
    conversation = frozen_row({"tags": []}, {"prompt": "What is the capital of France?"})
    assert detect_task_language(conversation) == TaskLanguage(None, LanguageEvidence.NO_EVIDENCE)


def test_the_atlas_vocabulary_normalizes_aliases_and_tags():
    assert canonical_language("golang") == "Go"
    assert canonical_language("bash") == "Shell"
    assert language_tag("Shell") == "language:bash"
    assert language_tag("C++") == "language:cpp"
    assert language_tag("Delphi/Object Pascal") == "language:object-pascal"
    assert language_tag("Python") == "language:python"


def receipt(**counts: int) -> LanguageFacetReceipt:
    resolved = sum(counts.values())
    return LanguageFacetReceipt(
        source_id="fixture:source",
        detector_version=DETECTOR_VERSION,
        task_digest="0" * 64,
        roles={
            LanguageRole.TRAIN.value: LanguageFacetCounts(
                task_count=resolved + 3,
                resolved_count=resolved,
                unresolved_count=3,
                language_counts=dict(counts),
                evidence_counts={"gold patch": resolved, "task evidence lacks a language": 3},
            )
        },
    )


def test_a_census_partitions_the_population_it_measured():
    rows = [
        (LanguageRole.TRAIN, frozen_row({}, {"patch": patch("a.py")}, task_id="one")),
        (LanguageRole.TRAIN, frozen_row({}, {"patch": patch("a.py")}, task_id="two")),
        (LanguageRole.TRAIN, frozen_row({}, {"patch": patch("main.go")}, task_id="three")),
        (LanguageRole.TRAIN, frozen_row({}, {"prompt": "Rewrite it."}, task_id="four")),
    ]
    result = build_language_receipt(rows, source_id="fixture:source")
    counts = result.roles[LanguageRole.TRAIN.value]
    assert counts.language_counts == {"Go": 1, "Python": 2}
    assert (counts.task_count, counts.resolved_count, counts.unresolved_count) == (4, 3, 1)
    assert result.unresolved_count == 1
    assert result.task_digest == population_digest(["one", "two", "three", "four"])


def test_a_census_with_no_evidence_keeps_every_row_unresolved():
    """A population the census cannot resolve still publishes a complete, partitioned count."""
    rows = [(LanguageRole.EVAL, frozen_row({"tags": []}, {"prompt": "Summarize the passage."}, task_id="one"))]
    counts = build_language_receipt(rows, source_id="fixture:source").roles[LanguageRole.EVAL.value]
    assert counts.language_counts == {}
    assert (counts.task_count, counts.resolved_count, counts.unresolved_count) == (1, 0, 1)
    assert counts.evidence_counts == {"no task evidence": 1}


def test_the_source_api_projects_computed_facets_and_keeps_authored_ones():
    """Computed facets replace stale authored target tags; provenance and
    spoken-language tags stay."""
    receipt_ = receipt(Python=6, Go=2)
    declaration = {
        "id": "TaskTrove:repack",
        "tags": ["agentic", "language:javascript", "language:unknown", "language:zh", "license:mit"],
        "language_facets": receipt_.model_dump(mode="json"),
    }
    served = serve_language_facets(declaration)
    assert served["tags"] == ["agentic", "language:zh", "license:mit", "language:python", "language:go"]
    assert served["language_counts"] == {"Python": 6, "Go": 2}
    assert served["language_facets"] == {
        "detector_version": DETECTOR_VERSION,
        "task_digest": "0" * 64,
        "task_count": 11,
        "unresolved_count": 3,
        "evidence_counts": {"gold patch": 8, "task evidence lacks a language": 3},
    }


def test_a_declaration_without_a_census_keeps_its_authored_facets():
    declaration = {"id": "Marin:legacy", "tags": ["rlvr", "language:python"]}
    assert serve_language_facets(declaration) == declaration
    assert project_language_tags(["language:python"], None) == ["language:python"]


def test_a_stale_authored_slug_is_replaced_by_the_measured_facet():
    tags = project_language_tags(["language:fsharp", "language:object-pascal", "rlvr"], receipt(FSharp=3))
    assert tags == ["rlvr", "language:fsharp"]


def test_projected_facets_are_ordered_by_count_then_language():
    tags = project_language_tags([], receipt(Python=2, TypeScript=5, Java=2))
    assert tags == ["language:typescript", "language:java", "language:python"]
