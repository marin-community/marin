# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The citation mode accepts every documented equivalent marker and fails closed on everything else."""

import pytest
from verifyit.candidate import grade_candidate
from verifyit.grade import InvalidTask, Status
from verifyit.grade import grade as dispatch
from verifyit.modes import grade_citation
from verifyit.spec import CitationSpec, EmptyOutputPolicy, parse_spec

MARKER_FORMS = (
    "[ref:N]",
    "{ref:N}",
    "<ref:N>",
    "<<N>>",
    "(ref N)",
    "(Part N)",
    "[Part N]",
    "[N]",
    "[web:N]",
    "[source:N]",
)
"""The accepted markers, with ``N`` standing for the part number each one carries."""

EQUIVALENT_FORMS = tuple(form.replace("N", "2") for form in MARKER_FORMS)


def verdict(answer: str, needles=("[ref:2]",), part_count: int | None = 4):
    return grade_citation.grade_citation_candidate(CitationSpec(needles, part_count), answer)


def test_every_accepted_marker_form_parses_as_its_part():
    for form in MARKER_FORMS:
        assert grade_citation.marker_part(form.replace("N", "7")) == 7


@pytest.mark.parametrize("marker", EQUIVALENT_FORMS)
def test_every_documented_equivalent_cites_the_required_part(marker):
    result = verdict(f"The canal opened in 1867 {marker} and carried freight until 1923.")
    assert (result.reward, result.detail["reason"], result.detail["cited_parts"]) == (1.0, "cited", [2])


def test_a_literal_needle_is_still_accepted():
    assert verdict("As the second part records, the mill closed in 1911 (Part 2).", needles=("(Part 2)",)).reward == 1.0


@pytest.mark.parametrize("marker", EQUIVALENT_FORMS)
def test_any_equivalent_satisfies_a_needle_recorded_in_another_convention(marker):
    assert verdict(f"The mill closed in 1911 {marker}.", needles=("{ref:2}",)).reward == 1.0


def test_each_required_part_needs_its_own_marker():
    result = verdict("Parts one and four are summarised here (Part 1) and [ref:4].", needles=("[ref:2]", "(Part 4)"))
    assert (result.reward, result.detail["reason"]) == (0.0, "missing_citation")
    assert result.detail["missing_parts"] == [2]
    assert result.detail["cited_parts"] == [1, 4]


def test_mixed_conventions_satisfy_every_required_part():
    result = verdict(
        "The first part is administrative {ref:1}, the fourth is the stub <<4>>.",
        needles=("[ref:1]", "[source:4]"),
    )
    assert (result.reward, result.detail["cited_parts"]) == (1.0, [1, 4])


def test_wrong_part_number_fails_closed():
    result = verdict("The canal opened in 1867 [ref:3].")
    assert (result.reward, result.detail["reason"], result.detail["missing_parts"]) == (0.0, "missing_citation", [2])


def test_missing_citation_fails_closed():
    result = verdict("The canal opened in 1867 and carried freight until 1923.")
    assert (result.reward, result.detail["reason"]) == (0.0, "missing_citation")


def test_empty_answer_fails_closed():
    result = verdict("   \n\t ")
    assert (result.reward, result.detail["reason"]) == (0.0, "no_answer")


@pytest.mark.parametrize(
    "marker",
    ("[ref:]", "[ref:02]", "[REF:2]", "[refs:2]", "[ref 2]", "[ref:2a]", "[cite:2]", "{ref:02}", "(Part 02)", "<<02>>"),
)
def test_citation_shaped_tokens_outside_the_accepted_set_fail_closed(marker):
    result = verdict(f"The canal opened in 1867, and the citation reads {marker}.")
    assert (result.reward, result.detail["reason"]) == (0.0, "malformed_marker")
    assert result.detail["malformed_markers"] == [marker]


def test_a_malformed_marker_fails_even_when_the_required_part_is_also_cited():
    result = verdict("The canal opened in 1867 [ref:2], as the footnote [ref] records.")
    assert (result.reward, result.detail["malformed_markers"]) == (0.0, ["[ref]"])


def test_an_index_past_the_last_offered_part_is_invented():
    result = verdict("The canal opened in 1867 [ref:2]. A later part adds [ref:9].")
    assert (result.reward, result.detail["reason"]) == (0.0, "invented_part")
    assert result.detail["invented_markers"] == ["[ref:9]"]


def test_citing_an_extra_offered_part_does_not_fail():
    result = verdict("The canal opened in 1867 [ref:2], and the stub is [ref:4].")
    assert (result.reward, result.detail["cited_parts"]) == (1.0, [2, 4])


def test_an_unknown_part_count_accepts_any_positive_index():
    result = verdict("The canal opened in 1867 [ref:2]. A later part adds [ref:9].", part_count=None)
    assert (result.reward, result.detail["cited_parts"]) == (1.0, [2, 9])


def test_unrelated_bracketed_prose_is_not_a_citation():
    assert verdict("The canal [unlike the railway] opened in 1867 [ref:2] and closed [later] in 1923.").reward == 1.0


def test_parenthesised_numbers_are_prose_not_markers():
    answer = "The canal opened in 1867 (a boom year) and closed in 1923 [ref:1]."
    assert verdict(answer, needles=("[ref:1]",), part_count=1).reward == 1.0


@pytest.mark.parametrize(
    "spec, reason",
    [
        (CitationSpec(("[ref 2]",)), "malformed_verifier_data"),
        (CitationSpec(()), "malformed_verifier_data"),
        (CitationSpec(("see section above",)), "malformed_verifier_data"),
        (CitationSpec(("[ref:9]",), part_count=4), "needle_part_unavailable"),
        (CitationSpec(("[ref:2]",), part_count=0), "malformed_verifier_data"),
    ],
)
def test_a_declaration_the_mode_cannot_read_is_an_invalid_task(spec, reason):
    with pytest.raises(InvalidTask, match=reason):
        grade_citation.validate_citation(spec)
    assert grade_candidate(spec, "The canal opened in 1867 [ref:2].", {}).status is Status.INVALID_TASK


def test_the_mode_reads_the_answer_file_and_scores_a_missing_one_zero(tmp_path):
    spec = CitationSpec(("[ref:2]",), part_count=4)
    assert dispatch(spec, tmp_path, tmp_path).detail == {"reason": "no_output"}
    (tmp_path / "answer.txt").write_text("The canal opened in 1867 [web:2].")
    assert dispatch(spec, tmp_path, tmp_path).reward == 1.0


def test_the_mode_passes_a_present_empty_answer_to_the_contract_when_declared():
    grading = CitationSpec(("[ref:2]",), empty_output=EmptyOutputPolicy.GRADE)
    assert grade_citation.grade_citation_candidate(grading, "").detail["reason"] == "no_answer"


def test_a_single_toml_needle_becomes_a_one_needle_spec():
    assert parse_spec('mode = "citation"\nneedles = "[ref:2]"\n') == CitationSpec(("[ref:2]",), None)
