# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from verifyit.spec import (
    CitationSpec,
    Compare,
    Constraint,
    EmptyOutputPolicy,
    ExactSpec,
    FunctionCall,
    IfevalSpec,
    JsonSchemaSpec,
    MathProfile,
    MathSpec,
    MathType,
    McqExtraction,
    McqSpec,
    NumericSpec,
    PredictedActionSpec,
    ProgramRunner,
    PytestSpec,
    ReasoningGymSpec,
    SchemaFormat,
    SchemaResponse,
    StdioSpec,
    StructuredExactSpec,
    UnsolvableSpec,
    parse_spec,
    render_spec,
    spec_from_table,
)
from verifyit.spec import (
    TestIdMatching as IdMatching,
)


def test_round_trip_every_field_kind():
    specs = [
        UnsolvableSpec(output="/app/final.txt"),
        McqSpec(expected="C", options=5),
        McqSpec(
            expected="C",
            options=4,
            extraction=McqExtraction.SUPERGPQA_BENCHMARK,
            option_texts=("4", "6", "7", "{9}"),
        ),
        StructuredExactSpec(expected={"values": [None, True, 1, 1.0, {"text": "value"}]}),
        StructuredExactSpec(expected=None, empty_output=EmptyOutputPolicy.GRADE),
        PredictedActionSpec(
            expected_calls=(FunctionCall("lookup", {"values": [None, True, 1, 1.0, {"text": "value"}]}),),
            numeric_tolerance=0.01,
        ),
        MathSpec(expected="(1, 2)", math_type=MathType.TUPLE),
        MathSpec(expected="0.5", profile=MathProfile.BOXED),
        NumericSpec(expected="42", tolerance_abs=0.1, tolerance_rel=0.01, rounding=2),
        JsonSchemaSpec(schema="schema.xml", format=SchemaFormat.XML),
        JsonSchemaSpec(
            response=SchemaResponse.TOOL_CALL,
            tool="report",
            payload_key="payload",
            conversation="conversation.json",
        ),
        ExactSpec(expected=("a", "b"), ordered=False, strip_outer_whitespace=False),
        IfevalSpec(constraints=(Constraint("last_word:last_word_answer", {"last_word": "contest"}),)),
        CitationSpec(needles=("[ref:2]", "(Part 4)"), part_count=4),
        StdioSpec(command="python3 /app/main.py", compare=Compare.FLOAT, special_judge="judge.py", min_cases=3),
        StdioSpec(runner=ProgramRunner.PYTHON_CASES, cases="cases.json", output="/app/answer.txt"),
        PytestSpec(setup="uv init", setup_failure_is_infra=True),
        PytestSpec(batch_size=40, id_matching=IdMatching.UNIQUE_PREFIX),
    ]
    for spec in specs:
        assert parse_spec(render_spec(spec)) == spec


def test_single_string_becomes_tuple_and_none_is_omitted():
    spec = parse_spec('mode = "exact"\nexpected = "42"\n')
    assert spec == ExactSpec(expected=("42",))
    assert "special_judge" not in render_spec(StdioSpec(command="./a.out"))


def test_large_repository_test_id_lists_round_trip():
    # SWE-smith repositories can carry thousands of parametrized PASS_TO_PASS IDs.
    ids = tuple(f'tests/test_schema.py::test_schema[case-{i}-"quoted"-\\-\n-λ]' for i in range(10_000))
    spec = PytestSpec(must_pass=ids[:2], must_not_break=ids)
    assert parse_spec(render_spec(spec)) == spec


@pytest.mark.parametrize(
    "text, message",
    [
        ('expected = "C"\n', "no mode"),
        ('mode = "mcq"\n', r"requires \['expected'\]"),
        ('mode = "mcq"\nexpected = "C"\nbogus = 1\n', r"does not accept \['bogus'\]"),
        ('mode = "mcq"\nexpected = 3\n', "expects str"),
        ('mode = "nope"\n', "nope"),
        ('mode = "pytest"\nsetup_failure_is_infra = "true"\n', "expects bool"),
        ('mode = "exact"\nexpected = [1]\n', "expects strings"),
        ('mode = "mcq"\nexpected = "A"\noptions = true\n', "expects an integer"),
        ('mode = "predicted_action"\nexpected_calls = 1\n', "expects a list of function calls"),
        ('mode = "citation"\n', r"requires \['needles'\]"),
    ],
)
def test_malformed_specs_are_rejected(text, message):
    with pytest.raises(ValueError, match=message):
        parse_spec(text)


def test_exact_substring_roundtrip_and_default_compatibility():
    spec = ExactSpec(("Paris",), substring=True)
    assert parse_spec(render_spec(spec)) == spec
    assert parse_spec('mode = "exact"\nexpected = "Paris"\n').substring is False


def test_exact_substring_rejects_non_boolean_toml():
    with pytest.raises(ValueError, match="expects bool"):
        parse_spec('mode = "exact"\nexpected = "Paris"\nsubstring = 1\n')


def test_reasoning_gym_params_roundtrip_and_legacy_default():
    configured = ReasoningGymSpec(dataset="decimal_arithmetic", params="params.json")
    assert parse_spec(render_spec(configured)) == configured
    legacy = parse_spec('mode = "reasoning-gym"\ndataset = "decimal_arithmetic"\n')
    assert legacy.params is None
    assert "params" not in render_spec(legacy)


@pytest.mark.parametrize(
    "mode,fields",
    [
        ("unsolvable", {}),
        ("predicted_action", {"expected_calls": [{"name": "lookup", "arguments": {"id": 1}}]}),
        ("mcq", {"expected": "A"}),
        ("math", {"expected": "1"}),
        ("numeric", {"expected": "1", "tolerance_abs": 0.0, "tolerance_rel": 0.0}),
        ("exact", {"expected": [""]}),
        ("json-schema", {}),
        ("xml-elements", {"required": ["answer"]}),
        ("csv-columns", {"required": ["answer"]}),
        ("ifeval", {"constraints": [{"name": "punctuation:no_comma"}]}),
        ("citation", {"needles": ["[ref:2]"]}),
        ("reasoning-gym", {"dataset": "decimal_arithmetic"}),
        ("cascade", {}),
        ("litmus", {}),
        ("judge", {"references": ["reference"]}),
    ],
)
def test_output_modes_materialize_and_render_explicit_empty_policy(mode, fields):
    default = spec_from_table({"mode": mode, **fields})
    assert default.empty_output is EmptyOutputPolicy.ZERO
    assert 'empty_output = "zero"' in render_spec(default)
    configured = spec_from_table({"mode": mode, **fields, "empty_output": "grade"})
    assert configured.empty_output is EmptyOutputPolicy.GRADE
    assert parse_spec(render_spec(configured)) == configured
    with pytest.raises(ValueError):
        spec_from_table({"mode": mode, **fields, "empty_output": "reward_half"})


@pytest.mark.parametrize(
    "text",
    [
        "mode = 'structured_exact'\nexpected = '{\"value\":1,\"value\":2}'\n",
        "mode = 'predicted_action'\n[[expected_calls]]\nname = 'submit'\narguments = '{\"value\":1,\"value\":2}'\n",
    ],
)
def test_embedded_private_json_rejects_duplicate_keys(text):
    with pytest.raises(ValueError):
        parse_spec(text)


def test_judge_label_tables_coerce_numbers():
    spec = parse_spec('mode = "judge"\nlabel_scores = { yes = 1, no = 0 }\nlabel_metrics = { yes = { score = 2 } }\n')
    assert spec.label_scores == {"yes": 1.0, "no": 0.0}
    assert spec.label_metrics == {"yes": {"score": 2.0}}
    assert all(type(score) is float for score in spec.label_scores.values())
    assert all(type(metric) is float for table in spec.label_metrics.values() for metric in table.values())
    assert parse_spec(render_spec(spec)) == spec


def test_judge_label_tables_reject_non_numbers():
    with pytest.raises(ValueError, match="expects a table of numbers"):
        parse_spec('mode = "judge"\nlabel_scores = "yes"\n')
    with pytest.raises(ValueError, match="expects a number"):
        parse_spec('mode = "judge"\nlabel_scores = { yes = "1" }\n')
    with pytest.raises(ValueError, match="expects a table of number tables"):
        parse_spec('mode = "judge"\nlabel_metrics = { yes = 2 }\n')


@pytest.mark.parametrize(
    "stored,current",
    [
        ("answer_line", "final_choice"),
        ("supergpqa_reference", "supergpqa_benchmark"),
        ("medmcqa_cot_reference", "medmcqa_benchmark"),
    ],
)
def test_stored_mcq_extraction_names_upgrade_to_the_current_names(stored, current):
    spec = spec_from_table({"mode": "mcq", "expected": "A", "options": 4, "extraction": stored})
    assert spec.extraction.value == current
