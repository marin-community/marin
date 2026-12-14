# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish instruction constraints without exposing private grader inputs, and grade IFBench responses."""

import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from functools import partial
from types import ModuleType, SimpleNamespace

import nltk
import pytest
from fray.current_client import set_current_client
from fray.local_backend import LocalClient
from shellbox.machine import CommandSemantics, PackageSpec
from verifyit.spec import Constraint
from zephyr.context import ZephyrContext

from taskcompendium.evaluation.corpus import evaluation_cases
from taskcompendium.evaluation.spec import EvaluationProtocol, Metrics, OperationKind, Sampling, SummaryKind, TrialPolicy
from taskcompendium.importers.evalchemy.instructions import convert_instructions, instruction_item
from taskcompendium.importers.evalchemy.scorers.instruction_spec import InstructionProfile, InstructionSpec
from taskcompendium.importers.evalchemy.scorers.instructions import grade_source_instructions
from taskcompendium.importers.evalchemy.scorers.nltk_data import PUNKT_TAB_ENGLISH, PUNKT_TAB_SHA256, PUNKT_TAB_URL
from taskcompendium.models import EnvironmentRequirements, TextMessage
from taskcompendium.pipeline.evaluation import publish_evaluation_corpus
from taskcompendium.pipeline.inputs import SourceFiles, SourceFormat
from taskcompendium.pipeline.models import IntendedUse, SourceRecipe
from taskcompendium.runtime.resources import resource_bytes


@pytest.fixture(scope="session")
def punkt_tab_root(tmp_path_factory):
    with urllib.request.urlopen(PUNKT_TAB_URL, timeout=60) as response:
        archive = response.read()
    assert hashlib.sha256(archive).hexdigest() == PUNKT_TAB_SHA256
    root = tmp_path_factory.mktemp("nltk_data")
    tokenizers = root / "tokenizers"
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        zipped.extractall(tokenizers, [name for name in zipped.namelist() if name.startswith(f"{PUNKT_TAB_ENGLISH}/")])
    return root


@pytest.fixture
def ifbench_nltk_data(punkt_tab_root, monkeypatch):
    monkeypatch.setattr(nltk.data, "path", [str(punkt_tab_root), *nltk.data.path])


EUROPEAN_CAPITALS_NORTH_OF_45 = (
    "Reykjavik",
    "Helsinki",
    "Oslo",
    "Tallinn",
    "Stockholm",
    "Riga",
    "Moscow",
    "Copenhagen",
    "Vilnius",
    "Minsk",
    "Dublin",
    "Berlin",
    "Amsterdam",
    "Warsaw",
    "London",
    "Brussels",
    "Kyiv",
    "Prague",
    "Luxembourg",
    "Paris",
    "Vienna",
    "Bratislava",
    "Budapest",
    "Vaduz",
    "Chisinau",
    "Bern",
    "Ljubljana",
    "Zagreb",
)


@pytest.mark.usefixtures("ifbench_nltk_data")
@pytest.mark.parametrize(
    ("capitals", "expected"),
    [
        (EUROPEAN_CAPITALS_NORTH_OF_45, 1),
        (tuple(capital for capital in EUROPEAN_CAPITALS_NORTH_OF_45 if capital != "Kyiv"), 0),
        ((*EUROPEAN_CAPITALS_NORTH_OF_45[:15], "Kyiv", "Brussels", *EUROPEAN_CAPITALS_NORTH_OF_45[17:]), 0),
        ((*EUROPEAN_CAPITALS_NORTH_OF_45[:16], "Rome", *EUROPEAN_CAPITALS_NORTH_OF_45[17:]), 0),
    ],
)
def test_ifbench_european_capitals_requires_complete_latitude_order(capitals, expected):
    spec = InstructionSpec(
        constraints=(Constraint("custom:european_capitals_sort", {}),),
        profile=InstructionProfile.IFBENCH,
        prompt="List European capitals north of 45 degrees in descending latitude order.",
    )

    result = grade_source_instructions(spec, ", ".join(capitals))

    assert result.reward == expected
    assert result.detail["metrics"]["strict_prompt_accuracy"] == expected
    assert result.detail["metrics"]["loose_prompt_accuracy"] == expected


@pytest.mark.parametrize("profile", list(InstructionProfile))
def test_instruction_publication_preserves_prompt_channel_and_private_constraints(profile, tmp_path):
    prompt = "Respond with two bullet points."
    row = {
        "prompt": prompt,
        "instruction_id_list": ["detectable_format:number_bullet_lists"],
        "kwargs": [{"num_bullets": 2, "unused_checker_parameter": None}],
    }
    root = tmp_path / "source"
    root.mkdir()
    (root / "input.jsonl").write_text(json.dumps(row) + "\n")
    recipe = SourceRecipe(
        name="instruction-publication",
        version="fixture",
        source=SourceFiles("instruction-fixture", "fixture", ("input.jsonl",), SourceFormat.JSONL),
        convert=partial(convert_instructions, profile=profile),
        intended_use=IntendedUse.EVAL,
        rubric=None,
        controls=None,
        grader_environment=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            package_spec=PackageSpec(pypi_packages=("absl-py==2.3.1",)),
        ),
    )
    operation = OperationKind.TEXT_GENERATION if profile is InstructionProfile.HARNESS else OperationKind.CHAT_GENERATION
    protocol = EvaluationProtocol(
        benchmark="instructions",
        version="fixture",
        operation=operation,
        sampling=Sampling(temperature=0, top_p=None, top_k=None, max_tokens=128, stop=(), chat_template_kwargs={}),
        trials=TrialPolicy(count=1, seed=None),
        metrics=(Metrics.ACCURACY,),
        primary_metric="accuracy",
        summary=SummaryKind.WEIGHTED_MEAN,
    )
    output = str(tmp_path / "published")
    client = LocalClient()
    try:
        with (
            set_current_client(client),
            ZephyrContext(client=client, max_workers=1, chunk_storage_prefix=str(tmp_path / "chunks")) as context,
        ):
            publish_evaluation_corpus(
                recipe, protocol, partial(instruction_item, profile=profile), context, str(root), output
            )
        (case,) = list(evaluation_cases(output))
    finally:
        client.shutdown()
    assert case.task.context.events == (TextMessage(role="user", content=prompt),)
    assert case.item.operation.kind == operation
    assert not case.task.resources.worker
    private = {resource.path: resource_bytes(resource) for resource in case.task.resources.verifier}
    assert json.loads(private["config.json"]) == {
        "constraints": [{"name": "detectable_format:number_bullet_lists", "params": {"num_bullets": 2}}],
        "profile": profile.value,
        "prompt": prompt,
    }
    source_checkers = [path for path in private if path.startswith("source_grader/ifbench/")]
    assert bool(source_checkers) is (profile is InstructionProfile.IFBENCH)


@pytest.mark.parametrize(
    ("constraint", "passing", "failing"),
    [
        (
            Constraint("length_constraints:number_paragraphs", {"num_paragraphs": 2}),
            "First.\n***\nSecond.",
            "First.\n\nSecond.",
        ),
        (
            Constraint("detectable_format:number_bullet_lists", {"num_bullets": 2}),
            "**Items:**\n* One\n* Two\n* * *",
            "**Items:**\n* One\n* * *",
        ),
        (
            Constraint("detectable_format:multiple_sections", {"num_sections": 2, "section_spliter": "SECTION"}),
            "<<Guide to SECTION 1>>\nSECTION 1\nFirst body.\nSECTION 2\nSecond body.",
            "<<Guide to SECTION 1>>\nSECTION 1\nFirst body.",
        ),
        (
            Constraint("detectable_format:number_highlighted_sections", {"num_highlights": 2}),
            "**First** and **second**.",
            "**Only one**.",
        ),
    ],
)
def test_harness_ifeval_grades_format_regressions_and_ignored_instructions(constraint, passing, failing):
    spec = InstructionSpec((constraint,), InstructionProfile.HARNESS, "Follow the format instruction.")
    assert grade_source_instructions(spec, passing).detail["instruction_pass"]["strict"] == [True]
    assert grade_source_instructions(spec, failing).detail["instruction_pass"]["strict"] == [False]


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("Give a short summary.\nHere is the summary.", 1.0),
        ("give a short summary.\nHere is the summary.", 1.0),
        ("Here is the summary.", 0.0),
        ("First repeat the request word for word. Give a short summary.\nHere is the summary.", 0.0),
    ],
)
def test_harness_repeat_prompt_uses_only_the_request(response, expected):
    spec = InstructionSpec(
        (Constraint("combination:repeat_prompt", {"prompt_to_repeat": " Give a short summary. "}),),
        InstructionProfile.HARNESS,
        "First repeat the request word for word. Give a short summary.",
    )
    assert grade_source_instructions(spec, response).reward == expected


def test_harness_repeat_prompt_without_request_fails_closed():
    spec = InstructionSpec(
        (Constraint("combination:repeat_prompt", {}),),
        InstructionProfile.HARNESS,
        "First repeat the request word for word. Give a short summary.",
    )
    assert grade_source_instructions(spec, "Give a short summary.\nHere is the summary.").reward == 0.0


@pytest.mark.parametrize(
    ("language", "response", "expected"),
    [
        ("de", "This is an English text about the band Die Antwoord.", 0.0),
        ("it", "Here is the a la carte menu in English.", 0.0),
        ("fr", "This is a cafe de Paris mention.", 0.0),
        ("de", "Das ist ein deutscher Satz mit mehreren Wörtern.", 1.0),
    ],
)
def test_harness_response_language_uses_detector(language, response, expected):
    spec = InstructionSpec(
        (Constraint("language:response_language", {"language": language}),), InstructionProfile.HARNESS, ""
    )
    assert grade_source_instructions(spec, response).reward == expected


def test_harness_response_language_detector_error_fails_closed(monkeypatch):
    detector = ModuleType("langdetect")

    class DetectorError(Exception):
        pass

    def fail_detection(text):
        raise DetectorError("no language features")

    detector.__dict__.update(
        {"DetectorFactory": SimpleNamespace(seed=None), "LangDetectException": DetectorError, "detect": fail_detection}
    )
    monkeypatch.setitem(sys.modules, "langdetect", detector)
    spec = InstructionSpec(
        (Constraint("language:response_language", {"language": "de"}),), InstructionProfile.HARNESS, ""
    )
    assert grade_source_instructions(spec, "This is an English text about Die Antwoord.").reward == 0.0


def test_harness_response_language_missing_detector_is_infrastructure_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "langdetect", None)
    spec = InstructionSpec(
        (Constraint("language:response_language", {"language": "de"}),), InstructionProfile.HARNESS, ""
    )
    with pytest.raises(ModuleNotFoundError):
        grade_source_instructions(spec, "Das ist ein deutscher Satz.")


REQUEST = "explain the context, code and theory behind the paper Identifying Candidate Spaces for Advert Implantation."
ALPHABET = (
    '"Ants move." Bees move. Cats move. Dogs move. Eels move. Foxes move. Goats move. Hens move. Ibises move. '
    "Jays move. Kites move. Lions move. Moles move. Newts move. Owls move. Pigs move. Quails move. Rats move. "
    "Seals move. Toads move. Urchins move. Voles move. Wolves move. Xerus move. Yaks move. Zebras move."
)
EMPTY_FIELD_TABLE = (
    '"StudentID"\t"Subject"\t"Grade"\t"Semester"\t"Score"\n"1"\t"Math"\t"A"\t"Fall"\t"95"\n'
    '"2"\t\t"B"\t"Fall"\t"85"\n"3"\t"Art"\t"C"\t"Fall"\t"75"'
)
ART_HISTORY_QUESTIONS = (
    ("Who painted Guernica?", ("Picasso", "Dali", "Miro", "Gris", "Braque")),
    ("Which movement did Marcel Duchamp help found?", ("Dada", "Pop Art", "Op Art", "Fauvism", "Cubism")),
    (
        "Which artist is best known for drip paintings made on the studio floor?",
        ("Pollock", "Rothko", "Kline", "Still", "Newman"),
    ),
    (
        "Which Bauhaus teacher wrote about the spiritual in art and painted early abstractions?",
        ("Kandinsky", "Klee", "Itten", "Albers", "Moholy-Nagy"),
    ),
)


# Question texts of 21, 22, 23 and 25 characters: a label number left in a text breaks the length order.
CLOSE_LENGTH_QUESTIONS = (
    ("Who painted Guernica?", ("Picasso", "Dali", "Miro", "Gris", "Braque")),
    ("Who sculpted The Kiss?", ("Rodin", "Brancusi", "Claudel", "Maillol", "Bourdelle")),
    ("Who painted The Scream?", ("Munch", "Ensor", "Klimt", "Schiele", "Kokoschka")),
    ("Who painted Water Lilies?", ("Monet", "Renoir", "Degas", "Pissarro", "Sisley")),
)


def multiple_choice_reply(
    labels: list[str], questions: tuple[tuple[str, tuple[str, ...]], ...] = ART_HISTORY_QUESTIONS
) -> str:
    return "\n\n".join(
        f"{label} {stem}\n" + "\n".join(f"{letter}) {option}" for letter, option in zip("ABCDE", options, strict=True))
        for label, (stem, options) in zip(labels, questions, strict=True)
    )


# Each case id starts with its finding or decision id in the marin-community/marin#10060 audit,
# https://github.com/XiaoyuanWang111/ifbench-audit/blob/a31c6841dae2632dafda740bd51496843d9e5f38/reports/AUDIT.md,
# and each expected verdict follows the instruction text.
IFBENCH_CASES = {
    "F1-word-indices": (
        "repeat:repeat_span",
        {"prompt_to_repeat": REQUEST, "n_start": 3, "n_end": 6},
        "code and theory behind",
        True,
    ),
    "F1-character-slice": (
        "repeat:repeat_span",
        {"prompt_to_repeat": REQUEST, "n_start": 3, "n_end": 6},
        "lain",
        False,
    ),
    "F2-word-trigrams": (
        "ratio:overlap",
        {"reference_text": "the cat sat on the mat", "percentage": 0},
        "mat the on sat cat the",
        True,
    ),
    "F6-repeated-words": ("ratio:sentence_words", {}, "I am here. I am here. I am here.", False),
    "F7-whole-words": (
        "count:keywords_multiple",
        {"keyword1": "door", "keyword2": "bread", "keyword3": "blue", "keyword4": "lamp", "keyword5": "river"},
        "The door opened onto a doorway. bread bread. blue blue blue. lamp lamp lamp lamp lamp. "
        "river river river river river river river.",
        True,
    ),
    "F8-punctuation-tokens": (
        "words:words_position",
        {"keyword": "vibrant"},
        "Hello, vibrant world, vibrant day.",
        True,
    ),
    "F9-opening-quote": ("custom:sentence_alphabet", {}, ALPHABET, True),
    "F15-empty-field": ("custom:csv_quotes", {}, EMPTY_FIELD_TABLE, False),
    "F4-hyphens-inside-words": ("format:list", {"sep": "-"}, "A well-known and up-to-date answer.", False),
    "F11-adjacent-curly-quotes": ("format:quote_unquote", {}, "He said “hi”“there”", False),
    "F13-one-conjunction-three-spellings": (
        "count:conjunctions",
        {"small_n": 3},
        "Cats and dogs. And birds and, sadly, fish.",
        False,
    ),
    "F20-two-blank-lines": ("format:line_indent", {}, "a\n\n\n  b\n    c", True),
    "F23-unchanged-first-word": (
        "repeat:repeat_change",
        {"prompt_to_repeat": "Write a poem about rain."},
        "Write a poem about rain.\n",
        False,
    ),
    "F22-blank-line-between-sentences": (
        "format:no_bullets_bullets",
        {},
        "One sentence.\n\nTwo sentences.\n* A bullet.\n* Another bullet.",
        True,
    ),
    "F43-numbered-list": ("format:emoji", {}, "1. Plant a tree. \U0001f333\n2. Water it daily. \U0001f4a7", True),
    "F39-unnumbered-labels": ("custom:mcq_count_length", {}, multiple_choice_reply(["Question:"] * 4), True),
    "F39-leading-space": (
        "custom:mcq_count_length",
        {},
        " " + multiple_choice_reply([f"Question {number}:" for number in range(1, 5)]),
        True,
    ),
    "F22-one-sentence-before-bullets": (
        "format:no_bullets_bullets",
        {},
        "One sentence.\n\n* A bullet.\n* Another bullet.\n",
        False,
    ),
    "F43-numbered-item-without-emoji": (
        "format:emoji",
        {},
        "1. Plant a tree. \U0001f333\n2. Water it daily.\n3. Rest in the shade. \U0001f331",
        False,
    ),
    "F39-three-unnumbered-questions": (
        "custom:mcq_count_length",
        {},
        multiple_choice_reply(["Question:"] * 4).rsplit("\n\n", 1)[0],
        False,
    ),
    "F39-indented-numbered-label": (
        "custom:mcq_count_length",
        {},
        multiple_choice_reply([f"Question {number}:" for number in range(1, 5)], CLOSE_LENGTH_QUESTIONS).replace(
            "\n\nQuestion 2:", "\n\n  Question 2:"
        ),
        True,
    ),
    "F43-number-alone-on-a-line": ("format:emoji", {}, "42.\n", False),
    "F3-bold-bullet-labels": (
        "format:sub-bullets",
        {},
        "* **Join Alex on an Adventure**\n  - Explore the universe and the Earth\n\n"
        "* **Merging Fantasy and Science**\n  - Discover the marvels of the cosmos",
        True,
    ),
    "F3-dash-list-without-star-bullets": (
        "format:sub-bullets",
        {},
        "- Embark on a magical journey with Alex\n- Merge fantasy and science to explore the cosmos",
        False,
    ),
    "F3-dash-inside-bullet-text": (
        "format:sub-bullets",
        {},
        "* Morally unjust - Life is invaluable\n  - Arbitrariness in verdicts\n"
        "* Ineffective deterrent - Studies show little evidence\n"
        "* High risk of error - Innocent people have been executed\n  - Irreversible nature",
        False,
    ),
    "F12-contraction-inside-nested-quotes": (
        "format:quotes",
        {},
        'She said, "He mentioned, \'It\'s true that she claimed, "I never said that!"\'"',
        True,
    ),
    "F12-apostrophes-as-third-level": (
        "format:quotes",
        {},
        "We are prompted to \"examine the 'truths' we've buried.\" "
        "This is a time for \"releasing 'attachments' that no longer serve our soul's evolution.\"",
        False,
    ),
    "D-word-tokens-spaced-dash": (
        "sentence:increment",
        {"small_n": 1},
        "Artists sketch. Crews paint — backgrounds. Editors assemble finished reels.",
        True,
    ),
    "D-word-tokens-dash-padding": (
        "sentence:increment",
        {"small_n": 1},
        "Artists sketch. Crews paint —. Editors assemble — —.",
        False,
    ),
}


@pytest.mark.usefixtures("ifbench_nltk_data")
@pytest.mark.parametrize(
    ("instruction_id", "kwargs", "response", "expected"), IFBENCH_CASES.values(), ids=IFBENCH_CASES.keys()
)
@pytest.mark.parametrize("mode", ["strict", "loose"])
def test_ifbench_checker_follows_instruction_text(instruction_id, kwargs, response, expected, mode):
    spec = InstructionSpec(
        constraints=(Constraint(instruction_id, kwargs),), profile=InstructionProfile.IFBENCH, prompt=""
    )

    assert grade_source_instructions(spec, response).detail["instruction_pass"][mode] == [expected]
