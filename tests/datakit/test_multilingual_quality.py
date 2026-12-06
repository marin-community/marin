# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: RUF001  # Preserve exact text in translation examples.
import pytest
from marin.datakit.multilingual_quality import Flag, chat_turns, filter_flags, inspect_turns


@pytest.mark.parametrize(
    ("subset", "prompt", "answer", "expected"),
    [
        (
            "code_de",
            "It seems like you want me to translate an explanation from English to German.",
            "OK.",
            Flag.TRANSLATOR_USER,
        ),
        ("code_fr", "Écrivez un programme.", "Translator's note: The original is missing.", Flag.TRANSLATOR_ASSISTANT),
        ("math_es", r"Calcula x. Escribe la respuesta en \boxed{}.", "El resultado es 5.", Flag.BOX_MISSING),
        ("math_es", "Calcula x.", r"\boxed{ \; }", Flag.BOX_EMPTY),
        ("math_es", "Calcula x.", r"\boxed{\frac{1}{2}", Flag.BOX_UNBALANCED),
        ("math_es", "Calcula x.", r"\boxed{Este es una prueba de oración.}", Flag.BOX_COMMENTARY),
        ("math_ja", "証明してください。", r"因為\(AI\)是角平分線在點\(A\)。\boxed{2}", Flag.HAN_LEAK),
        ("stem_de", "Bestimmen Sie die Masse. 因为我们可以继续计算。", "Antwort: 因为我们可以继续计算。", Flag.HAN_LEAK),
        ("stem_ja", "第一の説明\nB) 二\nC) 三\nD) 四", "解答：B", Flag.MCQ_LABEL_GAP),
        ("stem_pt", "Escolha entre as opções de carga.", "Resposta: B", Flag.MCQ_PREFIX_MISSING),
        ("stem_ja", "選択肢を選べ。\nAnswer: D", "解答：B", Flag.MCQ_PROMPT_ANSWER),
        (
            "code_de",
            "Beispielausgabe\n```\nJA\nKEIN\n```",
            '```python\nprint("YES" if ok else "NO")\n```',
            Flag.SAMPLE_LITERAL_MISMATCH,
        ),
        ("math_ja", "計算せよ。", "<|start_think|>" + "每次" * 500, Flag.THINK_BOUNDARY),
        ("math_ja", "計算せよ。", "<|start_think|>" + "每次" * 500, Flag.REPETITION),
    ],
)
def test_documented_damage(subset, prompt, answer, expected):
    assert expected in inspect_turns([("user", prompt), ("assistant", answer)], subset)


@pytest.mark.parametrize(
    ("subset", "prompt", "answer"),
    [
        ("math_es", "Calcula x.", r"\boxed{\frac{1}{\sqrt{2}}}"),
        ("math_ja", "計算せよ。", r"二次方程式を解くと、\boxed{2} です。"),
        ("math_zh", "计算。", r"因为我们可以继续计算，所以\boxed{2}。"),
        ("stem_fr", "Quelle description est correcte ?\nA) Un\nB) Deux\nC) Trois", "Réponse : B"),
        ("code_de", "Beispielausgabe\n```\nJa\n```", '```python\nprint("JA")\n```'),
        ("code_en", "Translate this excerpt from English to German.", "Alles gut."),
        ("math_ja", "候補解法を比較してください。", "判定: 1"),
        ("code_de", "Vergleiche die Resultate.", "Resultat.\n" + "-" * 80 + "\nFertig."),
    ],
)
def test_valid_rows_are_retained(subset, prompt, answer):
    assert not filter_flags([("user", prompt), ("assistant", answer)], subset)


def test_last_box_controls_answer_quality():
    turns = [("assistant", r"<think>Try \boxed{}.</think>Try \boxed{}. Thus \boxed{\frac{1}{2}}.")]
    assert not filter_flags(turns, "math_de")


def test_reasoning_indicator_is_reported_without_dropping():
    reasoning = "Since we have the value and the relation that we need, we can use this with the result. " * 2
    turns = [("user", "Berechne den Wert."), ("assistant", rf"<think>{reasoning}</think>\boxed{{42}}")]
    assert inspect_turns(turns, "math_de") == {Flag.ENGLISH_THINK_NO_TARGET}
    assert not filter_flags(turns, "math_de")


def test_rendered_roles_preserve_unclosed_think():
    text = (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nBerechne.\n"
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        "<|start_think|>Working<|eot_id|><|end_of_text|>"
    )
    turns = chat_turns(text)
    assert turns == [("user", "Berechne."), ("assistant", "<|start_think|>Working")]
    assert Flag.THINK_BOUNDARY in filter_flags(turns, "math_de")
