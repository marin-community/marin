# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from marin.datakit.multilingual_math import MathReplyDefect, multilingual_math_defect

GOOD_PT = (
    "Portanto\n\n\\[\n\\begin{aligned}\nx &= 2,\\\\\ny &= 3.\n\\end{aligned}\n\\]\n\n\\[\n\\boxed{\\dfrac{32}{33}}\n\\]"
)


@pytest.mark.parametrize(
    ("reply", "language"),
    [
        (GOOD_PT, "pt"),
        ("O conjunto é \\(\\{1,2\\}\\), logo \\[\\boxed{\\left\\{1,2\\right\\}}\\]", "pt"),
        ("答えは\n\n\\[\n\\boxed{\\text{存在しない}}\n\\]", "ja"),
        ("Julgamento: 0", "pt"),
        ("```python\nd = {1: 2\n```\n결과는 \\(\\boxed{3}\\)입니다.", "ko"),
        ("\\(\\neq\\) और \\(\\nabla f\\) का उपयोग करके \\[\\boxed{0}\\]", "hi"),
        ("모든 경우를 확인하면\n\n\\[\n\\boxed{n+2}\n\\]\n\nThis holds for every integer.", "ko"),
        (
            "\\[\n\\begin{aligned} abc+def+ghi &= jkl+mno+pqr\\\\ "
            "stu+vwx &= yza+bcd+efg+hij+klm+nop+qrs \\end{aligned}\n\\]",
            "ko",
        ),
    ],
)
def test_clean_replies_pass(reply, language):
    assert multilingual_math_defect(reply, language) is None


@pytest.mark.parametrize(
    ("reply", "language", "defect"),
    [
        ("मान लें \\n\\n\\[\\nL=5000\\n\\]\\n\\nइसलिए \\boxed{755}", "hi", MathReplyDefect.FLATTENED_NEWLINES),
        ("Assim\n\n\\[\n\\begin{aligned\nf(x)&=x\n\\end{aligned}\n\\]", "pt", MathReplyDefect.BROKEN_LATEX),
        ("\\[\nw^{2=z\\,(1-z).\n\\]", "ko", MathReplyDefect.BROKEN_LATEX),
        ("\\[\n\\#\\{\\text{$n$의 자릿수\\}.\n\\]", "ko", MathReplyDefect.BROKEN_LATEX),
        ("\\[\n\\sum c_i v_i=0\\qquad(\\text{모든 }i에 대해 }c_i\\neq0).\n\\]", "ko", MathReplyDefect.BROKEN_LATEX),
        ("Resposta:\n\\[\n\\boxed{\\displaystyle f(A)=C\\ \\text{para todo }A\n\\]", "pt", MathReplyDefect.BROKEN_LATEX),
        ("\\[\\begin{cases}x\\end{array}\\]", "pt", MathReplyDefect.BROKEN_LATEX),
        ("Logo \\[x}=1,\\quad y^{2=4\\]", "pt", MathReplyDefect.BROKEN_LATEX),
        (
            "Hence the boxed expression gives the exact number of admissible trajectories, "
            "since every path stays between the lines.\n\n\\[\\boxed{n+2}\\]",
            "ko",
            MathReplyDefect.MISSING_SCRIPT,
        ),
    ],
)
def test_damaged_replies_are_flagged(reply, language, defect):
    assert multilingual_math_defect(reply, language) == defect


@pytest.mark.parametrize("language", ["ko-KR", "korean", "en"])
def test_unknown_language_is_rejected(language):
    with pytest.raises(ValueError, match="Unsupported"):
        multilingual_math_defect("\\[\\boxed{1}\\]", language)
