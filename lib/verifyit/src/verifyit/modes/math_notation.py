# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Normalize whole answers written with Unicode roots or English fractions."""

import re
from types import MappingProxyType

from verifyit.modes.extract import strip_math_delimiters

_NUMBER = r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
MATH_UNITS = r"mm|cm|m|km|mg|g|kg|mL|L|ft|miles?|meters?|kilometers?|centimeters?|inches?|feet|units?|dollars?"
_ROOT = re.compile(
    rf"(?P<sign>[+-]?)\s*(?P<coefficient>{_NUMBER})?\s*√\s*"
    rf"(?P<radicand>{_NUMBER}|\([0-9.+*/^() -]+\))"
    rf"(?:\s*/\s*(?P<divisor>{_NUMBER}))?"
    rf"(?P<unit>\s+(?:{MATH_UNITS}))?",
    re.IGNORECASE,
)
_CARDINALS: MappingProxyType[str, int] = MappingProxyType(
    {
        word: number
        for number, word in enumerate(
            "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
            "fifteen sixteen seventeen eighteen nineteen twenty".split()
        )
    }
)
_DENOMINATORS = MappingProxyType(
    {
        "half": 2,
        "halves": 2,
        "quarter": 4,
        "quarters": 4,
        **{
            form: number
            for number, word in enumerate("third fourth fifth sixth seventh eighth ninth tenth".split(), 3)
            for form in (word, word + "s")
        },
    }
)
_FRACTION = re.compile(
    rf"(?:(?P<negative>minus|negative)\s+)?"
    rf"(?:(?P<whole>{'|'.join(_CARDINALS)})\s+and\s+)?"
    rf"(?P<numerator>{'|'.join(_CARDINALS)}|a)[ -]+(?P<denominator>{'|'.join(_DENOMINATORS)})",
    re.IGNORECASE,
)


def normalize_math_notation(text: str, *, strip_units: bool) -> str:
    """Translate supported notation to LaTeX or return an empty string for an invalid form."""
    value = strip_math_delimiters(text)
    if "√" in value:
        root_text = value.replace("\N{MINUS SIGN}", "-")
        root = _ROOT.fullmatch(root_text)
        if root is None or (root["unit"] and not strip_units):
            return ""
        radicand = root["radicand"]
        result = rf"{root['sign']}{root['coefficient'] or ''}\sqrt{{{radicand}}}"
        return rf"\frac{{{result}}}{{{root['divisor']}}}" if root["divisor"] else result
    if fraction := _FRACTION.fullmatch(value):
        numerator = _CARDINALS.get(fraction["numerator"].lower(), 1)
        denominator = _DENOMINATORS[fraction["denominator"].lower()]
        result = rf"\frac{{{numerator}}}{{{denominator}}}"
        if fraction["whole"]:
            whole = _CARDINALS[fraction["whole"].lower()]
            if numerator >= denominator:
                return ""
            result = rf"\left({whole}+{result}\right)"
        return "-" + result if fraction["negative"] else result
    return text
