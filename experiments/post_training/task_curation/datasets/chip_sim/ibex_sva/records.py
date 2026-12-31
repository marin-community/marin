# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Records derived from the SECDED assertion bundles shipped in lowRISC/ibex's vendored IP.

The Ibex repository vendors lowRISC's ``prim`` library, including its generated SECDED
encoder/decoder pairs, a formal testbench that injects up to two bit errors into the encoded word,
and a bound SystemVerilog assertion bundle (``fpv/vip/prim_secded_*_assert_fpv.sv``) that states the
single-error, double-error, correction and syndrome properties. Each record asks for that assertion
bundle; the grader proves the submission on the shipped RTL and requires it to find a counterexample
on two RTL mutants, so assertions that are vacuous or weaker than the specification do not qualify.

Only the standard library is imported here: the reader also runs inside the chip image during
in-region grader validation.
"""

import re
from dataclasses import dataclass
from pathlib import Path

REPO = "lowRISC/ibex"
COMMIT = "35c95d7a1324bcb6cd0a89c4276949301e8b4823"
ARCHIVE_URL = f"https://github.com/{REPO}/archive/{COMMIT}.tar.gz"
PRIM = "vendor/lowrisc_ip/ip/prim"
MAX_WIDTH = 16
"""Largest SECDED data word a task ships: the 22- and 32-bit decoders need minutes to decide."""
ASSERT_FILE = re.compile(r"^(?P<stem>prim_secded_(?:inv_)?(?:hamming_)?(?P<data>\d+)_(?P<code>\d+))_assert_fpv\.sv$")
STEM = re.compile(r"^prim_secded_(?:inv_)?(?:hamming_)?(?P<data>\d+)_(?P<code>\d+)$")
CORRECTION_LINE = re.compile(
    r"^(?P<indent>\s*)data_o\[0\]\s*=\s*\(syndrome_o == (?P<syndrome>[0-9]+'h[0-9A-Fa-f]+)\) \^ data_i\[0\];",
    re.MULTILINE,
)
DOUBLE_LINE = re.compile(r"^(?P<indent>\s*)err_o\[1\]\s*=.*$", re.MULTILINE)
MACROS = (
    "prim_assert.sv",
    "prim_assert_sec_cm.svh",
    "prim_assert_yosys_macros.svh",
    "prim_flop_macros.sv",
)


@dataclass(frozen=True)
class Design:
    """One SECDED parameterization's files and the two decoder mutants the assertions must catch."""

    name: str
    bundle: dict[str, str]
    mutants: tuple[tuple[str, str], ...]


def uncorrected(text: str) -> str:
    """The one decoder mutant that stops correcting the first data bit."""
    matches = CORRECTION_LINE.findall(text)
    if len(matches) != 1:
        raise ValueError(f"decoder has {len(matches)} first-bit correction lines")
    return CORRECTION_LINE.sub(
        lambda match: f"{match.group('indent')}data_o[0] = data_i[0];",
        text,
        count=1,
    )


def drop_double_detection(text: str) -> str:
    """The one decoder mutant that never reports a detected double-bit error."""
    matches = DOUBLE_LINE.findall(text)
    if len(matches) != 1:
        raise ValueError(f"decoder has {len(matches)} double-error lines")
    return DOUBLE_LINE.sub(lambda match: f"{match.group('indent')}err_o[1] = 1'b0;", text, count=1)


def interface(text: str) -> tuple[str, str]:
    """The assertion module's name and its port block, which the prompt states verbatim."""
    match = re.search(r"module\s+(\w+)\s*\(([\s\S]*?)\);", text)
    if match is None:
        raise ValueError("assertion bundle has no ANSI module declaration")
    return match.group(1), match.group(2)


def prompt(module: str, ports: str, name: str) -> str:
    """The solver prompt for one SECDED assertion bundle."""
    return f"""\
You are writing the SystemVerilog assertion bundle for a systematic single-error-correction,
double-error-detection (SECDED) code in the {name} configuration, as used by lowRISC's ``prim``
library inside the Ibex repository.

The formal testbench instantiates the encoder (``data_i`` to ``encoded_o``), exclusive-ors the
encoded word with ``error_inject_i``, and decodes the result into ``data_o``, ``syndrome_o`` and
``err_o``. Its interface is:

```systemverilog
module {module} (
{ports});
```

Write the module with exactly that name and interface, containing these properties, where
`n = $countones(error_inject_i)`:

- assume `n <= 2`: the testbench injects at most two bit errors.
- `n == 1` implies `err_o[0]`, and `err_o[0]` implies `n == 1`: the single-error flag is exact.
- `n == 2` implies `err_o[1]`, and `err_o[1]` implies `n == 2`: the double-error flag is exact.
- `n < 2` implies `data_i == data_o`: no error passes the data through and a single error is
  corrected.
- `syndrome_o != 0` if and only if `n > 0`: the syndrome is nonzero exactly when errors were
  injected.

Write each property with the repository's `` `ASSERT `` macro (`` `include "prim_assert.sv" `` is already on
the include path). An `` `ASSERT `` property may use `|->`; the grader rewrites a top-level
implication into the equivalent immediate expression before the proof. The grader proves your
module on the shipped RTL, which must pass, and then proves it on two deliberately broken decoders,
where it must produce a counterexample. An assertion set that is vacuous, or that misses either
broken decoder, scores 0. Reply with one fenced ```systemverilog (or ```verilog) block holding the
module and nothing else.
"""


def design(root: Path, stem: str) -> Design:
    """One design's record files.

    ``stem`` is the generated SECDED stem, such as ``prim_secded_inv_hamming_72_64``; the width
    limit is checked by the caller.
    """
    bundle_path = root / PRIM / "fpv" / "vip" / f"{stem}_assert_fpv.sv"
    decoder = (root / PRIM / "rtl" / f"{stem}_dec.sv").read_text(encoding="utf-8")
    encoder = (root / PRIM / "rtl" / f"{stem}_enc.sv").read_text(encoding="utf-8")
    testbench = (root / PRIM / "fpv" / "tb" / f"{stem}_tb.sv").read_text(encoding="utf-8")
    bundle_text = bundle_path.read_text(encoding="utf-8")
    module, ports = interface(bundle_text)
    return Design(
        name=stem,
        bundle={
            "module": module,
            "ports": ports,
            "prompt": prompt(module, ports, stem),
            "reference": bundle_text,
            "testbench": testbench,
            "encoder": encoder,
            "decoder": decoder,
            "macros": {macro: (root / PRIM / "rtl" / macro).read_text(encoding="utf-8") for macro in MACROS},
        },
        mutants=(
            ("uncorrected_first_data_bit", uncorrected(decoder)),
            ("missing_double_error_flag", drop_double_detection(decoder)),
        ),
    )


def read_records(root: Path) -> list[dict]:
    """Every SECDED assertion bundle inside the width limit, one row each."""
    directory = root / PRIM / "fpv" / "vip"
    if not directory.is_dir():
        raise ValueError(f"ibex tree has no {PRIM}/fpv/vip directory: {root}")
    rows = []
    for path in sorted(directory.iterdir()):
        match = ASSERT_FILE.match(path.name)
        if match is None or int(match["code"]) > MAX_WIDTH:
            continue
        record = design(root, match["stem"])
        rows.append(
            {
                "id": record.name,
                **record.bundle,
                "mutants": [[label, source] for label, source in record.mutants],
            }
        )
    return rows


def config(row: dict) -> dict:
    """The grader's hidden configuration for one row."""
    return {
        "module": row["module"],
        "ports": row["ports"],
        "testbench": row["testbench"],
        "encoder": row["encoder"],
        "decoder": row["decoder"],
        "mutants": row["mutants"],
        "macros": row["macros"],
    }
