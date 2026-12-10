# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Answer and evidence checks from Carbon-X, restricted to sequence interpretation tasks."""

import re
from types import MappingProxyType


CODON = {
    a + b + c: aa
    for (a, b, c), aa in zip(
        [(x, y, z) for x in "TCAG" for y in "TCAG" for z in "TCAG"],
        "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
        strict=False,
    )
}
AMINO = set("ACDEFGHIKLMNPQRSTVWY")
MAX_REPLY = 100_000
UNSIGNED = r"(?:\d{1,3}(?:,\d{3}){1,2}|\d{1,9})"
N = f"({UNSIGNED})"  # bounded integer (no 4,300-digit int() crash)
ORD = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
}


def translate(s):
    return "".join(CODON.get(s[i : i + 3], "X") for i in range(0, len(s) - len(s) % 3, 3))


def occurrences(seq, motif):
    """1-based starts of all (overlapping) occurrences."""
    out, i = [], seq.find(motif) if motif else -1
    while i >= 0:
        out.append(i + 1)
        i = seq.find(motif, i + 1)
    return out


def to_int(x):
    return int(x.replace(",", ""))


def unwrap(ans):
    a = ans.strip()
    if len(a) >= 2 and a[0] == a[-1] and a[0] in "'\"`":
        a = a[1:-1].strip()
    if a.endswith(".") and not a.endswith(".."):
        a = a[:-1].rstrip()
    return a


def as_dna(a):
    s = re.sub(r"[\s-]+", "", a).upper()  # A-C-G-T and line breaks allowed
    return s if re.fullmatch(r"[ACGT]+", s) else None


def as_int(a):
    return to_int(a) if re.fullmatch(N, a) else None


def apply_edit(a, pos, ref, alt):
    """Apply 'pos ref>alt' (1-based on a; '-' = empty). None if malformed or out of bounds."""
    ref, alt = ref.replace("-", ""), alt.replace("-", "")
    if not ref and not alt:
        return None
    if ref:
        if not (1 <= pos <= len(a) - len(ref) + 1) or a[pos - 1 : pos - 1 + len(ref)] != ref:
            return None
        return a[: pos - 1] + alt + a[pos - 1 + len(ref) :]
    if not (0 <= pos <= len(a)):
        return None
    return a[:pos] + alt + a[pos:]


EVENT = re.compile(N + r"\s*([ACGT]{1,3}|-)\s*>\s*([ACGT]{1,3}|-)")


def parse_events(a):
    """Parse differences separated by semicolons, comma-space or newlines, allowing thousands commas."""
    parts = [p.strip() for p in re.split(r";|,\s+(?=\d)|\n", a.upper()) if p.strip()]
    out = []
    for p in parts:
        m = EVENT.fullmatch(p)
        if not m:
            return None
        out.append((to_int(m.group(1)), m.group(2), m.group(3)))
    return out


def minimal(ev, single_snv):
    """Accept a changed base or a short indel, with substitutions only for multi-SNV comparisons."""
    pos, ref, alt = ev
    if ref == alt:
        return False
    if single_snv:
        return len(ref) == 1 and len(alt) == 1 and ref != "-" and alt != "-"
    if ref != "-" and alt != "-":
        return len(ref) == 1 and len(alt) == 1
    return True  # 1-3 base insertion or deletion (EVENT caps at 3)


# ---------------- typed claims ----------------
CONV = r"(?:\s*\((1[- ]based|0[- ]based)\))?"
DNA2 = r"((?:[ACGT](?:-(?=[ACGT]))?)+|(?:[acgt](?:-(?=[acgt]))?)+)"  # ACGT or A-C-G-T  # 1+ bases; a lowercase match whose length != the interval is treated as prose ("are at the very start")
INTERVAL = re.compile(
    r"(?i:bases|positions)\s+"
    + N
    + r"\s*(?:-|–|to|through)\s*"
    + N
    + CONV
    + r"\s+(?i:are|is|read|reads)\s+"
    + DNA2
    + r"\b"
)
LINE = re.compile(r"(?i:line starting at)\s+" + N + r"\s*\(([ACGTacgt-]+)\)")
ORDINAL = re.compile(
    r"(?i:position)\s+"
    + N
    + CONV
    + r"[^.;]{0,40}?(?i:is\s+the)\s+(\d{1,2}|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)(?:st|nd|rd|th)?\s+(?i:of these|base of that line|base of the line|of them)"
)
POINT = re.compile(
    r"(?i:position|base)\s+" + N + CONV + r"\s+(?i:is|=)\s+(?:(?i:an?)\s+)?([ACGT])(?![A-Za-z])(?!\s+in\s+A\b)"
)
BSIDE = re.compile(r"(?i:position)\s+" + N + CONV + r"\s+(?i:is)\s+([ACGT])\s+in\s+A\s+and\s+([ACGT])\s+in\s+B")
CODON_IV = re.compile(r"(?i:codon)\s+" + N + r"\b[^.;]{0,60}?(?i:bases|positions)\s+" + N + r"\s*(?:-|–|to)\s*" + N)
ENCODES = re.compile(
    r"\b([ACGT]{3})\b,?\s+(?:(?i:which|that)\s+)?(?:(?i:also)\s+)?(?i:encodes|codes for|specifies)\s+(?:(?i:an?)\s+)?([A-Z*]|(?i:stop))\b"
)
HAS_AA = re.compile(r"\b([ACGT]{3})\s+\(([A-Z]|(?i:stop))\)")
KEEPS = re.compile(r"(?i:keeps codon)\s+" + N + r"\s+(?i:as)\s+([A-Z])\b")
ORDINAL_BASE = re.compile(
    r"(?i:the)\s+(\d{1,2}|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)(?:st|nd|rd|th)?\s+(?i:base)\s+(?i:is)\s+([ACGT])(?![A-Za-z])"
)
LENGTH = re.compile(r"(?i:\bthe sequence)\s+(?i:is|has)\s+" + N + r"\s*(?i:bases|bp|nt|nucleotides)\b")
ORF_LEN = re.compile(N + r"\s*(?:-|–)\s*" + N + r"\s*\(" + N + r"\s+(?i:bases|bp) including the stop codon\)")
CONTAIN = re.compile(r"(?i:bases)\s+" + N + r"\s*(?:-|–)\s*" + N + r"\s+(?i:contain)\s+" + N + r"\b")
DESIGN_GC = re.compile(N + r"\s+(?i:G or C)\s+\((\d{1,3}(?:\.\d{1,2})?)%\)")
OCCURS = re.compile(r"\b([ACGTacgt]{6,})\s+(?i:occurs)\s+(?:(?i:exactly)\s+)?(?i:(once|twice|(\d{1,4})\s+times))")


def _one_based_position(num, tag, conv):
    n = to_int(num)
    c = tag or conv or "1-based"
    return n + 1 if c.startswith("0") else n


def _ord(x):
    return ORD.get(x.lower()) if not x.isdigit() else int(x)


ALT_CUE = re.compile(
    r"(?i:\b(?:after the (?:edit|change|substitution|deletion|insertion)|edited|mutated|mutant|the new sequence|the result|resulting|"
    r"in B\b|sequence B\b|the clone|clone's|once (?:changed|edited)))"
)
MAIN_CUE = re.compile(
    r"(?i:\b(?:before the (?:edit|change)|original|reference|in A\b|sequence A\b|unchanged|as given|as supplied))"
)  # \b: "unedited" is not "edited"


COORDINATE_DIFFERENCE = re.compile(r"\b(?:the )?difference (?:is|was) " + N + r"\b", re.IGNORECASE)
ONE_BASED_RESULT = re.compile(r"\badding (?:one|1) (?:gives|yields) " + N + r"\b", re.IGNORECASE)


OFFSET_EQUATION = re.compile(rf"({UNSIGNED}(?:\s*[+−-]\s*{UNSIGNED})+)\s*=\s*({UNSIGNED})")


def coordinate_claims_ok(text, gold):
    """Check the stated offset before and after converting it to a one-based position."""
    first, second, answer = map(int, gold["numbers"])
    difference = abs(first - second)
    if any(to_int(n) != difference for n in COORDINATE_DIFFERENCE.findall(text)):
        return False
    if any(to_int(n) != answer for n in ONE_BASED_RESULT.findall(text)):
        return False
    # Both coordinate tasks also admit the equivalent (larger input + 1) - smaller input.
    allowed = {first, second, answer, difference, max(first, second) + 1, 0, 1, 3, 5}
    for clause in re.split(r"[.;:\n]", text):
        equation = OFFSET_EQUATION.fullmatch(clause.strip())
        if equation:
            expression, result = equation.groups()
            terms = re.findall(rf"([+−-]?)\s*({UNSIGNED})", expression)
            total = sum(-to_int(n) if sign in {"-", "−"} else to_int(n) for sign, n in terms)
            if total != to_int(result):
                return False
        elif any(to_int(n) not in allowed for n in re.findall(N, clause)):
            return False
    return True


def claims_ok(reply, seqs, conv="1-based", gold=None):
    """Validate evidence statements that match the Carbon-X claim grammar.

    A positional claim is checked against the ORIGINAL sequence (seqs[0]) unless its sentence names an alternative
    ("after the edit", "in B", "the clone", "the mutated sequence"), in which case the alternatives (seqs[1:]) are
    used. Without this, a false claim about the original can be excused because it happens to hold in the edited
    sequence."""
    text = re.sub(r"<answer>.*?</answer>", " ", reply, flags=re.S)
    seqs = [s for s in seqs if s]
    main = seqs[0] if seqs else ""
    alts = seqs[1:]
    ok = True

    def clause_pool(sent, idx, default=None):
        """Pool for a claim at offset idx: the NEAREST cue before it decides which sequence it is about, so
        "in A bases 6-16 are ..., and in B bases 6-16 are ..." checks each half against the right sequence."""
        lo = max([sent.rfind(c, 0, idx) for c in ":;"] + [-1]) + 1  # a ':' or ';' ends the previous cue's scope
        last, which = -1, None
        for rx, w in ((ALT_CUE, "alt"), (MAIN_CUE, "main")):
            for m in rx.finditer(sent[lo:idx]):
                if m.start() > last:
                    last, which = m.start(), w
        return (alts or [main]) if which == "alt" else [main] if which == "main" else (default or [main])

    def in_any(a, b, s, pool):
        return any(1 <= a <= b <= len(q) and q[a - 1 : b] == s for q in pool)

    for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
        starts = []
        for m in INTERVAL.finditer(sent):
            a, b, raw = _one_based_position(m.group(1), m.group(3), conv), _one_based_position(m.group(2), m.group(3), conv), m.group(4)
            if raw.islower() and b - a + 1 != len(raw.replace("-", "")):
                continue  # English word after "bases A-B are", not a sequence claim
            s = raw.replace("-", "").upper()
            good = b - a + 1 == len(s) and in_any(a, b, s, clause_pool(sent, m.start()))
            ok &= good
            starts.append(a)
        for m in LINE.finditer(sent):
            st, s = to_int(m.group(1)), m.group(2).replace("-", "").upper()
            good = (st - 1) % 60 == 0 and in_any(st, st + len(s) - 1, s, clause_pool(sent, m.start()))
            ok &= good
            starts.append(st)
        for m in ORDINAL.finditer(sent):
            p, n = _one_based_position(m.group(1), m.group(2), conv), _ord(m.group(3))
            ok &= bool(starts) and n is not None and any(p - s0 + 1 == n for s0 in starts)
        for m in BSIDE.finditer(sent):
            p = _one_based_position(m.group(1), m.group(2), conv)
            a_, b_ = (gold or {}).get("a", main), (gold or {}).get("b", "")
            ok &= (
                1 <= p <= len(a_)
                and a_[p - 1] == m.group(3)
                and (not b_ or (p <= len(b_) and b_[p - 1] == m.group(4)))
            )
        for m in POINT.finditer(sent):
            p = _one_based_position(m.group(1), m.group(2), conv)
            ok &= any(1 <= p <= len(q) and q[p - 1] == m.group(3) for q in clause_pool(sent, m.start()))
        for m in CODON_IV.finditer(sent):
            k, a = to_int(m.group(1)), to_int(m.group(2))
            ok &= (a - 1) % 3 == 0 and (a - 1) // 3 + 1 == k
        for m in ENCODES.finditer(sent):
            aa = "*" if m.group(2).lower() == "stop" else m.group(2)
            ok &= CODON[m.group(1)] == aa
        for m in HAS_AA.finditer(sent):
            aa = "*" if m.group(2).lower() == "stop" else m.group(2)
            ok &= CODON[m.group(1)] == aa
        for m in KEEPS.finditer(sent):
            k = to_int(m.group(1))
            prot = translate(main)
            ok &= 1 <= k <= len(prot) and prot[k - 1] == m.group(2)
        for m in ORDINAL_BASE.finditer(sent):
            if starts:
                continue  # "the 3rd base" inside a block sentence is handled by ORDINAL
            n = _ord(m.group(1))
            ok &= n is not None and any(
                1 <= n <= len(q) and q[n - 1] == m.group(2) for q in clause_pool(sent, m.start())
            )
        for m in LENGTH.finditer(sent):
            ok &= any(
                to_int(m.group(1)) == len(q) for q in clause_pool(sent, m.start(), seqs)
            )  # a cue before it names the sequence (an indel changes the length); else any
        for m in ORF_LEN.finditer(sent):
            ok &= to_int(m.group(2)) - to_int(m.group(1)) + 1 == to_int(m.group(3))
        for m in CONTAIN.finditer(sent):
            a, b, n = to_int(m.group(1)), to_int(m.group(2)), to_int(m.group(3))
            tgt = (gold or {}).get("count_target", "GC")
            ok &= 1 <= a <= b <= len(main) and sum(main[a - 1 : b].count(x) for x in tgt) == n
        for m in DESIGN_GC.finditer(sent):
            n, pct = to_int(m.group(1)), float(m.group(2))
            g = main.count("G") + main.count("C")
            ok &= n == g and bool(main) and abs(100 * g / len(main) - pct) <= 0.05 + 1e-9
        for m in OCCURS.finditer(sent):
            n = {"once": 1, "twice": 2}.get(m.group(2).lower()) or int(m.group(3))
            ok &= any(len(occurrences(q, m.group(1).upper())) == n for q in clause_pool(sent, m.start()))
    if gold and gold.get("task") in ("revstrand_pos", "genomic_pos"):
        ok &= coordinate_claims_ok(text, gold)
    return ok


# ---------------- per-task answer checkers ----------------
def chk_dna_exact(a, g):
    return as_dna(a) == g["answer"]


def chk_base(a, g):
    return len(a) == 1 and a.upper() == g["answer"]


def chk_flanks(a, g):
    parts = [p for p in re.split(r"[\s,;|/]+", a) if p]
    return (
        len(parts) == 2
        and all(re.fullmatch(r"[ACGTacgt]+", p) for p in parts)
        and [p.upper() for p in parts] == [g["up"], g["down"]]
    )


def chk_int(a, g):
    n = as_int(a)
    return n is not None and n == int(g["answer"])


def chk_check_base(a, g):
    a = a.lower()
    if g["answer"] == "yes":
        return a == "yes"
    m = re.fullmatch(r"no(?:\s*[,:]\s*|\s+)([acgt])", a)  # "not" is not "no, t"
    return bool(m) and m.group(1).upper() == g["actual"]


def chk_diff(a, g, single_snv=False):
    if g["answer"] == "none":
        return a.lower() == "none"
    ev = parse_events(a)
    if not ev or len(ev) != g.get("n_events", 1) or len({e[0] for e in ev}) != len(ev):
        return False
    if not all(minimal(e, single_snv) for e in ev):
        return False
    s = g["a"]
    for pos, ref, alt in sorted(ev, key=lambda e: -e[0]):  # right to left so coordinates stay on A
        s = apply_edit(s, pos, ref, alt)
        if s is None:
            return False
    return s == g["b"]




def chk_translate(a, g):
    a = a.upper()
    return re.fullmatch(r"[A-Z]+\*?", a) is not None and set(a.rstrip("*")) <= AMINO and a.rstrip("*") == g["answer"]


def chk_first_stop(a, g):
    if g["answer"] == "none":
        return a.lower() == "none"
    m = re.fullmatch(N + r"\s+(TAA|TAG|TGA)", a.upper())
    return bool(m) and to_int(m.group(1)) == g["pos"] and m.group(2) == g["codon_seq"]


ITEM_STRANDED = re.compile(N + r"\s*\(?([+-])\)?")


def chk_positions_set(a, g):
    """'none' or the exact set of 1-based positions (with strand for PAMs); separators ';', ', ' or whitespace."""
    if not g["answer_set"]:
        return a.lower() == "none"
    if g.get("stranded"):
        items = ITEM_STRANDED.findall(a)
        if re.sub(r"[;,\s]", "", ITEM_STRANDED.sub("", a)):
            return False
        got = [(to_int(p), s) for p, s in items]
    else:
        toks = [t for t in re.split(r";|,\s+|\s+", a.strip()) if t]
        got = []
        for token in toks:
            # A valid grouped number such as 1,234 denotes one position.
            if re.fullmatch(N, token):
                got.append(to_int(token))
                continue
            compact = token.split(",")
            if not all(re.fullmatch(r"[0-9]{1,9}", part) for part in compact):
                return False
            got.extend(map(int, compact))
    want = {tuple(x) if isinstance(x, list) else x for x in g["answer_set"]}
    return set(got) == want and len(got) == len(set(got))


def chk_token(a, g):
    a = a.lower()
    want = g["answer"].lower()
    return a == want or (want == "iupac dna" and a == "iupac")


CHECKERS = MappingProxyType({
    "after_snippet": chk_dna_exact,
    "base_at": chk_base,
    "check_base": chk_check_base,
    "clone_compare": chk_token,
    "diff": chk_diff,
    "first_stop": chk_first_stop,
    "flanks": chk_flanks,
    "genomic_pos": chk_int,
    "input_type": chk_token,
    "motif_sites": chk_positions_set,
    "multi_snv": lambda answer, gold: chk_diff(answer, gold, single_snv=True),
    "revcomp": chk_dna_exact,
    "revstrand_pos": chk_int,
    "snippet_pos": chk_int,
    "span_at": chk_dna_exact,
    "start_stop": chk_token,
    "translate": chk_translate,
})
