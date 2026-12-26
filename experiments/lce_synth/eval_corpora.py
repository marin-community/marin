# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Eval corpora read once, in region, to freeze decontamination manifests.

These loaders are the only place that touches eval data. They run only in the
manifest job; the generator families never import them.

Text is fetched over https at pinned revisions: the Hugging Face CDN for the
datasets, and the GitHub raw host for the RULER generator sources. The ``datasets``
API is avoided because it is rate-limited for anonymous callers and the manifest
job has to be reproducible without a token. Nothing here is cached between runs
beyond the job's own temp directory.
"""

from __future__ import annotations

import csv
import io
import json
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

MRCR_REVISION = "f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d"
LONGBENCH_V2_REVISION = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
AA_LCR_REPO = "ArtificialAnalysis/AA-LCR"
AA_LCR_REVISION = "9a77ef56b717057ade24ceab4d273712a0b4f19e"
RULER_REVISION = "db43f92ff634bbce1c33d1fb15858aec4bba509a"

MRCR_FILES = (
    "2needle/2needle_0.parquet",
    "2needle/2needle_1.parquet",
    "4needle/4needle_0.parquet",
    "4needle/4needle_1.parquet",
    "8needle/8needle_0.parquet",
    "8needle/8needle_1.parquet",
)
LONGBENCH_V2_FILE = "data.json"
AA_LCR_CSV = "AA-LCR_Dataset.csv"
AA_LCR_ZIP = "extracted_text/AA-LCR_extracted-text.zip"
RULER_TEMPLATE_FILES = (
    "scripts/data/synthetic/constants.py",
    "scripts/data/synthetic/niah.py",
    "scripts/data/synthetic/variable_tracking.py",
    "scripts/data/synthetic/common_words_extraction.py",
    "scripts/data/synthetic/freq_words_extraction.py",
    "scripts/data/synthetic/qa.py",
)
DOWNLOAD_ATTEMPTS = 4


@dataclass(frozen=True)
class EvalCorpus:
    """One eval's text, its loader, and the honest caveat about what it covers."""

    name: str
    revision: str
    note: str
    loader: Callable[[], Iterator[str]]


def _fetch(url: str, destination: Path) -> Path:
    """Download ``url`` to ``destination`` with a small retry budget."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(DOWNLOAD_ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=300) as response, destination.open("wb") as handle:
                while chunk := response.read(1 << 20):
                    handle.write(chunk)
            return destination
        except OSError:
            if attempt == DOWNLOAD_ATTEMPTS - 1:
                raise
    return destination


def _hf_file(repo: str, revision: str, path: str) -> Path:
    cache = Path(tempfile.gettempdir()) / "lcsynth-eval-corpora" / repo.replace("/", "__") / revision
    destination = cache / path.replace("/", "__")
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    return _fetch(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}", destination)


def mrcr_texts() -> Iterator[str]:
    for path in MRCR_FILES:
        local = _hf_file("openai/mrcr", MRCR_REVISION, path)
        with local.open("rb") as handle:
            parquet = pq.ParquetFile(handle)
            for batch in parquet.iter_batches(batch_size=8, columns=["prompt", "answer"]):
                for prompt, answer in zip(
                    batch.column("prompt").to_pylist(), batch.column("answer").to_pylist(), strict=True
                ):
                    yield f"{prompt}\n{answer}"


def longbench_v2_texts() -> Iterator[str]:
    local = _hf_file("zai-org/LongBench-v2", LONGBENCH_V2_REVISION, LONGBENCH_V2_FILE)
    rows = json.loads(local.read_text())
    for row in rows:
        choices = " ".join(str(row.get(f"choice_{letter}", "")) for letter in "ABCD")
        yield f"{row.get('context', '')}\n{row.get('question', '')}\n{choices}\n{row.get('answer', '')}"


def aa_lcr_texts() -> Iterator[str]:
    csv_file = _hf_file(AA_LCR_REPO, AA_LCR_REVISION, AA_LCR_CSV)
    with csv_file.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            yield f"{row.get('question', '')}\n{row.get('answer', '')}"
    archive = _hf_file(AA_LCR_REPO, AA_LCR_REVISION, AA_LCR_ZIP)
    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            if name.endswith("/"):
                continue
            payload = bundle.read(name)
            try:
                yield payload.decode("utf-8")
            except UnicodeDecodeError as exc:
                # Skipping a document would drop its text from the manifest, so a
                # leak of it could never be detected.
                raise ValueError(f"AA-LCR document {name} is not UTF-8") from exc


def ruler_template_texts() -> Iterator[str]:
    """String literals from the pinned RULER generator sources."""
    seen: set[str] = set()
    for path in RULER_TEMPLATE_FILES:
        url = f"https://raw.githubusercontent.com/NVIDIA/RULER/{RULER_REVISION}/{path}"
        with urllib.request.urlopen(url, timeout=60) as response:
            source = response.read().decode("utf-8", errors="replace")
        for literal in _quoted_literals(source):
            if len(literal) >= 16 and literal not in seen:
                seen.add(literal)
                yield literal


def _quoted_literals(source: str) -> Iterator[str]:
    """Double-quoted string literals in Python source, without escapes."""
    fragment = io.StringIO(source)
    for line in fragment:
        start = 0
        while True:
            opening = line.find('"', start)
            if opening < 0:
                break
            closing = line.find('"', opening + 1)
            if closing < 0:
                break
            yield line[opening + 1 : closing]
            start = closing + 1


EVAL_CORPORA = {
    "mrcr": EvalCorpus(
        name="mrcr",
        revision=MRCR_REVISION,
        note="full prompt + answer strings, all 2/4/8-needle files",
        loader=mrcr_texts,
    ),
    "longbench-v2": EvalCorpus(
        name="longbench-v2",
        revision=LONGBENCH_V2_REVISION,
        note="context, question, choices and answer",
        loader=longbench_v2_texts,
    ),
    "aa-lcr": EvalCorpus(
        name="aa-lcr",
        revision=AA_LCR_REVISION,
        note="questions, answers, and the extracted report documents",
        loader=aa_lcr_texts,
    ),
    "ruler": EvalCorpus(
        name="ruler",
        revision=RULER_REVISION,
        note="template string literals from the RULER generator source; no rendered task set is published",
        loader=ruler_template_texts,
    ),
}
