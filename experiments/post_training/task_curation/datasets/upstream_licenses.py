# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verified license pins for the original upstreams of repackaged sources.

A repackaging or aggregation source ships another project's content and often
names no license on its own card. Each pin below reads the original upstream at
an exact revision and records the license document found there, so the license
check decides the row on that upstream instead of on the empty repackager card.

A pin is keyed by the ``(dataset id, revision)`` its source declares, so a source
that moves to another pin stops matching and falls back to review rather than
inheriting a stale license.
"""

from dataclasses import replace

from finestore.rl.licenses import UPSTREAM_LICENSE_FILE_KIND, LicenseEvidence, LicenseSourcePin

from experiments.post_training.task_curation.source import RlDataSource

_APACHE_LICENSE_LINES = ("Apache License", "Version 2.0, January 2004")


def _repository_pin(
    dataset_id: str,
    revision: str,
    *,
    license_ids: tuple[str, ...],
    license_sha256: str,
    quoted_lines: tuple[str, ...],
) -> LicenseSourcePin:
    """A repository license file read at an immutable commit."""
    return LicenseSourcePin(
        dataset_id=dataset_id,
        revision=revision,
        url=f"https://github.com/{dataset_id}/tree/{revision}",
        declaration=LicenseEvidence(
            url=f"https://raw.githubusercontent.com/{dataset_id}/{revision}/LICENSE",
            kind=UPSTREAM_LICENSE_FILE_KIND,
            sha256=license_sha256,
            license_ids=list(license_ids),
            quoted_lines=list(quoted_lines),
        ),
    )


def _card_pin(
    dataset_id: str,
    revision: str,
    *,
    license_ids: tuple[str, ...],
    card_sha256: str,
    quoted_lines: tuple[str, ...],
) -> LicenseSourcePin:
    """A Hugging Face card that declares its license in its front matter."""
    return LicenseSourcePin(
        dataset_id=dataset_id,
        revision=revision,
        url=f"https://huggingface.co/datasets/{dataset_id}/tree/{revision}",
        declaration=LicenseEvidence(
            url=f"https://huggingface.co/datasets/{dataset_id}/resolve/{revision}/README.md",
            kind="dataset_card",
            sha256=card_sha256,
            license_ids=list(license_ids),
            quoted_lines=list(quoted_lines),
        ),
    )


# lm-eval's BBH configurations are Google BIG-bench's hard task subset; BIG-bench
# licenses the repository, including every task program, under Apache 2.0.
BIG_BENCH = _repository_pin(
    "google/BIG-bench",
    "092b196c1f8f14a54bbc62f24759d43bde46dd3b",
    license_ids=("apache-2.0",),
    license_sha256="cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    quoted_lines=_APACHE_LICENSE_LINES,
)
LIVE_CODEBENCH = _repository_pin(
    "LiveCodeBench/LiveCodeBench",
    "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24",
    license_ids=("mit",),
    license_sha256="104099948b78ebc36f2e951b3a7973b956adfa7d39aaec0d1512f97a2686d15d",
    quoted_lines=("MIT License", "Copyright (c) 2024 LiveCodeBench"),
)
PUBMEDQA = _repository_pin(
    "pubmedqa/pubmedqa",
    "1cbae8e92f72f20c8d3747cbb3bf5bc53554d997",
    license_ids=("mit",),
    license_sha256="8e75abc6136be91e5ae66dbb6dda07c8bc9dcc215ed3bc1ba3ae7fab7904777e",
    quoted_lines=("MIT License", "Copyright (c) 2019 pubmedqa"),
)
OPENBOOKQA = _repository_pin(
    "allenai/OpenBookQA",
    "b51971646e9371a61508d9953fc706645e194a71",
    license_ids=("apache-2.0",),
    license_sha256="c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    quoted_lines=_APACHE_LICENSE_LINES,
)
WINOGRANDE = _repository_pin(
    "allenai/winogrande",
    "727e837f77521ef38bcc56df3b275c8da43f45af",
    license_ids=("apache-2.0",),
    license_sha256="414e4dd608a58ed92f94021866a816f10953361a53ffef749afb5400a8af7525",
    quoted_lines=_APACHE_LICENSE_LINES,
)
SWE_BENCH = _repository_pin(
    "princeton-nlp/SWE-bench",
    "02e7a74ffd0b707aab73d203fe87bdc7c76afc8e",
    license_ids=("mit",),
    license_sha256="2bd2e08df7147f67a69b42c10efae09bd4bf119df397371036187d5dd1b02f57",
    quoted_lines=(
        "MIT License",
        "Copyright (c) 2023 Carlos E Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, "
        "Karthik R Narasimhan",
    ),
)
MEDAGENTBENCH = _repository_pin(
    "stanfordmlgroup/MedAgentBench",
    "99260117137b09f04837a8c18d18a1107efa55ae",
    license_ids=("mit",),
    license_sha256="a5dd06db7e5e4d6f790b24d2c54a027e1b5ad7519786bd31a7ff6508cd354828",
    quoted_lines=("MIT License", "Copyright (c) 2025 Stanford Machine Learning Group"),
)
BFCL = _repository_pin(
    "ShishirPatil/gorilla",
    "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8",
    license_ids=("apache-2.0",),
    license_sha256="c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    quoted_lines=_APACHE_LICENSE_LINES,
)
DS_1000 = _repository_pin(
    "xlang-ai/DS-1000",
    "cddd24520f374c6cdf3497adf058467394f3cf0b",
    license_ids=("cc-by-sa-4.0",),
    license_sha256="2003829cf643d61b00a76088dd31bb11b8029546f24c56b39fd492adb9281483",
    quoted_lines=("Attribution-ShareAlike 4.0 International",),
)
BIXBENCH = _repository_pin(
    "Future-House/BixBench",
    "49311180bdacb324c596f2e07596c126f2004008",
    license_ids=("apache-2.0",),
    license_sha256="9630430e02c6a317ed7ebb49a35059472decb389e874c6db3d084190ad10f6f8",
    quoted_lines=_APACHE_LICENSE_LINES,
)
TERMINAL_BENCH = _repository_pin(
    "laude-institute/terminal-bench",
    "d28711d0da2675d0bb1d56de45ae5df6082438a3",
    license_ids=("apache-2.0",),
    license_sha256="c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    quoted_lines=_APACHE_LICENSE_LINES,
)
HENDRYCKS_MATH = _card_pin(
    "EleutherAI/hendrycks_math",
    "21a5633873b6a120296cce3e2df9d5550074f4a3",
    license_ids=("mit",),
    card_sha256="2372e22a154ca3ed5865378e270b32d8ed5b615c4592fad42630a731a950bcc0",
    quoted_lines=["license: mit"],
)
OLYMPIADBENCH = _card_pin(
    "Hothan/OlympiadBench",
    "91184b52131e7fc9455fef848035173aea8cc01a",
    license_ids=("apache-2.0",),
    card_sha256="fd6cd26c0021bb0df1d69b9160decf7db217991d4ec406842bde0e616bd40225",
    quoted_lines=["license: apache-2.0"],
)
SWE_BENCH_MULTILINGUAL = _card_pin(
    "SWE-bench/SWE-bench_Multilingual",
    "846e647b9f33c0b51b739d005d13d85493c9af09",
    license_ids=("mit",),
    card_sha256="c8b96ca94b43344556c610bcc4e836ef6b5472e2e1f9ca561aebd5cc011e3a14",
    quoted_lines=["license: mit"],
)
MMLU_REDUX = _card_pin(
    "edinburgh-dawg/mmlu-redux",
    "3720db6aeb3d019de48bf37916c1a54074ff4997",
    license_ids=("cc-by-4.0",),
    card_sha256="efcd94c67e758b1a661beedbeb450c8700d57da40e2befe1b8d33e56548b6b5e",
    quoted_lines=["license: cc-by-4.0", "- **License:** CC-BY-4.0"],
)
# OpenSWE's own LICENSE at the pin is a zero-byte blob, so the card's front matter is its
# only declaration: `license: other` with `license_name: mixed-permissive-and-cc-by-4.0`.
# The card names one concrete SPDX id, CC-BY-4.0; the permissive repositories behind the
# rest of the cohort are granted by each task's own repository license, which the cohort's
# per-task policy requires and records.
GAIR_OPENSWE = _card_pin(
    "GAIR/OpenSWE",
    "a8db93af5335df2c8baac0cd1ff367e4d475d3d7",
    license_ids=("cc-by-4.0",),
    card_sha256="7c7298490869ce58649cb957458dc604862a3fb37377f324e9a4aba3df500481",
    quoted_lines=["license: other", "license_name: mixed-permissive-and-cc-by-4.0"],
)
_LAUDE_DATASETS = "https://codeload.github.com/laude-institute/harbor-datasets/tar.gz/"
_PENFEVER_DATASETS = "https://codeload.github.com/penfever/harbor-datasets/tar.gz/"

# Each entry names the payload a source declares and the original upstream whose
# license governs it. The revision is the exact pin read for that payload.
PAYLOAD_UPSTREAMS: tuple[tuple[str, str, LicenseSourcePin], ...] = (
    ("SaylorTwift/bbh", "b5306be6f827cfafbb545ff5a51f96916029b0fd", BIG_BENCH),
    ("livecodebench/code_generation_lite", "0fe84c3912ea0c4d4a78037083943e8f0c4dd505", LIVE_CODEBENCH),
    ("bigbio/pubmed_qa", "13a7d15476092370cbabb6475390e7e69b74d2f2", PUBMEDQA),
    ("allenai/openbookqa", "388097ea7776314e93a529163e0fea805b8a6454", OPENBOOKQA),
    ("allenai/winogrande", "01e74176c63542e6b0bcb004dcdea22d94fb67b5", WINOGRANDE),
    ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", HENDRYCKS_MATH),
    ("olympiadbench.jsonl.jsonl", "bcafaabc0128adfeef69c830d1682254428887d4e1b96b5b1b03fb5d3818f958", OLYMPIADBENCH),
    ("yuchenlin/zero-eval", "a100ff81ecec0ed983dd3f0038d6d6bb2ab3dc1c", MMLU_REDUX),
    ("DCAgent/swebench-verified", "0e4345c345395a3371f0b79d891a59fdbf74e9a8", SWE_BENCH),
    ("DCAgent2/swebench-verified-random-100-folders", "0c553bd6d05d451907afb8db31dba84759ccc993", SWE_BENCH),
    (
        _LAUDE_DATASETS + "86723674f04e4209ac479d0fb75d9d9f44b4377e",
        "8fbd43bada1b6a00da8eb4ebf3d0641fed904d113dfb0545584be8b75098d7c2",
        SWE_BENCH,
    ),
    (
        _LAUDE_DATASETS + "19fb29e2b4d1e24615f620541b1a91461c00f5c5",
        "acf34269d8d282fc2fba779f973ef4cd0cf80c9745076294cbfc128601574325",
        SWE_BENCH_MULTILINGUAL,
    ),
    ("DCAgent/medagentbench", "d25e5bd284ebdd812c21a6430598e9d7a73589ec", MEDAGENTBENCH),
    ("DCAgent2/bfcl-parity", "c43075f07c969fa30658d28f7f48c3bc9f2b02b2", BFCL),
    (
        _LAUDE_DATASETS + "6bedd7878dc5d6f3456b4d80b781eb3c2d84f262",
        "f184ca6f3b79a2e0a0c5491e18ede5e3a381b0492a8855e7804c51c91852a780",
        BFCL,
    ),
    (
        _PENFEVER_DATASETS + "cedf53d7193626b466c856b5021c4056106bfd84",
        "0f5f1022b497ebf9a70b7ab4803a1e77048cf2bca43081a1c9e08ede0ce29872",
        DS_1000,
    ),
    (
        _PENFEVER_DATASETS + "454d04b5427fd90de78d7bec9dfe57561a21ff03",
        "0a5edab87016e32c6760f813cca681d8215ac9e48f271608516eb61656766658",
        BIXBENCH,
    ),
    (
        "terminal-bench/terminal-bench-2-1",
        "sha256:7d7bdc1cbedad549fc1140404bd4dc45e5fd0ea7c4186773687d177ad3a0699a",
        TERMINAL_BENCH,
    ),
    (
        "open-athena/tasktrove-gair-openswe-oss-base-only-20261215-v1",
        "f63e303750661a9172c1bbf9921c3fefab24ab78",
        GAIR_OPENSWE,
    ),
)

UPSTREAM_LICENSES: dict[tuple[str, str], LicenseSourcePin] = {
    (dataset_id, revision): upstream for dataset_id, revision, upstream in PAYLOAD_UPSTREAMS
}


def declared_upstream_license(dataset_id: str | None, revision: str | None) -> LicenseSourcePin | None:
    """The verified upstream license pin for a source's own declared payload, or None."""
    if dataset_id is None or revision is None:
        return None
    return UPSTREAM_LICENSES.get((dataset_id, revision))


def with_declared_upstream_license(source: RlDataSource) -> RlDataSource:
    """Bind the verified upstream license pin to a source that names none of its own."""
    if source.info.license_lineage is not None:
        return source
    dataset = source.dataset
    upstream = declared_upstream_license(
        dataset.name if dataset is not None else None, dataset.revision if dataset is not None else None
    )
    if upstream is None:
        return source
    return replace(source, info=replace(source.info, license_lineage=upstream))
