# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pinned license evidence for catalog sources whose Atlas row carries no license id.

An Atlas row can expose no license id when its receipt kept only a legacy verdict, recorded
``missing`` beside a LICENSE file that names a license, or carried identifiers the projection never
showed. The receipt holds no evidence document, so this table pins, for each such source, the
document that grants the license, its sha256 at the pin, and the lines that name the license.

The receipts live in one table because the audited rows span evaluation cohorts, TaskTrove configs,
first-party Taskforge releases and per-origin research releases, whose declarations each own a
different pin, and because a source's license is only meaningful at the pin its declaration
consumes: every entry names that pin, and ``attach_license_receipts`` refuses a mismatch. A source
whose dataset-level grant is still unestablished carries no entry and is excluded in its own
declaration, where the exclusion and its reason stay reviewable beside the source. Declaration
modules that own a source's other cross-cutting facts, such as ``tasktrove/source_images.py``, use
the same shape.
"""

from dataclasses import dataclass, replace

from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt

from experiments.post_training.task_curation.source import RlDataSource

RESOLVED_AT = "2026-12-29T23:10:00+00:00"
APACHE_2_0_TEXT_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
"""Every Apache-2.0 LICENSE file below differs only in who published it; the license text is the same."""
README_LICENSE_KIND = "readme_license"
LICENSE_FILE_KIND = "license_file"
FIRST_PARTY_LICENSE_KIND = "first_party_repository_license"

BFCL_APACHE = LicenseEvidence(
    url="https://raw.githubusercontent.com/ShishirPatil/gorilla/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/LICENSE",
    kind=LICENSE_FILE_KIND,
    sha256=APACHE_2_0_TEXT_SHA256,
    license_ids=["apache-2.0"],
    quoted_lines=["Apache License"],
)
BIXBENCH_APACHE = LicenseEvidence(
    url="https://raw.githubusercontent.com/Future-House/BixBench/49311180bdacb324c596f2e07596c126f2004008/LICENSE",
    kind=LICENSE_FILE_KIND,
    sha256="9630430e02c6a317ed7ebb49a35059472decb389e874c6db3d084190ad10f6f8",
    license_ids=["apache-2.0"],
    quoted_lines=["Apache License"],
)
DS1000_CC_BY_SA = LicenseEvidence(
    url="https://raw.githubusercontent.com/xlang-ai/DS-1000/cddd24520f374c6cdf3497adf058467394f3cf0b/LICENSE",
    kind=LICENSE_FILE_KIND,
    sha256="2003829cf643d61b00a76088dd31bb11b8029546f24c56b39fd492adb9281483",
    license_ids=["cc-by-sa-4.0"],
    quoted_lines=["Attribution-ShareAlike 4.0 International"],
)
MEDAGENTBENCH_MIT = LicenseEvidence(
    url="https://raw.githubusercontent.com/stanfordmlgroup/MedAgentBench/99260117137b09f04837a8c18d18a1107efa55ae/LICENSE",
    kind=LICENSE_FILE_KIND,
    sha256="a5dd06db7e5e4d6f790b24d2c54a027e1b5ad7519786bd31a7ff6508cd354828",
    license_ids=["mit"],
    quoted_lines=["MIT License", "Permission is hereby granted, free of charge, to any person obtaining a copy"],
)
SWEBENCH_MULTILINGUAL_MIT = LicenseEvidence(
    url=(
        "https://huggingface.co/datasets/SWE-bench/SWE-bench_Multilingual/blob/"
        "846e647b9f33c0b51b739d005d13d85493c9af09/README.md"
    ),
    kind=README_LICENSE_KIND,
    sha256="c8b96ca94b43344556c610bcc4e836ef6b5472e2e1f9ca561aebd5cc011e3a14",
    license_ids=["mit"],
    quoted_lines=["license: mit"],
)
SWEBENCH_PRO_MIT = LicenseEvidence(
    url="https://raw.githubusercontent.com/scaleapi/SWE-bench_Pro-os/66f92766bba642462d4bbe5479e83f91f9211862/LICENSE",
    kind=LICENSE_FILE_KIND,
    sha256="03a44b2f703779d3f34c18e056da5b893537ca61588e6b15b615a4a612e77fb9",
    license_ids=["mit"],
    quoted_lines=["MIT License", "Permission is hereby granted, free of charge, to any person obtaining a copy"],
)
SWEBENCH_SCIENCE_MIT = LicenseEvidence(
    url=(
        "https://huggingface.co/datasets/OpenMOSS-Team/SWE-bench-Science/blob/"
        "997408298e8e4d09978b1120b95c4540d1a71bcb/README.md"
    ),
    kind=README_LICENSE_KIND,
    sha256="c81dcbb518e0751cf619c4377c0a1a5cbe0576484114a05a92ee42acf3394d82",
    license_ids=["mit"],
    quoted_lines=["license: mit"],
)
SWEBENCH_VERIFIED_MIT = LicenseEvidence(
    url="https://raw.githubusercontent.com/princeton-nlp/SWE-bench/02e7a74ffd0b707aab73d203fe87bdc7c76afc8e/LICENSE",
    kind=LICENSE_FILE_KIND,
    sha256="2bd2e08df7147f67a69b42c10efae09bd4bf119df397371036187d5dd1b02f57",
    license_ids=["mit"],
    quoted_lines=["MIT License", "Permission is hereby granted, free of charge, to any person obtaining a copy"],
)
TERMINAL_BENCH_APACHE = LicenseEvidence(
    url="https://huggingface.co/datasets/DCAgent2/terminal_bench_2/blob/693231ec029249e7c91ed2e414bcc9c45d7cd879/LICENSE",
    kind=LICENSE_FILE_KIND,
    sha256=APACHE_2_0_TEXT_SHA256,
    license_ids=["apache-2.0"],
    quoted_lines=["Apache License"],
)
TASKTROVE_APACHE = LicenseEvidence(
    url=(
        "https://huggingface.co/datasets/open-thoughts/TaskTrove/blob/"
        "02923004846e4e73862c20962f823a6d05100e7a/README.md"
    ),
    kind=README_LICENSE_KIND,
    sha256="a446fa7ff63164d0b2321a807155d13e11d828b20621c43c15924ed826784517",
    license_ids=["apache-2.0"],
    quoted_lines=["license: apache-2.0"],
)
TIMODONNELL_APACHE = LicenseEvidence(
    url=(
        "https://huggingface.co/datasets/timodonnell/bixbench-instruction-following-fixes/blob/"
        "2c3f0114edf9a5d4bae9bc00bc720f24137211dd/README.md"
    ),
    kind=README_LICENSE_KIND,
    sha256="b0227d190fe3131f9fed150aa4576dc445665042865e226102a7a01389e78e44",
    license_ids=["apache-2.0"],
    quoted_lines=["license: apache-2.0"],
)
MULTICHALLENGE_CC_BY = LicenseEvidence(
    url="https://huggingface.co/datasets/ScaleAI/MultiChallenge/blob/670fd81f270314d0f8f82b34fcfe2187fd28f699/README.md",
    kind=README_LICENSE_KIND,
    sha256="5a7c331376ced07501a6fa36d5cdc89102901206955d7a6c7d9bba0abeabee66",
    license_ids=["cc-by-4.0"],
    quoted_lines=["license: cc-by-4.0"],
)
PREDICTED_ACTION_CC_BY = LicenseEvidence(
    url=(
        "https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1/blob/"
        "9643c8103d7bfbc2d7fc4d15991d6739c612ff58/README.md"
    ),
    kind=README_LICENSE_KIND,
    sha256="3875e60f359bc490f8aad9ee89587b1e97969ec04ade1edc0c7f3d2865c1fced",
    license_ids=["cc-by-4.0"],
    quoted_lines=["This dataset is licensed under Creative Commons Attribution 4.0 International (CC-BY 4.0)"],
)
LITMUS_V0_2_LICENSES = LicenseEvidence(
    url=(
        "https://huggingface.co/datasets/nvidia/Nemotron-RL-litmus-bench-v0.2/blob/"
        "c180425444ebcc6db8dafdb897e51a94927df62a/README.md"
    ),
    kind=README_LICENSE_KIND,
    sha256="3262180c1836bf6d4db38c720b82f6991b043c957f99d232cde7eafd5b7f5556",
    license_ids=["cc-by-sa-4.0", "openmdw-1.1"],
    quoted_lines=[
        "license:",
        "- cc-by-sa-4.0",
        "- openmdw-1.1",
        "Governing terms: questions containing data from the ChEMBL database are licensed under CC BY SA 4.0. "
        "All other questions are licensed under OpenMDW 1.1.",
    ],
)
NEMO_STRUCTURED_CC_BY = LicenseEvidence(
    url=(
        "https://huggingface.co/datasets/nvidia/Nemotron-RL-instruction_following-structured_outputs/blob/"
        "4ed3d0e404c03dd47453217ce498c3511aa90a44/README.md"
    ),
    kind=README_LICENSE_KIND,
    sha256="f2ecd078949ddc7b154900af3bc920ed1f44ce088e211ce3b3c31b2781db643f",
    license_ids=["cc-by-4.0"],
    quoted_lines=["license: cc-by-4.0"],
)
TERMINAL_PIVOT_CC_BY = LicenseEvidence(
    url=(
        "https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1/blob/"
        "eaef26944643644c8a3dbbf361ce6128142f5976/README.md"
    ),
    kind=README_LICENSE_KIND,
    sha256="fe5aff159810518e5854ef5aba7c3539288a4eb5c76aa70b2af4c660f8eff0a3",
    license_ids=["cc-by-4.0"],
    quoted_lines=["This dataset is licensed under Creative Commons Attribution 4.0 International (CC-BY-4.0)."],
)
SWE_LEGO_APACHE = LicenseEvidence(
    url=(
        "https://huggingface.co/datasets/PrimeIntellect/SWE-Lego-Real-Data-Verified/blob/"
        "0a1b227ec41f0e96cb8f5c7a1c225258a80edb8d/README.md"
    ),
    kind=README_LICENSE_KIND,
    sha256="1b9cc85506c4d823df7f72630573ed239f6e0d1d959cb71007faaf8a88d6ad10",
    license_ids=["apache-2.0"],
    quoted_lines=["license: apache-2.0", "License mirrors upstream: Apache-2.0."],
)
SCALE_SWE_VERIFIED_CC_BY = LicenseEvidence(
    url=(
        "https://huggingface.co/datasets/PrimeIntellect/Scale-SWE-Verified/blob/"
        "2c29b67e0ea4d7819f60d8a10d7475a7ad89ccd6/README.md"
    ),
    kind=README_LICENSE_KIND,
    sha256="2047000abfffc6709f759f3427a6358cffe4ce42c94ab8b1f2237001cbb7835f",
    license_ids=["cc-by-4.0"],
    quoted_lines=["license: cc-by-4.0", "License mirrors upstream: CC-BY-4.0."],
)
SWE_REBENCH_CC_BY = LicenseEvidence(
    url=(
        "https://huggingface.co/datasets/ibragim-bad/SWE-rebench-V2.1/blob/"
        "26c0145ded93168b0d5d095420155901ad2d5a2f/README.md"
    ),
    kind=README_LICENSE_KIND,
    sha256="10e21fa86fa4aa9631d431db5fa2da96d9ca3f6c7f20c71ffb07713ecb72c77e",
    license_ids=["cc-by-4.0"],
    quoted_lines=["license: cc-by-4.0"],
)
FORGE_REMAINDER_OPENMDW = LicenseEvidence(
    url=(
        "https://huggingface.co/datasets/open-athena/forge-main-remainder-candidate-20261207/blob/"
        "b2d85dbc6994d7500ee3386189b687f72e4fdcc3/README.md"
    ),
    kind=README_LICENSE_KIND,
    sha256="3652d6006846630e633f19cdebc46d6e59297686f2e1095e8196368f71eef7ad",
    license_ids=["openmdw-1.1"],
    quoted_lines=["license: openmdw-1.1"],
)
TASKFORGE_KIMI_OPENMDW = LicenseEvidence(
    url=(
        "https://huggingface.co/datasets/open-athena/taskforge-kimi-rich-candidate-20261207/blob/"
        "9cb77048bbada95b72441191648956315815f940/README.md"
    ),
    kind=README_LICENSE_KIND,
    sha256="f91f97f345cab7ad7482344c46e1294b0b5e053c501ce95c007c2323fa763f1f",
    license_ids=["openmdw-1.1"],
    quoted_lines=["license: openmdw-1.1"],
)
MARIN_APACHE = LicenseEvidence(
    url=("https://raw.githubusercontent.com/marin-community/marin/" "6b01f431f9479c87aaa0cf02818d787f96abb022/LICENSE"),
    kind=FIRST_PARTY_LICENSE_KIND,
    sha256=APACHE_2_0_TEXT_SHA256,
    license_ids=["apache-2.0"],
    quoted_lines=["Apache License"],
)
# Settled GAIR OpenSWE ruling (2026-11-17, reaffirmed 11/18, 11/27, 12/22, 12/29):
# GAIR's AGPL terms apply only to GAIR tooling; task data follows each task's upstream
# repository license under the repackager rule, keeping only tasks from permissively
# licensed repos. Live Atlas permissive-subset receipt: 347ae115-e483-4f46-9110-a9db431f3ff6
# (branch benfeuer/atlas-openswe-permissive, 30,704 permissive-only tasks).
GAIR_OPENSWE_PERMISSIVE = LicenseEvidence(
    url=("https://huggingface.co/datasets/GAIR/OpenSWE/resolve/" "a8db93af5335df2c8baac0cd1ff367e4d475d3d7/README.md"),
    kind=README_LICENSE_KIND,
    sha256="72bd3d5961836cbcc70d598bbccd07c75fee85c8b8e09747d5c6f187d97900b1",
    license_ids=["cc-by-4.0"],
    quoted_lines=[
        "Settled GAIR OpenSWE permissive-repo-subset ruling: keep permissive upstream repos only "
        "(live receipt 347ae115-e483-4f46-9110-a9db431f3ff6, 30,704 tasks).",
    ],
)


@dataclass(frozen=True)
class PinnedLicense:
    """The license document and source pin one catalog row's receipt rests on."""

    dataset_id: str
    revision: str
    evidence: tuple[LicenseEvidence, ...]
    bundled_third_party: bool = False
    model_generated_outputs: bool = False

    def receipt(self, source_id: str) -> LicenseReceipt:
        return LicenseReceipt(
            source_id=source_id,
            dataset_id=self.dataset_id,
            revision=self.revision,
            resolved_at=RESOLVED_AT,
            resolver_version=LICENSE_RESOLVER_VERSION,
            evidence=list(self.evidence),
            bundled_third_party=self.bundled_third_party,
            model_generated_outputs=self.model_generated_outputs,
        )


TASKTROVE_PINNED = PinnedLicense(
    "open-thoughts/TaskTrove",
    "02923004846e4e73862c20962f823a6d05100e7a",
    (TASKTROVE_APACHE,),
    bundled_third_party=True,
    model_generated_outputs=True,
)
TIMODONNELL_PINNED = PinnedLicense(
    "timodonnell/bixbench-instruction-following-fixes",
    "2c3f0114edf9a5d4bae9bc00bc720f24137211dd",
    (TIMODONNELL_APACHE,),
    model_generated_outputs=True,
)
SWEBENCH_PRO_PINNED = PinnedLicense(
    "https://codeload.github.com/scaleapi/SWE-bench_Pro-os/tar.gz/66f92766bba642462d4bbe5479e83f91f9211862",
    "a459a929729c95d15cb7b4c5c599d36ea4e9a067bedc9d018cee6032b577e6cc",
    (SWEBENCH_PRO_MIT,),
    bundled_third_party=True,
)
SWEBENCH_MULTILINGUAL_PINNED = PinnedLicense(
    "https://codeload.github.com/laude-institute/harbor-datasets/tar.gz/19fb29e2b4d1e24615f620541b1a91461c00f5c5",
    "acf34269d8d282fc2fba779f973ef4cd0cf80c9745076294cbfc128601574325",
    (SWEBENCH_MULTILINGUAL_MIT,),
    bundled_third_party=True,
)

LICENSES: dict[str, PinnedLicense] = {
    # Harbor evaluation cohorts: the pinned package release plus the benchmark's own license.
    "Harbor:bfcl-parity": PinnedLicense(
        "DCAgent2/bfcl-parity",
        "c43075f07c969fa30658d28f7f48c3bc9f2b02b2",
        (BFCL_APACHE,),
        bundled_third_party=True,
    ),
    "Harbor:bfcl-parity-1.0-pi": PinnedLicense(
        "https://codeload.github.com/laude-institute/harbor-datasets/tar.gz/6bedd7878dc5d6f3456b4d80b781eb3c2d84f262",
        "f184ca6f3b79a2e0a0c5491e18ede5e3a381b0492a8855e7804c51c91852a780",
        (BFCL_APACHE,),
        bundled_third_party=True,
    ),
    "Harbor:bixbench": PinnedLicense(
        "https://codeload.github.com/penfever/harbor-datasets/tar.gz/454d04b5427fd90de78d7bec9dfe57561a21ff03",
        "0a5edab87016e32c6760f813cca681d8215ac9e48f271608516eb61656766658",
        (BIXBENCH_APACHE,),
        bundled_third_party=True,
    ),
    "Harbor:ds-1000-mini-200": PinnedLicense(
        "https://codeload.github.com/penfever/harbor-datasets/tar.gz/cedf53d7193626b466c856b5021c4056106bfd84",
        "0f5f1022b497ebf9a70b7ab4803a1e77048cf2bca43081a1c9e08ede0ce29872",
        (DS1000_CC_BY_SA,),
        bundled_third_party=True,
    ),
    "Harbor:medagentbench": PinnedLicense(
        "DCAgent/medagentbench",
        "d25e5bd284ebdd812c21a6430598e9d7a73589ec",
        (MEDAGENTBENCH_MIT,),
        bundled_third_party=True,
    ),
    "Harbor:swebench-multilingual": SWEBENCH_MULTILINGUAL_PINNED,
    "Harbor:swebench-multilingual-100": SWEBENCH_MULTILINGUAL_PINNED,
    "Harbor:swebench-pro": SWEBENCH_PRO_PINNED,
    "Harbor:swebench-pro-200": SWEBENCH_PRO_PINNED,
    "Harbor:swebench-pro-hard": SWEBENCH_PRO_PINNED,
    "Harbor:swebench-pro-smoke": SWEBENCH_PRO_PINNED,
    "Harbor:swebench-science-pi-xhigh": PinnedLicense(
        "OpenMOSS-Team/SWE-bench-Science",
        "997408298e8e4d09978b1120b95c4540d1a71bcb",
        (SWEBENCH_SCIENCE_MIT,),
        bundled_third_party=True,
    ),
    "Harbor:swebench-verified": PinnedLicense(
        "DCAgent/swebench-verified",
        "0e4345c345395a3371f0b79d891a59fdbf74e9a8",
        (SWEBENCH_VERIFIED_MIT,),
        bundled_third_party=True,
    ),
    "Harbor:swebench-verified-1.0-mini-swe": PinnedLicense(
        "https://codeload.github.com/laude-institute/harbor-datasets/tar.gz/86723674f04e4209ac479d0fb75d9d9f44b4377e",
        "8fbd43bada1b6a00da8eb4ebf3d0641fed904d113dfb0545584be8b75098d7c2",
        (SWEBENCH_VERIFIED_MIT,),
        bundled_third_party=True,
    ),
    "Harbor:swebench-verified-100": PinnedLicense(
        "DCAgent2/swebench-verified-random-100-folders",
        "0c553bd6d05d451907afb8db31dba84759ccc993",
        (SWEBENCH_VERIFIED_MIT,),
        bundled_third_party=True,
    ),
    "Harbor:terminal-bench-2.0": PinnedLicense(
        "DCAgent2/terminal_bench_2",
        "693231ec029249e7c91ed2e414bcc9c45d7cd879",
        (TERMINAL_BENCH_APACHE,),
        bundled_third_party=True,
    ),
    # Marin first-party Taskforge releases: the program's own Apache-2.0 grant, or the release
    # card's OpenMDW-1.1 that Atlas resolved at the private pin.
    "Marin:forge-main-20261117": PinnedLicense(
        "open-athena/forge-main-taskcompendium-20261117",
        "2f1155cb0278fbb3dd4ee5b0685ae68800d2a143",
        (MARIN_APACHE,),
        model_generated_outputs=True,
    ),
    "Marin:forge-main-remainder-20261207": PinnedLicense(
        "open-athena/forge-main-remainder-candidate-20261207",
        "b2d85dbc6994d7500ee3386189b687f72e4fdcc3",
        (FORGE_REMAINDER_OPENMDW,),
        model_generated_outputs=True,
    ),
    "Marin:taskforge-kimi-rich-20261207": PinnedLicense(
        "open-athena/taskforge-kimi-rich-candidate-20261207",
        "9cb77048bbada95b72441191648956315815f940",
        (TASKFORGE_KIMI_OPENMDW,),
        model_generated_outputs=True,
    ),
    # Nemotron and Nvidia releases: the upstream card the repair release republishes.
    "Nemotron:Nemotron-RL-instruction_following-structured_outputs": PinnedLicense(
        "open-athena/nemo-structured-outputs-train-20261124-b-v1",
        "5ded632a368b9a7665f08f94348f46346789e7d7",
        (NEMO_STRUCTURED_CC_BY,),
    ),
    "Nemotron:nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1@v2": PinnedLicense(
        "open-athena/atlas-terminal-pivot-oracle-20261115-v1",
        "749601f48a75f03d4068e5d2106ffed706f5fec7",
        (TERMINAL_PIVOT_CC_BY,),
        bundled_third_party=True,
    ),
    "Nemotron:predicted-action": PinnedLicense(
        "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1",
        "9643c8103d7bfbc2d7fc4d15991d6739c612ff58",
        (PREDICTED_ACTION_CC_BY,),
    ),
    "Nvidia:Nemotron-RL-litmus-bench-v0.2/train": PinnedLicense(
        "nvidia/Nemotron-RL-litmus-bench-v0.2",
        "c180425444ebcc6db8dafdb897e51a94927df62a",
        (LITMUS_V0_2_LICENSES,),
        bundled_third_party=True,
    ),
    # PrimeIntellect and SWE-rebench releases: the upstream card at the pin the release republishes.
    "PrimeIntellect:PrimeIntellect/SWE-Lego-Real-Data-Verified": PinnedLicense(
        "open-athena/primeintellect-swe-lego-real-data-verified-qc-drop-20261207-v1",
        "78363b4436893125567e0dab4e25eeeacf6e4cd5",
        (SWE_LEGO_APACHE,),
        bundled_third_party=True,
    ),
    "PrimeIntellect:PrimeIntellect/Scale-SWE-Verified": PinnedLicense(
        "PrimeIntellect/Scale-SWE-Verified",
        "2c29b67e0ea4d7819f60d8a10d7475a7ad89ccd6",
        (SCALE_SWE_VERIFIED_CC_BY,),
        bundled_third_party=True,
    ),
    "SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124": PinnedLicense(
        "open-athena/swe-rebench-v2-1-repaired-release-20261228-v1",
        "8d4925d5a05ef2b5259197137c63edc297dc8623",
        (SWE_REBENCH_CC_BY,),
        bundled_third_party=True,
    ),
    "ScaleAI:multichallenge": PinnedLicense(
        "ScaleAI/MultiChallenge",
        "670fd81f270314d0f8f82b34fcfe2187fd28f699",
        (MULTICHALLENGE_CC_BY,),
    ),
    # TaskTrove configs: the TaskTrove card's Apache-2.0 at the pin every config ships from.
    "TaskTrove:DCAgent2__nl2bash-tasks-cleaned-oracle-v2": TASKTROVE_PINNED,
    "TaskTrove:laion__exp_rpt_bugsinpy-v4": TASKTROVE_PINNED,
    "TaskTrove:laion__glaive-code-assistant-sandboxes-verified-v2": TASKTROVE_PINNED,
    "TaskTrove:laion__nemotron-gym-agent-calendar-v2": TASKTROVE_PINNED,
    "TaskTrove:laion__nemotron-gym-agentic-function-calling-pivot-v3": TASKTROVE_PINNED,
    "TaskTrove:laion__nemotron-gym-agentic-indirect-prompt-injection-v3": TASKTROVE_PINNED,
    "TaskTrove:laion__nemotron-gym-agentic-swe-pivot-v4": TASKTROVE_PINNED,
    "TaskTrove:laion__nemotron-gym-cfbench-v4": TASKTROVE_PINNED,
    "TaskTrove:laion__nemotron-gym-identity-following-v4": TASKTROVE_PINNED,
    "TaskTrove:laion__nemotron-gym-instruction-following-adversarial-v5": TASKTROVE_PINNED,
    "TaskTrove:laion__nemotron-gym-instruction-following-calendar-v3": TASKTROVE_PINNED,
    "TaskTrove:laion__nemotron-gym-instruction-following-multiturnchat-v4": TASKTROVE_PINNED,
    "TaskTrove:laion__nemotron-gym-inverse-ifeval-v4": TASKTROVE_PINNED,
    "TaskTrove:laion__nemotron-gym-litmus-bench-v2": TASKTROVE_PINNED,
    "TaskTrove:laion__nemotron-gym-multichallenge-vanilla-v3": TASKTROVE_PINNED,
    "TaskTrove:laion__nemotron-gym-sysbench-v4": TASKTROVE_PINNED,
    "TaskTrove:laion__openswe-tasks-patched-v7-oracle-success": TASKTROVE_PINNED,
    "TaskTrove:laion__r2egym-patched-full-oracle-v3": TASKTROVE_PINNED,
    "TaskTrove:laion__stackexchange-codereview-sandboxes-verified-v2": TASKTROVE_PINNED,
    "TaskTrove:laion__stackexchange-overflow-sandboxes-verified-v2": TASKTROVE_PINNED,
    "TaskTrove:laion__stackexchange-superuser-sandboxes-verified-v2": TASKTROVE_PINNED,
    "TaskTrove:laion__stackexchange-tezos-sandboxes-verified-v2": TASKTROVE_PINNED,
    "TaskTrove:laion__stackexchange-unix-sandboxes-verified-v2": TASKTROVE_PINNED,
    "TaskTrove:laion__swegym-tasks-patched-validated-v5": TASKTROVE_PINNED,
    "TaskTrove:laion__wizardlm-orca-v4": TASKTROVE_PINNED,
    # GAIR OpenSWE: settled permissive-repo-subset ruling (keep permissive upstream repos only;
    # live Atlas receipt 347ae115-e483-4f46-9110-a9db431f3ff6, 30,704 tasks).
    "TaskTrove:GAIR__OpenSWE__openswe_oss": PinnedLicense(
        "open-athena/tasktrove-gair-openswe-oss-base-only-20261215-v1",
        "f63e303750661a9172c1bbf9921c3fefab24ab78",
        (GAIR_OPENSWE_PERMISSIVE,),
        bundled_third_party=True,
    ),
    # timodonnell's synthetic bixbench fixes: the dataset card's Apache-2.0 at the pin.
    "timodonnell:bixbench-instruction-following-fixes/calibration": TIMODONNELL_PINNED,
    "timodonnell:bixbench-instruction-following-fixes/evaluation": TIMODONNELL_PINNED,
    "timodonnell:bixbench-instruction-following-fixes/train": TIMODONNELL_PINNED,
}
"""Every audited source id with a pinned permissive grant, mapped to the license it rests on."""


def attach_license_receipts(sources: list[RlDataSource]) -> list[RlDataSource]:
    """Attach each source's pinned license receipt to its declaration.

    A table entry must name the pin the declaration consumes, and the declaration must not already
    carry a receipt: one row keeps one authoritative license fact.
    """
    attached = []
    for source in sources:
        entry = LICENSES.get(source.info.id)
        if entry is None:
            attached.append(source)
            continue
        dataset = source.dataset
        pin = (dataset.name, dataset.revision) if dataset is not None else None
        if pin != (entry.dataset_id, entry.revision):
            raise ValueError(
                f"License backfill for {source.info.id} names pin {entry.dataset_id}@{entry.revision}, "
                f"not the declared {pin}"
            )
        if source.info.license_receipt is not None:
            raise ValueError(f"Source {source.info.id} declares a license receipt beside its backfill entry")
        attached.append(replace(source, info=replace(source.info, license_receipt=entry.receipt(source.info.id))))
    return attached
