# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Canonical registry of Datakit sources that retain structured conversations."""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache, cached_property
from types import MappingProxyType
from typing import Literal
from urllib.parse import urlsplit

from finestore.rl.curation import DeconReceiptStatus
from finestore.rl.status_taxonomy import REASON_EXPLANATIONS, ExclusionReason

from marin.datakit.chat_render import render_chat_step
from marin.datakit.download.agenttrove import agenttrove_chat_normalize_steps
from marin.datakit.download.calibforge_relay import SOURCE_NAME as CALIBFORGE_RELAY_SOURCE
from marin.datakit.download.calibforge_relay import calibforge_relay_chat_normalize_steps
from marin.datakit.download.codefeedback_instruction import SOURCE_NAME as CODEFEEDBACK_INSTRUCTION_SOURCE
from marin.datakit.download.codefeedback_instruction import codefeedback_instruction_chat_normalize_steps
from marin.datakit.download.coderforge import coderforge_chat_normalize_steps
from marin.datakit.download.csharp_code_review import SOURCE_NAME as CSHARP_CODE_REVIEW_SOURCE
from marin.datakit.download.csharp_code_review import csharp_code_review_chat_normalize_steps
from marin.datakit.download.davinci_dev import davinci_dev_env_native_chat_normalize_steps
from marin.datakit.download.glm53_compaction import glm53_compaction_chat_normalize_steps
from marin.datakit.download.glm53_format_following import glm53_format_following_chat_normalize_steps
from marin.datakit.download.glm_kernelgym_rollouts import glm_kernelgym_rollouts_chat_normalize_steps
from marin.datakit.download.goedel_prover_v3 import ITERATIONS as GOEDEL_ITERATIONS
from marin.datakit.download.goedel_prover_v3 import SOURCE_PREFIX as GOEDEL_SOURCE_PREFIX
from marin.datakit.download.goedel_prover_v3 import goedel_prover_v3_chat_normalize_steps
from marin.datakit.download.gpt_oss_rollouts import gpt_oss_rollouts_chat_normalize_steps
from marin.datakit.download.ling_coder_sft import SOURCE_NAME as LING_CODER_SFT_SOURCE
from marin.datakit.download.ling_coder_sft import ling_coder_sft_chat_normalize_steps
from marin.datakit.download.magicoder_oss_instruct import SOURCE_NAME as MAGICODER_OSS_INSTRUCT_SOURCE
from marin.datakit.download.magicoder_oss_instruct import magicoder_oss_instruct_chat_normalize_steps
from marin.datakit.download.magicoder_rust import SOURCE_NAME as MAGICODER_RUST_SOURCE
from marin.datakit.download.magicoder_rust import magicoder_rust_chat_normalize_steps
from marin.datakit.download.massive import massive_chat_normalize_steps
from marin.datakit.download.matlab_questions_answers import SOURCE_NAME as MATLAB_QUESTIONS_ANSWERS_SOURCE
from marin.datakit.download.matlab_questions_answers import matlab_questions_answers_chat_normalize_steps
from marin.datakit.download.mceval_asm import SOURCE_NAME as MCEVAL_ASM_SOURCE
from marin.datakit.download.mceval_asm import mceval_asm_chat_normalize_steps
from marin.datakit.download.mceval_instruct import SOURCE_NAME as MCEVAL_INSTRUCT_SOURCE
from marin.datakit.download.mceval_instruct import mceval_instruct_chat_normalize_steps
from marin.datakit.download.nemotron_sft_v3 import nemotron_sft_v3_chat_normalize_steps
from marin.datakit.download.nemotron_terminal import nemotron_terminal_chat_normalize_steps
from marin.datakit.download.nemotron_v2 import nemotron_sft_chat_normalize_steps
from marin.datakit.download.numinamath_tir import numinamath_tir_chat_normalize_steps
from marin.datakit.download.numinamath_v1_5 import numinamath_v1_5_chat_normalize_steps
from marin.datakit.download.open_swe_traces import OPEN_SWE_TRACES_PARTITIONS, open_swe_traces_chat_normalize_steps
from marin.datakit.download.openthoughts4_code import openthoughts4_code_chat_normalize_steps
from marin.datakit.download.penfever_rollouts import penfever_rollouts_chat_normalize_steps
from marin.datakit.download.rust_coder import SOURCE_NAME as RUST_CODER_SOURCE
from marin.datakit.download.rust_coder import rust_coder_chat_normalize_steps
from marin.datakit.download.sonar_dsp_instructions import SOURCE_NAME as SONAR_DSP_INSTRUCTIONS_SOURCE
from marin.datakit.download.sonar_dsp_instructions import sonar_dsp_instructions_chat_normalize_steps
from marin.datakit.download.strandset_rust import SOURCE_NAME as STRANDSET_RUST_SOURCE
from marin.datakit.download.strandset_rust import strandset_rust_chat_normalize_steps
from marin.datakit.download.superior_reasoning import superior_reasoning_chat_normalize_steps
from marin.datakit.download.swe_rebench_openhands import swe_rebench_openhands_chat_normalize_steps
from marin.datakit.download.swe_zero_12m import swe_zero_12m_chat_normalize_steps
from marin.datakit.download.synthetic1 import synthetic1_chat_normalize_steps
from marin.datakit.download.synthetic_misconceptions import synthetic_misconceptions_chat_normalize_steps
from marin.datakit.normalize import normalize_step
from marin.datakit.sources import all_sources
from marin.execution.step_spec import StepSpec


@dataclass(frozen=True)
class DatakitChatSource:
    """An SFT source with structured chat and normalized rendered-text artifacts."""

    name: str
    chat_steps: tuple[StepSpec, ...]
    rough_token_count_b: float

    @property
    def chat_normalized(self) -> StepSpec:
        return self.chat_steps[-1]

    @cached_property
    def rendered(self) -> StepSpec:
        return render_chat_step(name=f"rendered/sft/{self.name}", chat=self.chat_normalized)

    @cached_property
    def normalized(self) -> StepSpec:
        return normalize_step(name=f"normalized/sft/{self.name}", download=self.rendered)

    @property
    def normalize_steps(self) -> tuple[StepSpec, ...]:
        return (*self.chat_steps, self.rendered, self.normalized)


SFT_RECEIPT_PREFIX = "s3://marin-us-east-02a/marin/datakit/sft-registration/"
"""Prefix holding one immutable registration receipt per registered SFT source."""

SFT_INTENDED_USE: Literal["train"] = "train"
"""Datakit SFT sources are declared for supervised training use."""

_FULL_REVISION = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class SftRegistration:
    """One completed Datakit SFT registration that admits a source variant for training.

    The receipt is the admission evidence: it binds the pinned revision to the
    prepared training population, its tokenizer, chat template, eval manifests
    and decontamination drops. ``training_tokens`` is the receipt's measured
    count, independent of the rough mixture weight on ``DatakitChatSource``.
    """

    registry_source: str
    hf_repo: str
    revision: str
    license: str
    chat_rows: int
    training_rows: int
    training_tokens: int
    status: DeconReceiptStatus
    receipt_uri: str

    @property
    def dataset_url(self) -> str:
        return f"https://huggingface.co/datasets/{self.hf_repo}/tree/{self.revision}"


@dataclass(frozen=True)
class ExcludedSftSource:
    """An SFT candidate the source review excluded before registration.

    The typed reason states the ruling; ``detail`` records the finding at the
    pin and ``evidence_url`` points at the pinned upstream it was made on.
    """

    name: str
    hf_repo: str
    revision: str | None
    exclusion_reason: ExclusionReason
    detail: str
    evidence_url: str
    intended_use: Literal["train"] = SFT_INTENDED_USE


# Registrations issued for the license-clean language-gap SFT sources of #13921.
# Counts are the receipts' measured populations; the receipt URI is the
# admission evidence for each pinned source.
SFT_REGISTRATIONS: Mapping[str, SftRegistration] = MappingProxyType(
    {
        registration.registry_source: registration
        for registration in (
            SftRegistration(
                registry_source="strandset-rust",
                hf_repo="Fortytwo-Network/Strandset-Rust-v1",
                revision="0a8d223302712a2b34a6ad4ce1fd679031894b3d",
                license="Apache-2.0",
                chat_rows=190_156,
                training_rows=190_156,
                training_tokens=70_593_995,
                status=DeconReceiptStatus.CLEAN,
                receipt_uri=f"{SFT_RECEIPT_PREFIX}strandset-rust_682b3de7/receipt.json",
            ),
            SftRegistration(
                registry_source="ling-coder-sft-r-julia",
                hf_repo="MnemicAI/Ling-Coder-SFT-English-Clean",
                revision="b2ce7ec4a63f0ef3985793a0e62ecdaa0f1d158c",
                license="Apache-2.0",
                chat_rows=94_273,
                training_rows=94_273,
                training_tokens=73_951_406,
                status=DeconReceiptStatus.CLEAN,
                receipt_uri=f"{SFT_RECEIPT_PREFIX}ling-coder-sft-r-julia_d58074d8/receipt.json",
            ),
            SftRegistration(
                registry_source="codefeedback-filtered-instruction",
                hf_repo="m-a-p/CodeFeedback-Filtered-Instruction",
                revision="a08c213a9748c66c15d0225814be80a2e77adf4a",
                license="Apache-2.0",
                chat_rows=144_010,
                training_rows=143_909,
                training_tokens=77_060_093,
                status=DeconReceiptStatus.REMEDIATED,
                receipt_uri=f"{SFT_RECEIPT_PREFIX}codefeedback-filtered-instruction_091b0583/receipt.json",
            ),
            SftRegistration(
                registry_source="magicoder-oss-instruct",
                hf_repo="ise-uiuc/Magicoder-OSS-Instruct-75K",
                revision="5f839b1f368a76b161028bb9edff055db34022b2",
                license="MIT",
                chat_rows=75_197,
                training_rows=75_197,
                training_tokens=43_709_408,
                status=DeconReceiptStatus.CLEAN,
                receipt_uri=f"{SFT_RECEIPT_PREFIX}magicoder-oss-instruct_9e102b43/receipt.json",
            ),
            SftRegistration(
                registry_source="mceval-instruct",
                hf_repo="Multilingual-Multimodal-NLP/McEval-Instruct",
                revision="57bd46727e49ac3e2890218a146d35c2454a8496",
                license="CC-BY-SA-4.0",
                chat_rows=35_943,
                training_rows=35_943,
                training_tokens=31_486_693,
                status=DeconReceiptStatus.CLEAN,
                receipt_uri=f"{SFT_RECEIPT_PREFIX}mceval-instruct_db15e294/receipt.json",
            ),
            SftRegistration(
                registry_source="magicoder-oss-instruct-rust",
                hf_repo="WrittenWithRust/Magicoder-OSS-Instruct-Rust-cleaned-3.9K",
                revision="fb7d211e9fa56a03916b1b85b1b9dcebf47a9c12",
                license="MIT",
                chat_rows=3_909,
                training_rows=3_909,
                training_tokens=2_370_722,
                status=DeconReceiptStatus.CLEAN,
                receipt_uri=f"{SFT_RECEIPT_PREFIX}magicoder-oss-instruct-rust_296a4e06/receipt.json",
            ),
            SftRegistration(
                registry_source="rust-coder",
                hf_repo="Convence/Rust-Coder",
                revision="ca81dd669fbc5cb5814b860698727a27a3c08dd4",
                license="Apache-2.0",
                chat_rows=12_000,
                training_rows=12_000,
                training_tokens=1_870_639,
                status=DeconReceiptStatus.CLEAN,
                receipt_uri=f"{SFT_RECEIPT_PREFIX}rust-coder_028a21bb/receipt.json",
            ),
            SftRegistration(
                registry_source="mceval-asm",
                hf_repo="murodbek/mceval_asm",
                revision="9e8d0e485f672cfab902a47f11c7c53950d6d40a",
                license="CC-BY-SA-4.0",
                chat_rows=799,
                training_rows=799,
                training_tokens=1_079_499,
                status=DeconReceiptStatus.CLEAN,
                receipt_uri=f"{SFT_RECEIPT_PREFIX}mceval-asm_ce35e19f/receipt.json",
            ),
            SftRegistration(
                registry_source="csharp-code-review",
                hf_repo="kdrapel/csharp-dotnet-reviewing-reasoning-traces",
                revision="42719518ffd3de8023ba251c3317b216d17a5192",
                license="Apache-2.0",
                chat_rows=244,
                training_rows=244,
                training_tokens=538_396,
                status=DeconReceiptStatus.CLEAN,
                receipt_uri=f"{SFT_RECEIPT_PREFIX}csharp-code-review_186697cb/receipt.json",
            ),
            SftRegistration(
                registry_source="sonar-dsp-instructions",
                hf_repo="ALEXJMATHEW/adaption-sonar-dsp-instructions",
                revision="d92c5f558957f70eac117da541c3fbd4f57bafce",
                license="MIT",
                chat_rows=260,
                training_rows=260,
                training_tokens=1_113_438,
                status=DeconReceiptStatus.CLEAN,
                receipt_uri=f"{SFT_RECEIPT_PREFIX}sonar-dsp-instructions_0841b410/receipt.json",
            ),
            SftRegistration(
                registry_source="matlab-questions-answers",
                hf_repo="EmAllen-TW/MatLab-Questions-Answers",
                revision="178572f1cbcbb4d6c20789ec377956fb366c7064",
                license="Apache-2.0",
                chat_rows=139,
                training_rows=139,
                training_tokens=11_708,
                status=DeconReceiptStatus.CLEAN,
                receipt_uri=f"{SFT_RECEIPT_PREFIX}matlab-questions-answers_17f87f26/receipt.json",
            ),
        )
    }
)

# Candidates the language-gap review rejected before registration (#13921). Two
# of them were only reviewed at a short commit abbreviation; their ``revision``
# stays None rather than publishing a pin the review never established.
SFT_EXCLUSIONS: Mapping[str, ExcludedSftSource] = MappingProxyType(
    {
        excluded.name: excluded
        for excluded in (
            ExcludedSftSource(
                name="smcleod/golang-coder",
                hf_repo="smcleod/golang-coder",
                revision="2269d63809631ea98609ecfb242d2671336bc4c1",
                exclusion_reason=ExclusionReason.LICENSE_NOT_ESTABLISHED,
                detail=(
                    "The pinned MIT card covers an aggregate that includes "
                    "google/code_x_glue_ct_code_to_text (C-UDA) rows, and no per-row license is recorded."
                ),
                evidence_url=(
                    "https://huggingface.co/datasets/smcleod/golang-coder"
                    "/tree/2269d63809631ea98609ecfb242d2671336bc4c1"
                ),
            ),
            ExcludedSftSource(
                name="open-r1/codeforces-submissions",
                hf_repo="open-r1/codeforces-submissions",
                revision=None,
                exclusion_reason=ExclusionReason.LICENSE_NOT_ESTABLISHED,
                detail=(
                    "The card claims CC-BY-4.0 over 12.6M scraped Codeforces user submissions with no "
                    "per-submission provenance. The review recorded the pin only as 07e7bf31."
                ),
                evidence_url="https://huggingface.co/datasets/open-r1/codeforces-submissions",
            ),
            ExcludedSftSource(
                name="AmareshHebbar/leetcode-codegen-javascript",
                hf_repo="AmareshHebbar/leetcode-codegen-javascript",
                revision="4e7a738e0d8c384e89c2c7bf338113b931521111",
                exclusion_reason=ExclusionReason.LICENSE_NOT_ESTABLISHED,
                detail=(
                    "The MIT claim covers solutions extracted from the third-party doocs/leetcode "
                    "repository, which records no upstream license."
                ),
                evidence_url=(
                    "https://huggingface.co/datasets/AmareshHebbar/leetcode-codegen-javascript"
                    "/tree/4e7a738e0d8c384e89c2c7bf338113b931521111"
                ),
            ),
            ExcludedSftSource(
                name="HPC-Forran2Cpp/HPC_Fortran_CPP",
                hf_repo="HPC-Forran2Cpp/HPC_Fortran_CPP",
                revision="aa4ba8ec5240b20d4f60d25f13e7641777d2b548",
                exclusion_reason=ExclusionReason.LICENSE_NOT_ESTABLISHED,
                detail=(
                    "The MIT claim covers republished NAS, DRB and Polybench benchmark sources whose "
                    "licenses are not restated."
                ),
                evidence_url=(
                    "https://huggingface.co/datasets/HPC-Forran2Cpp/HPC_Fortran_CPP"
                    "/tree/aa4ba8ec5240b20d4f60d25f13e7641777d2b548"
                ),
            ),
            ExcludedSftSource(
                name="codeparrot/xlcost-text-to-code",
                hf_repo="codeparrot/xlcost-text-to-code",
                revision="60c5c133f043a5cffe162f9de1c62b9d88f309cf",
                exclusion_reason=ExclusionReason.PAYLOAD_NOT_FAITHFUL,
                detail=(
                    "The payload's ``code`` field holds whitespace-stripped token streams, so the "
                    "source code cannot be restored faithfully."
                ),
                evidence_url=(
                    "https://huggingface.co/datasets/codeparrot/xlcost-text-to-code"
                    "/tree/60c5c133f043a5cffe162f9de1c62b9d88f309cf"
                ),
            ),
            ExcludedSftSource(
                name="LLM4Binary/decompile-bench",
                hf_repo="LLM4Binary/decompile-bench",
                revision=None,
                exclusion_reason=ExclusionReason.PAYLOAD_FORMAT_UNSUPPORTED,
                detail=(
                    "The payload is Hub ``.arrow`` shards, which the download and row-count contract "
                    "does not read. The review recorded the pin only as 4b708c22."
                ),
                evidence_url="https://huggingface.co/datasets/LLM4Binary/decompile-bench",
            ),
            ExcludedSftSource(
                name="MCES10-Software/SwiftUI-Code-Examples",
                hf_repo="MCES10-Software/SwiftUI-Code-Examples",
                revision="cc488ff86ded229b4b30c9dc9b8073949818aa70",
                exclusion_reason=ExclusionReason.PAYLOAD_FORMAT_UNSUPPORTED,
                detail="The payload is CSV only.",
                evidence_url=(
                    "https://huggingface.co/datasets/MCES10-Software/SwiftUI-Code-Examples"
                    "/tree/cc488ff86ded229b4b30c9dc9b8073949818aa70"
                ),
            ),
            ExcludedSftSource(
                name="gauravsirola/sas_to_python_base_dataset",
                hf_repo="gauravsirola/sas_to_python_base_dataset",
                revision="17a132d9ae2cd907e300b75d0278903fd911c19c",
                exclusion_reason=ExclusionReason.PAYLOAD_FORMAT_UNSUPPORTED,
                detail="The payload is a 30-row CSV.",
                evidence_url=(
                    "https://huggingface.co/datasets/gauravsirola/sas_to_python_base_dataset"
                    "/tree/17a132d9ae2cd907e300b75d0278903fd911c19c"
                ),
            ),
            ExcludedSftSource(
                name="ALEXJMATHEW/hydroacoustic-instruct-rahab",
                hf_repo="ALEXJMATHEW/hydroacoustic-instruct-rahab",
                revision="174153d1f75f3ef4d5701483cce20a4eb0d8a765",
                exclusion_reason=ExclusionReason.PAYLOAD_NOT_FAITHFUL,
                detail=(
                    "Only 32 of 29,507 rows carry a fenced MATLAB block; the rest is generic "
                    "multi-domain instruction data."
                ),
                evidence_url=(
                    "https://huggingface.co/datasets/ALEXJMATHEW/hydroacoustic-instruct-rahab"
                    "/tree/174153d1f75f3ef4d5701483cce20a4eb0d8a765"
                ),
            ),
        )
    }
)


@cache
def all_sft_registrations() -> dict[str, SftRegistration]:
    """Return registered SFT sources keyed by registry source, checking their receipts."""
    sources = all_sft_sources()
    for name, registration in SFT_REGISTRATIONS.items():
        if name not in sources:
            raise ValueError(f"SFT registration names an unregistered source: {name}")
        if registration.registry_source != name:
            raise ValueError(f"SFT registration key differs from its source: {name}")
        if _FULL_REVISION.fullmatch(registration.revision) is None:
            raise ValueError(f"SFT registration requires an immutable revision: {name}")
        if registration.training_rows > registration.chat_rows:
            raise ValueError(f"SFT registration retains more rows than its chat population: {name}")
        if not registration.receipt_uri.startswith(SFT_RECEIPT_PREFIX):
            raise ValueError(f"SFT registration receipt is outside the registry prefix: {name}")
    return dict(SFT_REGISTRATIONS)


@cache
def excluded_sft_sources() -> dict[str, ExcludedSftSource]:
    """Return excluded SFT candidates keyed by name, checking their evidence."""
    admitted = {registration.hf_repo for registration in all_sft_registrations().values()}
    for name, excluded in SFT_EXCLUSIONS.items():
        if excluded.name != name:
            raise ValueError(f"Excluded SFT source key differs from its name: {name}")
        if excluded.hf_repo in admitted:
            raise ValueError(f"Excluded SFT candidate is registered for training: {name}")
        if excluded.exclusion_reason not in REASON_EXPLANATIONS:
            raise ValueError(f"Excluded SFT source carries an unexplained reason: {name}")
        if excluded.revision is not None and _FULL_REVISION.fullmatch(excluded.revision) is None:
            raise ValueError(f"Excluded SFT source pins a partial revision: {name}")
        if urlsplit(excluded.evidence_url).scheme != "https":
            raise ValueError(f"Excluded SFT source requires an https evidence URL: {name}")
    return dict(SFT_EXCLUSIONS)


_EXCLUDED_CHAT_SOURCES = frozenset(
    {
        # These exports omit the original user request and the literal prompts
        # needed to recover it and the served tool definitions.
        "penfever-traces/qwen35-122b-131k-opencode/nemotron-gym-agent-workplace-v2",
        "penfever-traces/qwen35-122b-131k-opencode/selfinstruct-naive-sandboxes-2-verified",
    }
)
_ChatSourceRow = tuple[str, Callable[[], tuple[StepSpec, ...]]]

# Sum of the rows' loss_tokens, less the dropped summary replies and the audited
# answer-seeking turns.
GOEDEL_ROUGH_TOKEN_COUNTS_B: Mapping[str, float] = MappingProxyType({"iter1": 0.205, "iter2": 0.304})


# These rough mixture weights precede chat conversion and filtering. Safety-v1,
# Math-v3, and Multilingual-v1 Japanese use file-size estimates until materialization.
NEMOTRON_SFT_V3_TOKEN_COUNTS_B: Mapping[str, float] = MappingProxyType(
    {
        "nemotron_sft_v3/agentic_v1/interactive_agent": 0.083861191,
        "nemotron_sft_v3/agentic_v1/tool_calling": 0.907518925,
        "nemotron_sft_v3/agentic_v2/interactive_agent": 1.227454026,
        "nemotron_sft_v3/agentic_v2/search": 0.147017563,
        "nemotron_sft_v3/agentic_v2/tool_calling": 0.038076797,
        "nemotron_sft_v3/arc_agi_v1/large_no_reasoning_no_tools": 0.007520769,
        "nemotron_sft_v3/arc_agi_v1/large_reasoning_and_tools": 1.927429903,
        "nemotron_sft_v3/arc_agi_v1/large_reasoning_no_tools": 4.317173865,
        "nemotron_sft_v3/arc_agi_v1/large_tools_no_reasoning": 0.020800514,
        "nemotron_sft_v3/arc_agi_v1/small_no_reasoning_no_tools": 0.000758374,
        "nemotron_sft_v3/arc_agi_v1/small_reasoning_and_tools": 0.873573674,
        "nemotron_sft_v3/arc_agi_v1/small_reasoning_no_tools": 1.867015171,
        "nemotron_sft_v3/arc_agi_v1/small_tools_no_reasoning": 0.002010211,
        "nemotron_sft_v3/competitive_programming_v2/competitive_coding_cpp": 13.010566683,
        "nemotron_sft_v3/competitive_programming_v2/competitive_coding_python": 13.074348829,
        "nemotron_sft_v3/competitive_programming_v2/exercism": 0.160088736,
        "nemotron_sft_v3/competitive_programming_v2/text_to_sql": 0.335764474,
        "nemotron_sft_v3/cuda_v1/train": 0.024404247,
        "nemotron_sft_v3/finance_v1/train": 9.434139581,
        "nemotron_sft_v3/instruction_following_chat_v2/reasoning_off": 1.380229248,
        "nemotron_sft_v3/instruction_following_chat_v2/reasoning_on": 2.376385569,
        "nemotron_sft_v3/instruction_following_chat_v3/chat": 1.740197225,
        "nemotron_sft_v3/instruction_following_chat_v3/instruction_following": 0.730309827,
        "nemotron_sft_v3/math_proofs_v1/lean": 9.926555549,
        "nemotron_sft_v3/math_proofs_v2/train": 5.197706993,
        "nemotron_sft_v3/math_v2/high": 17.52267726,
        "nemotron_sft_v3/math_v2/low": 2.786466814,
        "nemotron_sft_v3/math_v2/medium": 8.76628449,
        "nemotron_sft_v3/math_v3/train": 38.5,
        "nemotron_sft_v3/math_v4/train": 6.590191116,
        "nemotron_sft_v3/multilingual_v1/code_de": 1.713213187,
        "nemotron_sft_v3/multilingual_v1/code_es": 1.682083794,
        "nemotron_sft_v3/multilingual_v1/code_fr": 1.749340268,
        "nemotron_sft_v3/multilingual_v1/code_it": 1.829606998,
        "nemotron_sft_v3/multilingual_v1/code_ja": 1.75,
        "nemotron_sft_v3/multilingual_v1/code_zh": 1.943310105,
        "nemotron_sft_v3/multilingual_v1/math_de": 2.464101656,
        "nemotron_sft_v3/multilingual_v1/math_es": 1.943996815,
        "nemotron_sft_v3/multilingual_v1/math_fr": 2.197566332,
        "nemotron_sft_v3/multilingual_v1/math_it": 2.518006207,
        "nemotron_sft_v3/multilingual_v1/math_ja": 2.2,
        "nemotron_sft_v3/multilingual_v1/math_zh": 1.669082185,
        "nemotron_sft_v3/multilingual_v1/stem_de": 0.730538293,
        "nemotron_sft_v3/multilingual_v1/stem_es": 0.732458657,
        "nemotron_sft_v3/multilingual_v1/stem_fr": 0.740151717,
        "nemotron_sft_v3/multilingual_v1/stem_it": 0.745118255,
        "nemotron_sft_v3/multilingual_v1/stem_ja": 0.74,
        "nemotron_sft_v3/multilingual_v1/stem_zh": 0.706092417,
        "nemotron_sft_v3/multilingual_v2/code_hi": 0.437524235,
        "nemotron_sft_v3/multilingual_v2/code_ja": 0.40850654,
        "nemotron_sft_v3/multilingual_v2/code_ko": 0.413803472,
        "nemotron_sft_v3/multilingual_v2/code_pt": 0.420317804,
        "nemotron_sft_v3/multilingual_v2/math_hi": 0.28626839,
        "nemotron_sft_v3/multilingual_v2/math_ja": 0.553978973,
        "nemotron_sft_v3/multilingual_v2/math_ko": 0.415381373,
        "nemotron_sft_v3/multilingual_v2/math_pt": 0.345049712,
        "nemotron_sft_v3/multilingual_v2/stem_hi": 0.063312687,
        "nemotron_sft_v3/multilingual_v2/stem_ja": 0.015738635,
        "nemotron_sft_v3/multilingual_v2/stem_ko": 0.041556524,
        "nemotron_sft_v3/multilingual_v2/stem_pt": 0.281053878,
        "nemotron_sft_v3/opencode_v1/agent_skills": 1.415033814,
        "nemotron_sft_v3/opencode_v1/agent_skills_question_tool": 0.709881881,
        "nemotron_sft_v3/opencode_v1/bash_only_tool": 1.377783671,
        "nemotron_sft_v3/opencode_v1/bash_only_tool_skills": 1.276388833,
        "nemotron_sft_v3/opencode_v1/general": 1.205359132,
        "nemotron_sft_v3/opencode_v1/question_tool": 1.158402087,
        "nemotron_sft_v3/safety_v1/train": 0.04,
        "nemotron_sft_v3/safety_v2/train": 0.106256096,
        "nemotron_sft_v3/science_v2/rqa": 2.858648936,
        "nemotron_sft_v3/science_v2/so": 3.783833,
        "nemotron_sft_v3/science_v2/syn_mcq": 0.130918756,
        "nemotron_sft_v3/science_v2/vendor": 8.223998093,
        "nemotron_sft_v3/swe_v1/r2e_gym": 2.592622304,
        "nemotron_sft_v3/swe_v2/agentless": 1.477754554,
        "nemotron_sft_v3/swe_v2/openhands_swe": 2.338105506,
    }
)


@cache
def all_sft_sources() -> dict[str, DatakitChatSource]:
    """Return SFT sources with Harmony-to-text normalization pipelines."""
    penfever_steps = cache(penfever_rollouts_chat_normalize_steps)
    nemotron_steps = cache(nemotron_sft_chat_normalize_steps)
    nemotron_v3_steps = cache(nemotron_sft_v3_chat_normalize_steps)
    goedel_steps = cache(goedel_prover_v3_chat_normalize_steps)
    rows: list[_ChatSourceRow] = [
        ("agenttrove", agenttrove_chat_normalize_steps),
        ("agenttrove-glm53-compactions", glm53_compaction_chat_normalize_steps),
        (CALIBFORGE_RELAY_SOURCE, calibforge_relay_chat_normalize_steps),
        ("wildchat-glm53-format-completions", glm53_format_following_chat_normalize_steps),
        ("coderforge", coderforge_chat_normalize_steps),
        ("davinci-dev/env-native", davinci_dev_env_native_chat_normalize_steps),
        ("glm-5.2-kernelgym-rollouts", glm_kernelgym_rollouts_chat_normalize_steps),
        ("gpt-oss-rollouts", gpt_oss_rollouts_chat_normalize_steps),
        ("massive_function_calling", massive_chat_normalize_steps),
        ("nemotron-terminal", nemotron_terminal_chat_normalize_steps),
        ("numinamath-1.5", numinamath_v1_5_chat_normalize_steps),
        ("numinamath-tir", numinamath_tir_chat_normalize_steps),
        ("openthoughts4-code-glm-5.2-n4", openthoughts4_code_chat_normalize_steps),
        ("superior-reasoning", superior_reasoning_chat_normalize_steps),
        ("swe-rebench-openhands", swe_rebench_openhands_chat_normalize_steps),
        ("swe-zero-12m", swe_zero_12m_chat_normalize_steps),
        ("synthetic-1", synthetic1_chat_normalize_steps),
        ("synthetic-misconceptions-conversations", synthetic_misconceptions_chat_normalize_steps),
        (CODEFEEDBACK_INSTRUCTION_SOURCE, codefeedback_instruction_chat_normalize_steps),
        (CSHARP_CODE_REVIEW_SOURCE, csharp_code_review_chat_normalize_steps),
        (LING_CODER_SFT_SOURCE, ling_coder_sft_chat_normalize_steps),
        (MAGICODER_OSS_INSTRUCT_SOURCE, magicoder_oss_instruct_chat_normalize_steps),
        (MAGICODER_RUST_SOURCE, magicoder_rust_chat_normalize_steps),
        (MATLAB_QUESTIONS_ANSWERS_SOURCE, matlab_questions_answers_chat_normalize_steps),
        (MCEVAL_ASM_SOURCE, mceval_asm_chat_normalize_steps),
        (MCEVAL_INSTRUCT_SOURCE, mceval_instruct_chat_normalize_steps),
        (RUST_CODER_SOURCE, rust_coder_chat_normalize_steps),
        (SONAR_DSP_INSTRUCTIONS_SOURCE, sonar_dsp_instructions_chat_normalize_steps),
        (STRANDSET_RUST_SOURCE, strandset_rust_chat_normalize_steps),
    ]
    rows.extend(
        (
            f"{GOEDEL_SOURCE_PREFIX}/{iteration}",
            lambda iteration=iteration: goedel_steps()[f"{GOEDEL_SOURCE_PREFIX}/{iteration}"],
        )
        for iteration in GOEDEL_ITERATIONS
    )
    rows.extend(
        (name, lambda source_name=name: penfever_steps()[source_name])
        for name in all_sources()
        if name.startswith("penfever-traces/") and name not in _EXCLUDED_CHAT_SOURCES
    )
    rows.extend(
        (name, lambda source_name=name: nemotron_steps()[source_name])
        for name in all_sources()
        if name.startswith("nemotron_sft/")
    )
    rows.extend(
        (name, lambda source_name=name: open_swe_traces_chat_normalize_steps(source_name))
        for name in OPEN_SWE_TRACES_PARTITIONS
    )

    v3_chains = nemotron_v3_steps()
    if set(v3_chains) != set(NEMOTRON_SFT_V3_TOKEN_COUNTS_B):
        raise ValueError("Nemotron v3 token counts must cover every registered chat partition")
    rows.extend((name, lambda source_name=name: v3_chains[source_name]) for name in v3_chains)

    token_counts = {name: source.rough_token_count_b for name, source in all_sources().items()}
    token_counts.update(NEMOTRON_SFT_V3_TOKEN_COUNTS_B)
    token_counts.update({name: size for name, (_, size) in OPEN_SWE_TRACES_PARTITIONS.items()})
    # This chat-only source has 3,341,347,579 completion tokens in its pinned
    # manifest. The rough weight excludes repeated prompts.
    token_counts["openthoughts4-code-glm-5.2-n4"] = 3.341347579
    # Initial sharding estimates; token-store preparation measures the actual mixture sizes.
    token_counts["agenttrove-glm53-compactions"] = 0.25
    token_counts["wildchat-glm53-format-completions"] = 0.01
    token_counts["synthetic-misconceptions-conversations"] = 0.002
    token_counts.update(
        {f"{GOEDEL_SOURCE_PREFIX}/{iteration}": size for iteration, size in GOEDEL_ROUGH_TOKEN_COUNTS_B.items()}
    )
    # 09-21-tokenizer count of the relay rows plus a four-bytes-per-token estimate for the Kimi traces.
    token_counts[CALIBFORGE_RELAY_SOURCE] = 0.32
    # Language-gap SFT sources. Each count is the registered receipt's measured
    # training_tokens in billions; the counts precede any later mixture policy.
    token_counts[STRANDSET_RUST_SOURCE] = 0.0706
    token_counts[LING_CODER_SFT_SOURCE] = 0.0740
    token_counts[CODEFEEDBACK_INSTRUCTION_SOURCE] = 0.0771
    token_counts[MAGICODER_OSS_INSTRUCT_SOURCE] = 0.0437
    token_counts[MAGICODER_RUST_SOURCE] = 0.0024
    token_counts[MCEVAL_INSTRUCT_SOURCE] = 0.0315
    token_counts[RUST_CODER_SOURCE] = 0.0019
    token_counts[MCEVAL_ASM_SOURCE] = 0.0011
    token_counts[CSHARP_CODE_REVIEW_SOURCE] = 0.00054
    token_counts[MATLAB_QUESTIONS_ANSWERS_SOURCE] = 0.000012
    token_counts[SONAR_DSP_INSTRUCTIONS_SOURCE] = 0.0011
    return {
        name: DatakitChatSource(
            name=name,
            chat_steps=factory(),
            rough_token_count_b=token_counts[name],
        )
        for name, factory in rows
    }
