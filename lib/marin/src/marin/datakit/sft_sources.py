# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Canonical registry of Datakit sources that retain structured conversations."""

import re
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache, cached_property
from types import MappingProxyType

from finestore.rl.curation import SourceUse, pinned_dataset_url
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
"""Where each registered source's receipt was written.

A receipt is immutable evidence, so this records the location registration used
rather than a runtime default; the registry cannot re-resolve it per cluster.
"""

_FULL_REVISION = re.compile(r"[0-9a-f]{40}")
_COMMIT_REVISION = re.compile(r"[0-9a-f]{7,40}")
"""A commit the Hub resolves, abbreviated or full.

A registration downloads the revision its source pins, and the Hub answers an
abbreviated commit exactly as it answers its full form while refusing an ambiguous
prefix instead of choosing a commit; a branch or tag would move under the pin. An
exclusion publishes its revision as evidence, so it keeps the full form and drops a
short one to the dataset root.
"""

EXCLUSION_DATASETS = frozenset({"Min-Li/marin-sft-data-audit", "ricdomolm/CalibForge-decontaminated"})
"""Datasets a conversion reads to drop the rows its owner audited out.

The Goedel and Open-SWE conversions read Min Li's audit of their pinned revision, and
the CalibForge relay reads the pinned list of CalibForge tasks that restate a
benchmark test. Each list is provenance the conversion applies to its source, so it
never identifies the source's own dataset.
"""


@cache
def registered_source_pin(registry_source: str) -> tuple[str, str]:
    """Return the Hugging Face repository and revision a registered source downloads.

    The source's own download step owns the pin, so a registration cannot state a
    revision the source no longer ingests. A source also downloads the exclusion list
    beside its data; that list is provenance, so exactly one other download remains.
    """
    pins: set[tuple[str, str]] = set()
    pending, seen = [all_sft_sources()[registry_source].chat_normalized], set()
    while pending:
        step = pending.pop()
        if id(step) in seen:
            continue
        seen.add(id(step))
        repository = step.hash_attrs.get("hf_dataset_id")
        if repository is not None and repository not in EXCLUSION_DATASETS:
            pins.add((repository, step.hash_attrs["revision"]))
        pending.extend(step.deps)
    if len(pins) != 1:
        raise ValueError(f"A registered SFT source downloads exactly one repository: {registry_source}")
    return pins.pop()


@cache
def primary_source_pin(registry_source: str) -> tuple[str, str] | None:
    """Return the repository and revision a declared source's own download reads first.

    A source's conversion step reads its source data before anything derived from
    it, so the first pinned download in dependency order is the dataset the source
    is about; the audit manifests and reference datasets a repair reads beside it
    are provenance, not the source. A source that reads no pinned dataset (its
    download is a plain URL) has no pin here.
    """
    pending = deque([all_sft_sources()[registry_source].chat_steps[0]])
    seen: set[int] = set()
    while pending:
        step = pending.popleft()
        if id(step) in seen:
            continue
        seen.add(id(step))
        repository = step.hash_attrs.get("hf_dataset_id")
        if repository is not None and repository not in EXCLUSION_DATASETS:
            return repository, step.hash_attrs["revision"]
        pending.extend(step.deps)
    return None


@dataclass(frozen=True)
class SftRegistration:
    """A completed Datakit SFT registration that admits a source variant for training.

    The registry records what the receipt does not carry: the license the pinned
    card states and the receipt's location. The training population, its token
    count and the decontamination status come from the receipt, which is checked
    against the revision the source downloads.
    """

    registry_source: str
    license: str
    receipt_uri: str

    @property
    def hf_repo(self) -> str:
        return registered_source_pin(self.registry_source)[0]

    @property
    def revision(self) -> str:
        return registered_source_pin(self.registry_source)[1]


@dataclass(frozen=True)
class ExcludedSftSource:
    """An SFT candidate the source review excluded before registration.

    The typed reason states the ruling, ``detail`` records the finding at the
    pin, and ``evidence_url`` resolves to the pinned upstream page it was made
    on, or to the dataset root when the review recorded only a short commit
    abbreviation.
    """

    name: str
    hf_repo: str
    revision: str | None
    exclusion_reason: ExclusionReason
    detail: str
    intended_use: SourceUse = SourceUse.TRAIN

    @property
    def evidence_url(self) -> str:
        return pinned_dataset_url(self.hf_repo, self.revision)


# Registered SFT sources, each with the license its pinned card states and the
# location of the registration receipt that admits it.
SFT_REGISTRATIONS: Mapping[str, SftRegistration] = MappingProxyType(
    {
        registration.registry_source: registration
        for registration in (
            SftRegistration(
                registry_source="strandset-rust",
                license="Apache-2.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}strandset-rust_682b3de7/receipt.json",
            ),
            SftRegistration(
                registry_source="ling-coder-sft-r-julia",
                license="Apache-2.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}ling-coder-sft-r-julia_d58074d8/receipt.json",
            ),
            SftRegistration(
                registry_source="codefeedback-filtered-instruction",
                license="Apache-2.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}codefeedback-filtered-instruction_091b0583/receipt.json",
            ),
            SftRegistration(
                registry_source="magicoder-oss-instruct",
                license="MIT",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}magicoder-oss-instruct_9e102b43/receipt.json",
            ),
            SftRegistration(
                registry_source="mceval-instruct",
                license="CC-BY-SA-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}mceval-instruct_db15e294/receipt.json",
            ),
            SftRegistration(
                registry_source="magicoder-oss-instruct-rust",
                license="MIT",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}magicoder-oss-instruct-rust_296a4e06/receipt.json",
            ),
            SftRegistration(
                registry_source="rust-coder",
                license="Apache-2.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}rust-coder_028a21bb/receipt.json",
            ),
            SftRegistration(
                registry_source="mceval-asm",
                license="CC-BY-SA-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}mceval-asm_ce35e19f/receipt.json",
            ),
            SftRegistration(
                registry_source="csharp-code-review",
                license="Apache-2.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}csharp-code-review_186697cb/receipt.json",
            ),
            SftRegistration(
                registry_source="sonar-dsp-instructions",
                license="MIT",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}sonar-dsp-instructions_0841b410/receipt.json",
            ),
            SftRegistration(
                registry_source="matlab-questions-answers",
                license="Apache-2.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}matlab-questions-answers_17f87f26/receipt.json",
            ),
            SftRegistration(
                registry_source="agenttrove",
                license="Apache-2.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}agenttrove_c81d0a22/receipt.json",
            ),
            SftRegistration(
                registry_source="agenttrove-glm53-compactions",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}agenttrove-glm53-compactions_c6ff1d66/receipt.json",
            ),
            SftRegistration(
                registry_source="goedel-prover-v3/iter1",
                license="CC-BY-SA-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}goedel-prover-v3/iter1_b8c3ff70/receipt.json",
            ),
            SftRegistration(
                registry_source="goedel-prover-v3/iter2",
                license="CC-BY-SA-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}goedel-prover-v3/iter2_e9590237/receipt.json",
            ),
            SftRegistration(
                registry_source="gpt-oss-rollouts",
                license="MIT",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}gpt-oss-rollouts_d954dc30/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron-terminal",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron-terminal_fbd6aceb/receipt.json",
            ),
            SftRegistration(
                registry_source="numinamath-1.5",
                license="Apache-2.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}numinamath-1.5_53733f2c/receipt.json",
            ),
            SftRegistration(
                registry_source="numinamath-tir",
                license="Apache-2.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}numinamath-tir_ea59897d/receipt.json",
            ),
            SftRegistration(
                registry_source="open_swe_traces/v1_0/openhands/minimax_m25/swe_rebench_v2",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}open_swe_traces/v1_0/openhands/minimax_m25/swe_rebench_v2_9a7b3552/receipt.json",
            ),
            SftRegistration(
                registry_source="open_swe_traces/v1_0/openhands/qwen35_122b/swe_rebench_v2",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}open_swe_traces/v1_0/openhands/qwen35_122b/swe_rebench_v2_a3640d35/receipt.json",
            ),
            SftRegistration(
                registry_source="open_swe_traces/v1_0/sweagent/minimax_m25/swe_rebench_v2",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}open_swe_traces/v1_0/sweagent/minimax_m25/swe_rebench_v2_968664af/receipt.json",
            ),
            SftRegistration(
                registry_source="open_swe_traces/v1_0/sweagent/qwen35_122b/swe_rebench_v2",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}open_swe_traces/v1_0/sweagent/qwen35_122b/swe_rebench_v2_dcf9a1ff/receipt.json",
            ),
            SftRegistration(
                registry_source="open_swe_traces/v1_1/minisweagent/qwen36_27b/scale_swe",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}open_swe_traces/v1_1/minisweagent/qwen36_27b/scale_swe_09668447/receipt.json",
            ),
            SftRegistration(
                registry_source="open_swe_traces/v1_1/minisweagent/qwen36_27b/swe_rebench_v2",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}open_swe_traces/v1_1/minisweagent/qwen36_27b/swe_rebench_v2_c6d1d371/receipt.json",
            ),
            SftRegistration(
                registry_source="open_swe_traces/v1_1/openhands/deepseek_v4_flash/scale_swe",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}open_swe_traces/v1_1/openhands/deepseek_v4_flash/scale_swe_393e893a/receipt.json",
            ),
            SftRegistration(
                registry_source="open_swe_traces/v1_1/openhands/qwen36_27b/scale_swe",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}open_swe_traces/v1_1/openhands/qwen36_27b/scale_swe_0e2527fb/receipt.json",
            ),
            SftRegistration(
                registry_source="open_swe_traces/v1_1/openhands/qwen36_27b/swe_rebench_v2",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}open_swe_traces/v1_1/openhands/qwen36_27b/swe_rebench_v2_e14a16d0/receipt.json",
            ),
            SftRegistration(
                registry_source="open_swe_traces/v1_1/sweagent/qwen36_27b/scale_swe",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}open_swe_traces/v1_1/sweagent/qwen36_27b/scale_swe_5e988c84/receipt.json",
            ),
            SftRegistration(
                registry_source="open_swe_traces/v1_1/sweagent/qwen36_27b/swe_rebench_v2",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}open_swe_traces/v1_1/sweagent/qwen36_27b/swe_rebench_v2_f53888d7/receipt.json",
            ),
            SftRegistration(
                registry_source="open_swe_traces/v1_2/minisweagent/qwen38_27b/scale_swe",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}open_swe_traces/v1_2/minisweagent/qwen38_27b/scale_swe_785bc1a0/receipt.json",
            ),
            SftRegistration(
                registry_source="open_swe_traces/v1_2/minisweagent/qwen38_27b/swe_rebench_v2",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}open_swe_traces/v1_2/minisweagent/qwen38_27b/swe_rebench_v2_fd3f3095/receipt.json",
            ),
            SftRegistration(
                registry_source="openthoughts4-code-glm-5.2-n4",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}openthoughts4-code-glm-5.2-n4_b0e392bd/receipt.json",
            ),
            SftRegistration(
                registry_source="superior-reasoning",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}superior-reasoning_40feaa12/receipt.json",
            ),
            SftRegistration(
                registry_source="swe-rebench-openhands",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}swe-rebench-openhands_6090f989/receipt.json",
            ),
            SftRegistration(
                registry_source="swe-zero-12m",
                license="Apache-2.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}swe-zero-12m_b1c2cff1/receipt.json",
            ),
            SftRegistration(
                registry_source="synthetic-1",
                license="Apache-2.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}synthetic-1_3275666e/receipt.json",
            ),
            # Its pinned card states `license: other` with `license_name: openmdw` and ships the
            # canonical OpenMDW 1.1 LICENSE (sha256 2ab44b68…), so it declares the license the card
            # names instead of a card id that carries no terms.
            SftRegistration(
                registry_source="synthetic-misconceptions-conversations",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}synthetic-misconceptions-conversations_5489dd80/receipt.json",
            ),
            SftRegistration(
                registry_source="wildchat-glm53-format-completions",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}wildchat-glm53-format-completions_b4c53534/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/agentic_v1/interactive_agent",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/agentic_v1/interactive_agent_7ecf410b/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/agentic_v1/tool_calling",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/agentic_v1/tool_calling_54594da2/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/agentic_v2/interactive_agent",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/agentic_v2/interactive_agent_47885f53/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/agentic_v2/search",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/agentic_v2/search_2eb0f3b0/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/agentic_v2/tool_calling",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/agentic_v2/tool_calling_42ea65fc/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/competitive_programming_v2/competitive_coding_cpp",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/competitive_programming_v2/competitive_coding_cpp_8ecf5e0c/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/competitive_programming_v2/competitive_coding_python",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/competitive_programming_v2/competitive_coding_python_44b1c704/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/competitive_programming_v2/exercism",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/competitive_programming_v2/exercism_588df68b/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/competitive_programming_v2/text_to_sql",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/competitive_programming_v2/text_to_sql_78c88aa7/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/cuda_v1/train",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/cuda_v1/train_91a25691/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/finance_v1/train",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/finance_v1/train_02901012/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/instruction_following_chat_v2/reasoning_off",
                license="ODC-BY",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/instruction_following_chat_v2/reasoning_off_48eb9225/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/instruction_following_chat_v2/reasoning_on",
                license="ODC-BY",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/instruction_following_chat_v2/reasoning_on_ebb16091/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/instruction_following_chat_v3/chat",
                license="ODC-BY",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/instruction_following_chat_v3/chat_c70043e6/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/instruction_following_chat_v3/instruction_following",
                license="ODC-BY",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/instruction_following_chat_v3/instruction_following_036e023f/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/math_proofs_v1/lean",
                license="CC-BY-SA-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/math_proofs_v1/lean_ae52a329/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/math_proofs_v2/train",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/math_proofs_v2/train_7dc8738c/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/math_v2/high",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/math_v2/high_fa6508e0/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/math_v2/low",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/math_v2/low_088d643f/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/math_v2/medium",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/math_v2/medium_b151d059/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/math_v4/train",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/math_v4/train_d5ac44cb/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v1/code_de",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v1/code_de_8ca54966/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v1/code_es",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v1/code_es_05dff6e3/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v1/code_fr",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v1/code_fr_f10fb1c1/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v1/code_it",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v1/code_it_b8db3cd8/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v1/code_ja",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v1/code_ja_31896d47/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v1/code_zh",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v1/code_zh_f8fbb4fb/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v1/math_de",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v1/math_de_acf444e4/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v1/math_es",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v1/math_es_486d93d1/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v1/math_fr",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v1/math_fr_ea69fe3e/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v1/math_it",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v1/math_it_2cc2ca0b/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v1/math_ja",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v1/math_ja_c05baf35/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v1/math_zh",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v1/math_zh_4a6b255a/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v1/stem_de",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v1/stem_de_ed8ba291/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v1/stem_es",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v1/stem_es_ffd6f12f/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v1/stem_fr",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v1/stem_fr_f562c5c0/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v1/stem_it",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v1/stem_it_993bd22e/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v1/stem_ja",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v1/stem_ja_074affe3/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v1/stem_zh",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v1/stem_zh_db5cdbe3/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v2/code_hi",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v2/code_hi_63d277a3/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v2/code_ja",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v2/code_ja_909b352c/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v2/code_ko",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v2/code_ko_f95e342e/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v2/code_pt",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v2/code_pt_6f0fd61a/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v2/math_hi",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v2/math_hi_6101acff/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v2/math_ja",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v2/math_ja_0e06b83d/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v2/math_ko",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v2/math_ko_bd1568d0/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v2/math_pt",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v2/math_pt_14387e80/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v2/stem_hi",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v2/stem_hi_3119a571/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v2/stem_ja",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v2/stem_ja_b2a26945/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v2/stem_ko",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v2/stem_ko_12cfce5d/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/multilingual_v2/stem_pt",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/multilingual_v2/stem_pt_bc7c32b5/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/opencode_v1/agent_skills",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/opencode_v1/agent_skills_02009bb4/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/opencode_v1/agent_skills_question_tool",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/opencode_v1/agent_skills_question_tool_758f5c19/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/opencode_v1/bash_only_tool",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/opencode_v1/bash_only_tool_540d181f/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/opencode_v1/bash_only_tool_skills",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/opencode_v1/bash_only_tool_skills_ee024d2b/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/opencode_v1/general",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/opencode_v1/general_33f6b40c/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/opencode_v1/question_tool",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/opencode_v1/question_tool_3260c4c4/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/safety_v1/train",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/safety_v1/train_8b831df1/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/safety_v2/train",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/safety_v2/train_d7f2df6c/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/science_v2/rqa",
                license="CC-BY-SA-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/science_v2/rqa_89dcfec3/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/science_v2/so",
                license="CC-BY-SA-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/science_v2/so_5e6d5635/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/science_v2/syn_mcq",
                license="CC-BY-SA-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/science_v2/syn_mcq_bb9b6ce4/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/science_v2/vendor",
                license="CC-BY-SA-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/science_v2/vendor_a9ccec9d/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/swe_v1/r2e_gym",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/swe_v1/r2e_gym_802fec23/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/swe_v2/agentless",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/swe_v2/agentless_eae37c07/receipt.json",
            ),
            SftRegistration(
                registry_source="nemotron_sft_v3/swe_v2/openhands_swe",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/swe_v2/openhands_swe_26fd5dbd/receipt.json",
            ),
            # 66 declarations
            SftRegistration(
                registry_source="nemotron_sft_v3/math_v3/train",
                license="CC-BY-4.0",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}nemotron_sft_v3/math_v3/train_7d54887e/receipt.json",
            ),
            # 1 declarations
            SftRegistration(
                registry_source="penfever-traces/glm52-terminus2/exp_rpt_crosscodeeval-csharp-v4",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/glm52-terminus2/exp_rpt_crosscodeeval-csharp-v4_a1adb4ba/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/glm52-terminus2/exp_rpt_curriculum-easy",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/glm52-terminus2/exp_rpt_curriculum-easy_b6f8d302/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/glm52-terminus2/exp_rpt_curriculum-medium",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/glm52-terminus2/exp_rpt_curriculum-medium_971c93f9/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/glm52-terminus2/exp_rpt_e2egit-large",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/glm52-terminus2/exp_rpt_e2egit-large_64c3d751/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/glm52-terminus2/exp_rpt_e2egit-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/glm52-terminus2/exp_rpt_e2egit-v2_af48e222/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/glm52-terminus2/exp_rpt_nemotron-cpp-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/glm52-terminus2/exp_rpt_nemotron-cpp-v2_b4853650/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/glm52-terminus2/exp_rpt_stack-pytest-large-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/glm52-terminus2/exp_rpt_stack-pytest-large-v2_392b1c06/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/glm52-terminus2/exp_rpt_stack-pytest-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/glm52-terminus2/exp_rpt_stack-pytest-v2_7d838e51/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/glm52-terminus2/exp_rpt_unitsyn-python-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/glm52-terminus2/exp_rpt_unitsyn-python-v3_932ce489/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/glm52-terminus2/nemotron-gym-agent-calendar",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/glm52-terminus2/nemotron-gym-agent-calendar_26f09da6/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/glm52-terminus2/nemotron-gym-instruction-following-structured",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/glm52-terminus2/nemotron-gym-instruction-following-structured_49a00d90/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/glm52-terminus2/nemotron-gym-knowledge-web-search-mcqa",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/glm52-terminus2/nemotron-gym-knowledge-web-search-mcqa_ed1cb581/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/glm52-terminus2/nl2bash-tasks-cleaned-oracle",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/glm52-terminus2/nl2bash-tasks-cleaned-oracle_bc20543c/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/code-contests-noblock",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/code-contests-noblock_e7d17f44/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rle_minimal_instructions-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rle_minimal_instructions-v3_6ef884ee/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_codenet-python-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_codenet-python-v2_ef92029c/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_crosscodeeval-csharp-v4",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_crosscodeeval-csharp-v4_eb4a166d/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_curriculum-easy",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_curriculum-easy_fc7bb612/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_curriculum-medium",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_curriculum-medium_155d5ab7/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_e2egit-large",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_e2egit-large_e35b133f/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_e2egit-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_e2egit-v2_5028eb96/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_ghactions-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_ghactions-v3_8ab4c770/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_methods2test-large-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_methods2test-large-v2_30503cf7/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_methods2test-large-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_methods2test-large-v3_ee8eac7d/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_nemotron-cpp",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_nemotron-cpp_ad5fbb21/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_nemotron-junit",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_nemotron-junit_75b08a12/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_pr",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_pr_a8d59c0c/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_pymethods2test-large",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_pymethods2test-large_e32a41ff/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_pymethods2test-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_pymethods2test-v3_8e681940/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_stack-bash-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_stack-bash-v3_d584ca67/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_stack-junit-v6",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_stack-junit-v6_935de2ed/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_stack-pytest-large",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_stack-pytest-large_e8e0fab6/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_stack-pytest-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_stack-pytest-v2_994f76a0/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_unitsyn-python-large",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_unitsyn-python-large_ca078095/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/exp_rpt_unitsyn-python-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/exp_rpt_unitsyn-python-v3_01f63545/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/inferredbugs-sandboxes-verifier",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/inferredbugs-sandboxes-verifier_aa50fbe2/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/llm-verifier-freelancer",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/llm-verifier-freelancer_01fd4870/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/mix_h10_reward_binary-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/mix_h10_reward_binary-v2_847f138f/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/mix_h10_reward_proportional-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/mix_h10_reward_proportional-v2_b3137d73/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/mix_h10_reward_staged-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/mix_h10_reward_staged-v2_3dca53f3/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/mix_h11_single_skill_only-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/mix_h11_single_skill_only-v2_3a9cade1/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/mix_h1_struggle_zone-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/mix_h1_struggle_zone-v2_276ffd04/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/mix_h2_language_balanced-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/mix_h2_language_balanced-v2_ac3e4d56/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/mix_h2_language_proportional",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/mix_h2_language_proportional_c0db3482/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/mix_h4_binary_easy",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/mix_h4_binary_easy_07e414a0/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/mix_h8_original_tests-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/mix_h8_original_tests-v2_7a607c38/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/nemotron-code-oracle-filtered",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/nemotron-code-oracle-filtered_284f4f09/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/nemotron-gym-agent-calendar",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/nemotron-gym-agent-calendar_a4a91ab9/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/nemotron-gym-agent-workplace-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/nemotron-gym-agent-workplace-v2_e602ba45/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/nemotron-gym-competitive-coding",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/nemotron-gym-competitive-coding_992dc734/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/nemotron-gym-identity-following-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/nemotron-gym-identity-following-v2_f1a4ed09/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/nemotron-gym-instruction-following-calendar",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/nemotron-gym-instruction-following-calendar_6d403e7f/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/nemotron-gym-instruction-following-structured",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/nemotron-gym-instruction-following-structured_b6c4e42e/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/nemotron-gym-knowledge-web-search-mcqa",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/nemotron-gym-knowledge-web-search-mcqa_c1eb4b6e/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/nemotron-gym-math-advanced-calculations-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/nemotron-gym-math-advanced-calculations-v3_65a2fc15/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/nl2bash-tasks-cleaned-oracle",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/nl2bash-tasks-cleaned-oracle_8e61bfa0/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/selfinstruct-naive-sandboxes-2-verified",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/selfinstruct-naive-sandboxes-2-verified_ac9f97a5/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/minimax-m27-131k/swegym-tasks-patched-validated-v5",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/minimax-m27-131k/swegym-tasks-patched-validated-v5_e29c4858/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/code-contests-noblock",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/code-contests-noblock_86fe585f/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rle_adversarial",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rle_adversarial_06ed0304/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_crosscodeeval-csharp-v4",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_crosscodeeval-csharp-v4_3f48072b/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_crosscodeeval-java",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_crosscodeeval-java_75422c67/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_curriculum-easy",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_curriculum-easy_0c232b73/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_curriculum-hard",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_curriculum-hard_4506452b/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_curriculum-medium",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_curriculum-medium_59db320f/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_e2egit-large",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_e2egit-large_e4ce0d9c/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_e2egit-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_e2egit-v2_646923c1/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_ghactions-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_ghactions-v3_b1a6a9d5/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_issue",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_issue_0a5eebcd/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_nemotron-cpp-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_nemotron-cpp-v2_ea7ae4ed/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_nemotron-junit",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_nemotron-junit_39e3be00/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_pr",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_pr_7bc56cb7/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_pymethods2test-large",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_pymethods2test-large_4eb8c24a/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_pymethods2test-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_pymethods2test-v3_59456c2a/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_stack-junit-v6",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_stack-junit-v6_dcdd92db/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_stack-pytest-large",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_stack-pytest-large_f871200d/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_stack-pytest-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_stack-pytest-v2_eeede579/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_unitsyn-python-large",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_unitsyn-python-large_7fab2ad4/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/exp_rpt_unitsyn-python-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/exp_rpt_unitsyn-python-v3_1e9c4586/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/inferredbugs-sandboxes-verifier",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/inferredbugs-sandboxes-verifier_d3e2ebc2/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/llm-verifier-freelancer",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/llm-verifier-freelancer_b376e361/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/mix_h4_binary_easy",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/mix_h4_binary_easy_40d31384/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/nemotron-code-oracle-filtered",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/nemotron-code-oracle-filtered_905c6538/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/nemotron-gym-agent-calendar",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/nemotron-gym-agent-calendar_dc9d9f79/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/nemotron-gym-identity-following-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/nemotron-gym-identity-following-v2_b3778545/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/nemotron-gym-instruction-following-structured",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/nemotron-gym-instruction-following-structured_604489ad/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/nemotron-gym-knowledge-web-search-mcqa",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/nemotron-gym-knowledge-web-search-mcqa_dacef87f/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/nemotron-gym-math-advanced-calculations-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/nemotron-gym-math-advanced-calculations-v3_4ad83315/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-131k-opencode/nl2bash-tasks-cleaned-oracle",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-131k-opencode/nl2bash-tasks-cleaned-oracle_92abf3ea/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/code-contests-noblock",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/code-contests-noblock_1cd666de/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rle_minimal_instructions-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rle_minimal_instructions-v3_c32ba6a3/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_codenet-python-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_codenet-python-v2_0079814c/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_crosscodeeval-csharp-v4",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_crosscodeeval-csharp-v4_dc7192eb/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_curriculum-easy",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_curriculum-easy_4da711fb/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_curriculum-medium",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_curriculum-medium_2fbe0f92/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_e2egit-large",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_e2egit-large_9ed80c72/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_e2egit-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_e2egit-v2_7b1fcf88/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_ghactions-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_ghactions-v3_2f105e5d/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_methods2test-large-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_methods2test-large-v2_6f5e162b/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_methods2test-large-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_methods2test-large-v3_3408d72a/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_nemotron-junit",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_nemotron-junit_84b2c3d4/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_pr",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_pr_c440aa64/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_pymethods2test-large",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_pymethods2test-large_592365af/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_pymethods2test-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_pymethods2test-v3_66db10c0/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_stack-bash-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_stack-bash-v3_39b540b2/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_stack-junit-v6",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_stack-junit-v6_11f10f2c/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_stack-pytest-large",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_stack-pytest-large_d337c79f/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_stack-pytest-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_stack-pytest-v2_6df61d9f/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_unitsyn-python-large",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_unitsyn-python-large_fba08a3b/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/exp_rpt_unitsyn-python-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/exp_rpt_unitsyn-python-v3_7be8db82/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/inferredbugs-sandboxes-verifier",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/inferredbugs-sandboxes-verifier_b5ee7bb6/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/mix_h10_reward_binary-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/mix_h10_reward_binary-v2_c7335c39/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/mix_h10_reward_proportional-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/mix_h10_reward_proportional-v2_a0102716/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/mix_h10_reward_staged-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/mix_h10_reward_staged-v2_f79d5e26/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/mix_h11_single_skill_only-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/mix_h11_single_skill_only-v2_4ede3296/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/mix_h1_struggle_zone-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/mix_h1_struggle_zone-v2_eea47cd3/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/mix_h2_language_balanced-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/mix_h2_language_balanced-v2_fdeae832/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/mix_h2_language_proportional",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/mix_h2_language_proportional_3f3d5834/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/mix_h4_binary_easy",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/mix_h4_binary_easy_f8b139ef/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/mix_h8_original_tests-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/mix_h8_original_tests-v2_d15c93ed/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/nemotron-code-oracle-filtered",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/nemotron-code-oracle-filtered_99a048ca/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/nemotron-gym-agent-calendar",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/nemotron-gym-agent-calendar_de809dd1/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/nemotron-gym-agent-workplace-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/nemotron-gym-agent-workplace-v2_0b26425c/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/nemotron-gym-identity-following-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/nemotron-gym-identity-following-v2_afa9c4a8/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/nemotron-gym-instruction-following-calendar",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/nemotron-gym-instruction-following-calendar_b1063e69/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/nemotron-gym-instruction-following-structured",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/nemotron-gym-instruction-following-structured_a0b8e295/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/nemotron-gym-instruction-following-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/nemotron-gym-instruction-following-v2_6a445654/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/nemotron-gym-knowledge-mcqa",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/nemotron-gym-knowledge-mcqa_a4e59531/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/nemotron-gym-knowledge-openqa-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/nemotron-gym-knowledge-openqa-v2_6a1e9cdb/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/nemotron-gym-knowledge-web-search-mcqa",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/nemotron-gym-knowledge-web-search-mcqa_ca750ceb/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/nemotron-gym-math-advanced-calculations-v3",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/nemotron-gym-math-advanced-calculations-v3_7afd6387/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/nemotron-gym-safety-v2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/nemotron-gym-safety-v2_367aa910/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/nemotron-math-oracle-filtered",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/nemotron-math-oracle-filtered_a341cfa2/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/nl2bash-tasks-cleaned-oracle",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/nl2bash-tasks-cleaned-oracle_c1c7e12d/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/selfinstruct-naive-sandboxes-2-verified",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/selfinstruct-naive-sandboxes-2-verified_92af9cb0/receipt.json",
            ),
            SftRegistration(
                registry_source="penfever-traces/qwen35-122b-32k/swesmith-oracle-filtered",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}penfever-traces/qwen35-122b-32k/swesmith-oracle-filtered_73dc8900/receipt.json",
            ),
            # 128 declarations
            # Its hosting org's card declares no license and cannot be edited with this project's
            # token (the Hub answers 403), so the `openmdw-1.1` grant is recorded in the registry and
            # in atlas-rulings/first-party-openmdw-20261219.md and the source registers under it.
            SftRegistration(
                registry_source="calibforge-relay/terminus2",
                license="openmdw-1.1",
                receipt_uri=f"{SFT_RECEIPT_PREFIX}calibforge-relay/terminus2_a0bc7cc4/receipt.json",
            ),
        )
    }
)

# SFT candidates the source review rejected before registration. A candidate's
# ``revision`` stays None when the review recorded only a short commit
# abbreviation, rather than publishing a pin the review never established.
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
            ),
            ExcludedSftSource(
                name="MCES10-Software/SwiftUI-Code-Examples",
                hf_repo="MCES10-Software/SwiftUI-Code-Examples",
                revision="cc488ff86ded229b4b30c9dc9b8073949818aa70",
                exclusion_reason=ExclusionReason.PAYLOAD_FORMAT_UNSUPPORTED,
                detail="The payload is CSV only.",
            ),
            ExcludedSftSource(
                name="gauravsirola/sas_to_python_base_dataset",
                hf_repo="gauravsirola/sas_to_python_base_dataset",
                revision="17a132d9ae2cd907e300b75d0278903fd911c19c",
                exclusion_reason=ExclusionReason.PAYLOAD_FORMAT_UNSUPPORTED,
                detail="The payload is a 30-row CSV.",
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
            ),
        )
    }
)


SFT_TEACHER_MODELS: Mapping[str, tuple[str, ...]] = MappingProxyType({})
"""The generating models recorded for each SFT source, by registry source.

A source whose rows are model output inherits its teachers' output terms, and a teacher
whose license is unclear or non-permissive excludes the source at the dataset level. A
source with no record here declares no teacher, so the license review publishes that gap
instead of inferring one; the entry names the generating models whose licenses the
model-license registry answers for. No model-license registry is merged into this tree yet
(marin-community/marin#13949), so no teacher is recorded here: recording one would publish
an unresolved verdict rather than a licence.
"""

# First-party exports whose own card establishes no licence yet. A Marin, Open Athena or
# marin-community export is ours to license, so a missing card or missing LICENSE file is a
# repair item that keeps the source Pending, never an exclusion (settled ruling,
# atlas-rulings/first-party-openmdw-20261219.md). The value states the repair the card needs.
FIRST_PARTY_SFT_REPAIRS: Mapping[str, str] = MappingProxyType(
    {
        # The 140 `penfever-traces/*` exports and `glm-5.2-kernelgym-rollouts` carried this repair
        # until their pins moved onto the repaired cards: every moved head declares
        # `openmdw-1.1` and ships the canonical LICENSE, so they no longer wait on one.
        "calibforge-relay/": (
            "A first-party trace export: our own student worked our CalibForge tasks and the teacher is an "
            "Apache-2.0 open-weight model, so hosting the traces in the `laion` org does not change their "
            "provenance. Its pinned card declares no license, and the hosting org's card cannot be edited with "
            "this project's write token (the Hub answers 403), so the `openmdw-1.1` grant is recorded here and in "
            "atlas-rulings/first-party-openmdw-20261219.md instead of on the card, and the source registers for "
            "training under it."
        ),
    }
)


def first_party_sft_repair(registry_source: str) -> str | None:
    """The card repair a first-party SFT export waits on, when the registry source is one."""
    for prefix, repair in FIRST_PARTY_SFT_REPAIRS.items():
        if registry_source == prefix.rstrip("/") or registry_source.startswith(
            prefix if prefix.endswith("/") else f"{prefix}/"
        ):
            return repair
    return None


# Third-party sources whose rows carry attributable per-item upstream terms. The 11/27
# per-item rule repairs them the way the OpenSWE ruling does: keep the items whose own
# license is accepted and drop the rest, and exclude the source only when no item can be
# attributed (atlas-rulings/davinci-dev-mixed-per-item-20261229.md). The value states the
# attribution check the source waits on.
PER_ITEM_LICENSE_REPAIRS: Mapping[str, str] = MappingProxyType(
    {
        "davinci-dev/env-native": (
            "A third-party source whose card declares `mixed-permissive-and-cc-by-4.0` with no per-task "
            "license, so it waits on the per-item attribution repair: the in-region check keeps the rows whose "
            "own upstream repository or item license is on the accepted list and drops the rest, and the source "
            "is excluded only if no item can be attributed."
        ),
    }
)


def per_item_license_repair(registry_source: str) -> str | None:
    """The per-item attribution repair a mixed-license SFT source waits on, when it waits on one."""
    return PER_ITEM_LICENSE_REPAIRS.get(registry_source)


# Sources whose own pinned card states terms that cannot admit them, with the repository the
# card was read from. Clearing evidence is a republished card that names an accepted licence
# (and, for a trace, a model-license record for its teacher).
UNLICENSED_SFT_SOURCES: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "nemotron_sft/sft_code": (
            "nvidia/Nemotron-Pretraining-SFT-v1",
            "The pinned card declares `license: other` under a gated NVIDIA Data Agreement for Model Training, "
            "which names no accepted licence for the data.",
        ),
        "nemotron_sft/sft_general": (
            "nvidia/Nemotron-Pretraining-SFT-v1",
            "The pinned card declares `license: other` under a gated NVIDIA Data Agreement for Model Training, "
            "which names no accepted licence for the data.",
        ),
        "nemotron_sft/sft_math": (
            "nvidia/Nemotron-Pretraining-SFT-v1",
            "The pinned card declares `license: other` under a gated NVIDIA Data Agreement for Model Training, "
            "which names no accepted licence for the data.",
        ),
        "nemotron_sft_v3/arc_agi_v1/large_no_reasoning_no_tools": (
            "nvidia/Nemotron-SFT-ARC-AGI-v1",
            "The pinned card declares `license: other` with `license_name: pending-legal-review`, so the "
            "publisher has not cleared rights in the data yet.",
        ),
        "nemotron_sft_v3/arc_agi_v1/large_reasoning_and_tools": (
            "nvidia/Nemotron-SFT-ARC-AGI-v1",
            "The pinned card declares `license: other` with `license_name: pending-legal-review`, so the "
            "publisher has not cleared rights in the data yet.",
        ),
        "nemotron_sft_v3/arc_agi_v1/large_reasoning_no_tools": (
            "nvidia/Nemotron-SFT-ARC-AGI-v1",
            "The pinned card declares `license: other` with `license_name: pending-legal-review`, so the "
            "publisher has not cleared rights in the data yet.",
        ),
        "nemotron_sft_v3/arc_agi_v1/large_tools_no_reasoning": (
            "nvidia/Nemotron-SFT-ARC-AGI-v1",
            "The pinned card declares `license: other` with `license_name: pending-legal-review`, so the "
            "publisher has not cleared rights in the data yet.",
        ),
        "nemotron_sft_v3/arc_agi_v1/small_no_reasoning_no_tools": (
            "nvidia/Nemotron-SFT-ARC-AGI-v1",
            "The pinned card declares `license: other` with `license_name: pending-legal-review`, so the "
            "publisher has not cleared rights in the data yet.",
        ),
        "nemotron_sft_v3/arc_agi_v1/small_reasoning_and_tools": (
            "nvidia/Nemotron-SFT-ARC-AGI-v1",
            "The pinned card declares `license: other` with `license_name: pending-legal-review`, so the "
            "publisher has not cleared rights in the data yet.",
        ),
        "nemotron_sft_v3/arc_agi_v1/small_reasoning_no_tools": (
            "nvidia/Nemotron-SFT-ARC-AGI-v1",
            "The pinned card declares `license: other` with `license_name: pending-legal-review`, so the "
            "publisher has not cleared rights in the data yet.",
        ),
        "nemotron_sft_v3/arc_agi_v1/small_tools_no_reasoning": (
            "nvidia/Nemotron-SFT-ARC-AGI-v1",
            "The pinned card declares `license: other` with `license_name: pending-legal-review`, so the "
            "publisher has not cleared rights in the data yet.",
        ),
        "coderforge": (
            "togethercomputer/CoderForge-Preview",
            "The pinned card states no dataset licence: its rows carry a per-row `license` column, which is not a "
            "dataset-level grant.",
        ),
    }
)


@cache
def all_sft_registrations() -> dict[str, SftRegistration]:
    """Return registered SFT sources keyed by registry source, checking their declarations."""
    sources = all_sft_sources()
    for name, registration in SFT_REGISTRATIONS.items():
        if name not in sources:
            raise ValueError(f"SFT registration names an unregistered source: {name}")
        if registration.registry_source != name:
            raise ValueError(f"SFT registration key differs from its source: {name}")
        if _COMMIT_REVISION.fullmatch(registration.revision) is None:
            raise ValueError(f"SFT registration requires a commit revision, not a moving ref: {name}")
        if not registration.receipt_uri.startswith(SFT_RECEIPT_PREFIX):
            raise ValueError(f"SFT registration receipt is outside the registry prefix: {name}")
    return dict(SFT_REGISTRATIONS)


@cache
def _unlicensed_sft_exclusions() -> dict[str, ExcludedSftSource]:
    """The declared SFT sources whose own pinned card establishes no permissive dataset license.

    A source is excluded at the dataset level when its own pinned card states no
    accepted license. The finding is quoted from the pin, and the evidence link is
    that pin's own page. Only a third-party source reaches this path: a first-party
    export whose card is missing its license is a repair item, and a mixed-license
    source waits for its per-item attribution check; both stay Pending.
    """
    exclusions: dict[str, ExcludedSftSource] = {}
    for name in all_sft_sources():
        if name in SFT_EXCLUSIONS:
            continue
        stated = UNLICENSED_SFT_SOURCES.get(name)
        if stated is None:
            continue
        pending_repair = first_party_sft_repair(name) or per_item_license_repair(name)
        if pending_repair is not None:
            raise ValueError(f"A repaired SFT source is never excluded before its repair: {name}")
        repository, detail = stated
        pin = primary_source_pin(name)
        revision = pin[1] if pin is not None and pin[0] == repository else None
        exclusions[name] = ExcludedSftSource(
            name=name,
            hf_repo=repository,
            revision=revision if revision is not None and _FULL_REVISION.fullmatch(revision) else None,
            exclusion_reason=ExclusionReason.LICENSE_NOT_ESTABLISHED,
            detail=detail,
        )
    return exclusions


@cache
def excluded_sft_sources() -> dict[str, ExcludedSftSource]:
    """Return excluded SFT candidates keyed by name, checking their evidence."""
    admitted = {registration.hf_repo for registration in all_sft_registrations().values()}
    exclusions = {**SFT_EXCLUSIONS, **_unlicensed_sft_exclusions()}
    for name, excluded in exclusions.items():
        if excluded.name != name:
            raise ValueError(f"Excluded SFT source key differs from its name: {name}")
        if excluded.hf_repo in admitted:
            raise ValueError(f"Excluded SFT candidate is registered for training: {name}")
        if first_party_sft_repair(name) is not None:
            raise ValueError(f"A first-party SFT export is repaired, never excluded: {name}")
        if per_item_license_repair(name) is not None:
            raise ValueError(f"A mixed-license SFT source is repaired before it is excluded: {name}")
        if excluded.exclusion_reason not in REASON_EXPLANATIONS:
            raise ValueError(f"Excluded SFT source carries an unexplained reason: {name}")
        if excluded.revision is not None and _FULL_REVISION.fullmatch(excluded.revision) is None:
            raise ValueError(f"Excluded SFT source pins a partial revision: {name}")
    return exclusions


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
