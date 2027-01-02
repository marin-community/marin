# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The task catalog: training and evaluation dataset declarations, keyed by name."""

from experiments.evaluation.catalog import evaluation_benchmarks
from experiments.post_training.task_curation.datasets import (
    acecode_89k,
    agent_world_model,
    big_math,
    binprey_x86_vectors,
    bixbench_instruction_following_fixes,
    campaign_releases,
    compact_bench,
    crosscode_python,
    decompile_eval,
    deepcoder_preview,
    deepmath,
    deprecated_p0,
    dolci_precise_if,
    evalchemy_served,
    facet_terminal,
    fineenvs_harbor,
    fineenvs_repo2rlenv,
    fineenvs_smoldata,
    fineenvs_tasksmith,
    fineproofs_rl,
    fweindel,
    harbor_cohorts,
    ifbench,
    judged_sources,
    leetcode_dataset,
    lego_review,
    litecoder,
    litmus_v03,
    mcp_atlas_easy,
    mmcircuiteval,
    nemo_mcqa,
    nemo_structured,
    nemo_tool_calls,
    nemotron_math_proofs,
    nemotron_terminal,
    officerl_500,
    openenv,
    openresearcher_retained,
    pascal_dialects,
    pdbthink_rl,
    physics_eval,
    procedural_pile,
    retroenv_curated,
    rtl_single_rl_pool,
    rustevo2,
    sciencecua,
    seed155_bioreason,
    seed155_c1,
    seed155_c2_license_excluded,
    seed155_dataworld,
    seed155_diagrams,
    seed155_envcommons,
    seed155_lean_math,
    seed155_license_excluded,
    seed155_ready_pins,
    seed155_tools,
    seed155_vision,
    silicon_gym,
    six_gym_pg,
    six_gym_sqlite,
    spreadsheet_rl,
    sqale2,
    structeval,
    structure_closure,
    swe_polybench,
    swebench_live_cpp,
    swebench_live_multilang,
    taskforge,
    tasktrove_qa_releases,
    termgrade,
    terminal_lego,
    terminal_p1,
    terminalhorizon,
    terminalworld,
    terminus_pivot,
    terminus_pivot_v2,
    thoughtcrime,
    tmax_harbor,
    ultracyber,
    ultradata_rl_2609,
    unconverted,
    workplace,
)
from experiments.post_training.task_curation.datasets.arc import arc
from experiments.post_training.task_curation.datasets.cascade import tasks as cascade
from experiments.post_training.task_curation.datasets.chip_sim.analoggym_amp_ldo import tasks as analoggym_amp_ldo
from experiments.post_training.task_curation.datasets.chip_sim.circuit_training import tasks as circuit_training
from experiments.post_training.task_curation.datasets.chip_sim.epfl_combinational import tasks as epfl_combinational
from experiments.post_training.task_curation.datasets.chip_sim.ibex_sva import tasks as ibex_sva
from experiments.post_training.task_curation.datasets.chip_sim.mujoco_control import tasks as mujoco_control
from experiments.post_training.task_curation.datasets.chip_sim.openabc_d import tasks as openabc_d
from experiments.post_training.task_curation.datasets.chip_sim.openmm_md import tasks as openmm_md
from experiments.post_training.task_curation.datasets.chip_sim.orfs_ibex_sky130 import tasks as orfs_ibex_sky130
from experiments.post_training.task_curation.datasets.chip_sim.pennylane_demos import tasks as pennylane_demos
from experiments.post_training.task_curation.datasets.chip_sim.pyscf_chemistry import tasks as pyscf_chemistry
from experiments.post_training.task_curation.datasets.chip_sim.qiskit_textbook import tasks as qiskit_textbook
from experiments.post_training.task_curation.datasets.chip_sim.riscv_formal import tasks as riscv_formal
from experiments.post_training.task_curation.datasets.finedna import genomeqa
from experiments.post_training.task_curation.datasets.lang_gap import multilingual as lang_gap_multilingual
from experiments.post_training.task_curation.datasets.lc_ordinality import sources as lc_ordinality
from experiments.post_training.task_curation.datasets.lean import formalverse as lean_formalverse
from experiments.post_training.task_curation.datasets.lean import goedel_prover_v3 as lean_goedel_prover_v3
from experiments.post_training.task_curation.datasets.lean import lean_arena as lean_arena
from experiments.post_training.task_curation.datasets.lean import nemotron_lean_v4 as lean_nemotron_lean_v4
from experiments.post_training.task_curation.datasets.lean import numina as lean_numina
from experiments.post_training.task_curation.datasets.lean import openai_math as lean_openai_math
from experiments.post_training.task_curation.datasets.lean import proofs as lean_proofs
from experiments.post_training.task_curation.datasets.litmus import tasks as litmus
from experiments.post_training.task_curation.datasets.nemotron_ultra import components as nemotron_ultra
from experiments.post_training.task_curation.datasets.physical_engineerings_last_exam import (
    tasks as physical_engineerings_last_exam,
)
from experiments.post_training.task_curation.datasets.polaris import tasks as polaris
from experiments.post_training.task_curation.datasets.reasoning_gym import tasks as reasoning_gym
from experiments.post_training.task_curation.datasets.skyrl import code as skyrl_code
from experiments.post_training.task_curation.datasets.skyrl import hardmath as skyrl_hardmath
from experiments.post_training.task_curation.datasets.skyrl import ifeval as skyrl_ifeval
from experiments.post_training.task_curation.datasets.skyrl import math as skyrl_math
from experiments.post_training.task_curation.datasets.skyrl import mcq as skyrl_mcq
from experiments.post_training.task_curation.datasets.skyrl import preference as skyrl_preference
from experiments.post_training.task_curation.datasets.swe_rebench_v2 import sealed as swe_rebench_sealed
from experiments.post_training.task_curation.datasets.tasktrove import calendar as tasktrove_calendar
from experiments.post_training.task_curation.datasets.tasktrove import code as tasktrove_code
from experiments.post_training.task_curation.datasets.tasktrove import identity_following as tasktrove_identity_following
from experiments.post_training.task_curation.datasets.tasktrove import instruction_following as tasktrove_instructions
from experiments.post_training.task_curation.datasets.tasktrove import judged as tasktrove_judged
from experiments.post_training.task_curation.datasets.tasktrove import math as tasktrove_math
from experiments.post_training.task_curation.datasets.tasktrove import nl2bash as tasktrove_nl2bash
from experiments.post_training.task_curation.datasets.tasktrove import puzzles as tasktrove_puzzles
from experiments.post_training.task_curation.datasets.tasktrove import python_tests as tasktrove_python_tests
from experiments.post_training.task_curation.datasets.tasktrove import qa as tasktrove_qa
from experiments.post_training.task_curation.datasets.tasktrove import repositories as tasktrove_repositories
from experiments.post_training.task_curation.datasets.tasktrove import structured_outputs as tasktrove_structured_outputs
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge import (
    repaired as tasktrove_multichallenge_repaired,
)
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge import (
    sources as tasktrove_multichallenge,
)
from experiments.post_training.task_curation.source import GRANDFATHERED_MARINSKYRL_SOURCES, RlDataSource, TaskFormat


def all_sources() -> dict[str, RlDataSource]:
    evaluation_sources = {}
    for benchmark in evaluation_benchmarks().values():
        # Shot/chat variants share invocation IDs. Keep their defaults, plus separately
        # named populations such as MRCR's context bins.
        for source in (
            *benchmark.resolve(),
            *(source for variant in benchmark.variants for source in benchmark.build(variant)),
        ):
            evaluation_sources.setdefault(source.info.id, source)
    sources = [
        *evaluation_sources.values(),
        *evalchemy_served.sources(),
        acecode_89k.source(),
        *agent_world_model.sources(),
        leetcode_dataset.source(),
        *lego_review.sources(),
        *compact_bench.sources(),
        *skyrl_math.sources(),
        *skyrl_hardmath.sources(),
        *big_math.sources(),
        *deepmath.sources(),
        *fineproofs_rl.sources(),
        *physics_eval.sources(),
        *procedural_pile.sources(),
        *sqale2.sources(),
        *skyrl_code.sources(),
        *deepcoder_preview.sources(),
        *skyrl_ifeval.sources(),
        *skyrl_mcq.sources(),
        *skyrl_preference.sources(),
        *tasktrove_code.sources(),
        *tasktrove_python_tests.sources(),
        *tasktrove_nl2bash.sources(),
        *tasktrove_structured_outputs.sources(),
        *tasktrove_repositories.sources(),
        *crosscode_python.sources(),
        *decompile_eval.sources(),
        *binprey_x86_vectors.sources(),
        *tasktrove_math.sources(),
        *tasktrove_judged.sources(),
        *tasktrove_qa.sources(),
        *tasktrove_qa_releases.sources(),
        *tasktrove_calendar.sources(),
        *tasktrove_instructions.sources(),
        *tasktrove_multichallenge.sources(),
        *tasktrove_multichallenge_repaired.sources(),
        *tasktrove_puzzles.sources(),
        *tasktrove_identity_following.sources(),
        *lean_proofs.sources(),
        *physical_engineerings_last_exam.sources(),
        *lean_numina.sources(),
        *lean_goedel_prover_v3.sources(),
        *lean_openai_math.sources(),
        *lean_arena.sources(),
        *lean_nemotron_lean_v4.sources(),
        *lean_formalverse.sources(),
        *arc.sources(),
        *reasoning_gym.sources(),
        *nemotron_ultra.sources(),
        *cascade.sources(),
        nemo_structured.source(),
        nemo_mcqa.source(),
        *litmus.sources(),
        *litmus_v03.sources(),
        *lang_gap_multilingual.sources(),
        *lc_ordinality.sources(),
        *workplace.sources(),
        *facet_terminal.sources(),
        *fineenvs_repo2rlenv.sources(),
        *fweindel.sources(),
        *fineenvs_harbor.sources(),
        *fineenvs_tasksmith.sources(),
        *fineenvs_smoldata.sources(),
        *harbor_cohorts.sources(),
        *terminal_p1.sources(),
        *nemotron_terminal.sources(),
        *tmax_harbor.sources(),
        *openenv.sources(),
        *mmcircuiteval.sources(),
        litecoder.source(),
        terminal_lego.source(),
        *terminalhorizon.sources(),
        terminalworld.source(),
        *ultracyber.sources(),
        mcp_atlas_easy.source(),
        dolci_precise_if.source(dolci_precise_if.FILES),
        *ifbench.sources(),
        *structeval.sources(),
        *swebench_live_cpp.sources(),
        *swebench_live_multilang.sources(),
        *genomeqa.sources(),
        *swe_rebench_sealed.sources(),
        *swe_polybench.sources(),
        *terminus_pivot.sources(),
        *terminus_pivot_v2.sources(),
        *openresearcher_retained.sources(),
        *structure_closure.sources(),
        *termgrade.sources(),
        *thoughtcrime.sources(),
        *taskforge.sources(),
        *bixbench_instruction_following_fixes.sources(),
        *pdbthink_rl.sources(),
        *retroenv_curated.sources(),
        *seed155_bioreason.sources(),
        *seed155_c1.sources(),
        *seed155_c2_license_excluded.sources(),
        *seed155_dataworld.sources(),
        *seed155_diagrams.sources(),
        *seed155_envcommons.sources(),
        *seed155_lean_math.sources(),
        *seed155_license_excluded.sources(),
        *seed155_ready_pins.sources(),
        *seed155_tools.sources(),
        *seed155_vision.sources(),
        *six_gym_pg.sources(),
        *six_gym_sqlite.sources(),
        *rustevo2.sources(),
        *sciencecua.sources(),
        *pascal_dialects.sources(),
        *spreadsheet_rl.sources(),
        *nemo_tool_calls.sources(),
        *officerl_500.sources(),
        *polaris.sources(),
        *campaign_releases.sources(),
        *judged_sources.sources(),
        *rtl_single_rl_pool.sources(),
        *riscv_formal.sources(),
        *ibex_sva.sources(),
        *epfl_combinational.sources(),
        *openabc_d.sources(),
        *nemotron_math_proofs.sources(),
        *silicon_gym.sources(),
        *mujoco_control.sources(),
        *pyscf_chemistry.sources(),
        *openmm_md.sources(),
        *orfs_ibex_sky130.sources(),
        *circuit_training.sources(),
        *analoggym_amp_ldo.sources(),
        *qiskit_textbook.sources(),
        *pennylane_demos.sources(),
        *ultradata_rl_2609.sources(),
        *deprecated_p0.sources(),
        *unconverted.sources(),
    ]
    identifiers = [source.info.id for source in sources]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate RL source identifiers")
    return {source.info.id: source for source in sources}


def require_accepted_task_format(source: RlDataSource) -> None:
    """Reject an agentic source whose payload is not an accepted task format.

    New agentic sources must ingest TaskCompendium or Harbor task directories.
    MarinSkyRL's internal blend format is accepted only for the frozen
    grandfather list, so a new internal-format source fails selection.
    """
    if "agentic" not in source.info.tags:
        return
    task_format = source.info.task_format
    if task_format is None:
        raise ValueError(
            f"Agentic source {source.info.id} declares no task format; "
            "declare TaskFormat.TASKCOMPENDIUM or TaskFormat.HARBOR"
        )
    if task_format is TaskFormat.MARINSKYRL and source.info.id not in GRANDFATHERED_MARINSKYRL_SOURCES:
        raise ValueError(
            f"Agentic source {source.info.id} ingests MarinSkyRL's internal format and is not grandfathered"
        )


def runnable_sources() -> dict[str, RlDataSource]:
    """Available sources with dataset-owned execution, keyed by invocation name."""
    sources = [source for source in all_sources().values() if source.declaration.status == "Available"]
    for source in sources:
        require_accepted_task_format(source)
    names = [source.name for source in sources]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate RL pipeline names")
    return {source.name: source for source in sources}
