# Candidate sources for chip-design and scientific-simulator RL

The ingest queue for sources that are not yet declared in
[`datasets/`](datasets/README.md). A row becomes a curation source when a worker
declares it, converts it, and runs it through the standard driver; nothing here
is a declaration. Rows are ordered by the cost of their grader and the leverage of what it can
reward: formal verification (a) and logic synthesis (b) first, because a proof or
an equivalence check is cheap and cannot be gamed, then the scientific simulators
(f, g), then physical design (c) and analog sizing (d), whose graders run a flow
or a full simulation. Tier (e) holds the evaluation benchmarks that only supply
decontamination references.

## Dispositions

Every row declares one disposition:

- `train`: converted tasks may enter training selections.
- `decontamination`: the benchmark's public text joins the decontamination
  references and never enters a training selection.
- `banned`: no tasks, no references; the row records why the source cannot be
  used so the decision is not re-litigated.

## License rule

The license in a row is the **data** license, not the tool's. Tool licenses do
not matter here: GPL, LGPL and BSD simulators and synthesizers are run, never
shipped, so `ngspice`, `magic`, `klayout`, `dolfinx` and the rest are fine at any
tool license. A dataset needs its own permissive license.

Ids are the lowercased SPDX ids or Hugging Face card ids that
`finestore.rl.licenses.ALLOWED_LICENSES` accepts, and each row's verdict is what
`finestore.rl.licenses.license_verdict` returns for its ids:

- `allowed`: every id is on the Blue Oak permissive list or is an
  attribution-only data license (CC BY, CC BY-SA, ODC-By, PDDL).
- `needs_review`: some id is not on that list, or none is stated (`missing`).
  **Doubt means ban**: the row is not a `train` row.
- `rejected`: a non-commercial or no-derivatives term.

`tests/test_chip_sim_candidates.py` re-derives every verdict from the policy, so
a row whose ids do not support its verdict fails the suite.

Pin a candidate at an immutable commit in its `upstream pin` cell before
declaring it; a moving branch is not a pin.

## Already registered (do not add rows for these)

These chip-design sources are already declared, so a row here would duplicate
one: `SiliconGym-Data`
([`datasets/silicon_gym.py`](datasets/silicon_gym.py)), `rtl-single-rl-pool`
([`datasets/rtl_single_rl_pool.py`](datasets/rtl_single_rl_pool.py)), and their
parents `CodeV-R1`, `VeriThoughts` and `VeriMM`, which those modules already
carry per-row license receipts for.

## Candidates

| source | tier | disposition | data license | verdict | environment | upstream pin | reward | reason | evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| riscv-formal | a | train | isc | allowed | chip-synthesis | YosysHQ/riscv-formal@c992aa61fdfe0846c5ed90324c596202a1c69b76 | property proved, failed, or a counterexample, from sby | SVA property suites and checkers for RISC-V cores; the wrapper, the checkers and the properties are all ISC in one repository | github.com/YosysHQ/riscv-formal LICENSE is ISC; README documents SBY as the checker |
| ibex-sva | a | train | apache-2.0 | allowed | chip-synthesis | lowRISC/ibex@35c95d7a1324bcb6cd0a89c4276949301e8b4823 | assertion holds, fails, or a counterexample, from sby over the bound files | Bound SVA files shipped with the Ibex core, under the core's own license, so assertion and design share provenance | github.com/lowRISC/ibex LICENSE is Apache-2.0; dv/sva holds the bound assertions |
| fveval | a | decontamination | apache-2.0 | allowed | chip-synthesis | NVlabs/FVEval@141afe7dcf03a0b86547b94657d9d610b6087724 | never training: benchmark text joins the decontamination references | Natural-language and design-to-SVA evaluation benchmark; its public text stays out of training like every other benchmark | github.com/NVlabs/FVEval LICENSE is Apache-2.0 (SPDX header in file) |
| assertionbench | a | banned | missing | needs_review | - | achieve-lab/assertion_data_for_LLM | not usable: no license is stated | 100 OpenCores designs with generated assertions; the repository has no license file, and the OpenCores designs it collects carry mixed per-design terms | api.github.com/repos/achieve-lab/assertion_data_for_LLM reports no license; no LICENSE file in the tree |
| epfl-combinational | b | train | mit | allowed | chip-synthesis | lsils/benchmarks@82d8cc6910419298e713a46644ed59fd3df53038 | Yosys/ABC area and delay against the published reference, plus an equivalence check | Combinational benchmark circuits with published reference synthesis results, which is the reference the reward compares against | github.com/lsils/benchmarks LICENSE is MIT |
| openabc-d | b | train | apache-2.0 bsd-3-clause cc-by-4.0 | allowed | chip-synthesis | NYU-MLDA/OpenABC@ecd7dde67740556eaf842ccab4dc941c348ad8f6 | AIG node count, area and delay against the recorded label, and recipe search | 29 permissive hardware IPs synthesized by 1500 recipes with AIG and PPA labels; the released archive is 1.4 TB, so ingest takes the initial-AIG and label subsets, not every intermediate AIG | github.com/NYU-MLDA/OpenABC LICENSE is BSD-3-Clause; the Zenodo record 6399454 and the NYU archive both state CC-BY-4.0 or BSD-3-Clause for the data |
| iscas-85-89 | b | banned | missing | needs_review | - | - | not usable: no license is stated | The 1985 and 1989 benchmark circuit sets circulate as netlists from academic papers with no license, so a redistribution cannot be justified | no LICENSE accompanies the ISCAS netlist distributions; only the provenance papers are public |
| qiskit-textbook-exercises | f | train | apache-2.0 | allowed | sim-quantum | Qiskit/textbook@aebdd2bc86ddb7a79dd8441d52c839d312ffafbb | state-preparation and unitary fidelity, or gate count and depth under an equivalence check, from Aer | Textbook chapters and exercises with worked circuits; the tasks ask for a circuit that reproduces the chapter's target, graded by simulation | github.com/Qiskit/textbook LICENSE is Apache-2.0; the earlier textbook states Apache-2.0 for materials and code |
| pennylane-demos | f | train | apache-2.0 | allowed | sim-quantum | PennyLaneAI/demos@2662aa0ebf754dc9718f3c105902b09b7d92586c | fidelity to the demo's target state, or optimiser convergence to a target expectation value | Tutorial demos with reference circuits and expectation values; the tasks ask for a circuit or ansatz that reaches the demo's target on default.qubit | github.com/PennyLaneAI/demos LICENSE is Apache-2.0 |
| qcircuitbench | f | decontamination | cc-by-4.0 | allowed | sim-quantum | EstelYang/QCircuitBench@bdeb8c4e7e64935e684cff604d6739415eec8329 | never training: benchmark text joins the decontamination references | NeurIPS Datasets and Benchmarks evaluation set for quantum algorithm design; the repository also declares training potential, but an evaluation benchmark stays out of training | github.com/EstelYang/QCircuitBench LICENSE is MIT for code; the paper's appendix A.4 states the dataset is CC BY 4.0 |
| qiskit-humaneval | f | decontamination | apache-2.0 | allowed | sim-quantum | qiskit-community/qiskit-human-eval@84d1cbcb4ecabd1b20818622541c6ad3de691d23 | never training: benchmark text joins the decontamination references | Evaluation dataset of Qiskit programming problems; hidden tests ship with it, so it is an eval set, not a task source | github.com/qiskit-community/qiskit-human-eval LICENSE is Apache-2.0 |
| scicode | g | decontamination | apache-2.0 | allowed | sim-physics | SciCode1/SciCode@4510f6a6aa27c43fad7b43da2c59602a86e88480 | never training: benchmark text joins the decontamination references | Scientific coding benchmark whose problems are checked by numeric simulation; an evaluation set, so only its text is used for filtering | huggingface.co/datasets/SciCode1/SciCode card license is apache-2.0 |
| mujoco-control-observables | g | train | apache-2.0 | allowed | sim-physics | google-deepmind/dm_control@45eab8c8187dcc87cb460cceb336c6da6a363226 | target joint state or trajectory cost within tolerance, from a seeded rollout | Boundary-control task family generated against dm_control's MuJoCo domains; the task text is written in this repository, so the data license is Marin's Apache-2.0 | github.com/google-deepmind/dm_control LICENSE is Apache-2.0; tasks generated here |
| pyscf-chemistry-observables | g | train | apache-2.0 | allowed | sim-physics | pyscf/pyscf@d01fdccd6cf0fc89179529f289c68f5b05ac7f3e | total energy, dipole or orbital gap within tolerance of a reference run | Electronic-structure task family: set up a molecule and method whose computed observable matches a pinned reference; task text is generated here | github.com/pyscf/pyscf LICENSE is Apache-2.0; tasks generated here |
| openmm-md-observables | g | train | apache-2.0 | allowed | sim-physics | openmm/openmm@4cdcf2b8ed3ca9471a14c1c8c1d08359dc091bab | potential energy or RMSD within tolerance after a short seeded run | Molecular-dynamics task family over OpenMM's CPU platform; task text is generated here | OpenMM's Licenses.txt gives MIT for the API, reference, CPU and application layers and LGPL for the CUDA, HIP, Metal and OpenCL platforms; CPU-only use |
| fenics-demos | g | banned | lgpl-3.0 | needs_review | - | FEniCS/dolfinx (tool only) | not usable as data: only the solver may be run | The FEniCS demo programs are LGPL-3.0, which is not an allowed data license; dolfinx itself may still be a grading tool for tasks generated here | github.com/FEniCS/dolfinx COPYING is LGPL-3.0 |
| orfs-ibex-sky130 | c | train | apache-2.0 bsd-3-clause | allowed | chip-layout | The-OpenROAD-Project/OpenROAD-flow-scripts@20253ba8421cf2d9e57001da128d8b7e37b40468 | post-route slack, area and power against the flow's reference, plus an equivalence check | The Ibex design in the sky130hd flow: the design is Apache-2.0 in its own repository and the flow scripts are BSD-3-Clause | ORFS LICENSE_BUILD_RUN_SCRIPTS is BSD-3-Clause and defers design licenses to each design; lowRISC/ibex LICENSE is Apache-2.0 |
| orfs-cva6 | c | banned | shl-0.51 | needs_review | - | The-OpenROAD-Project/OpenROAD-flow-scripts | not usable: Solderpad 0.51 is not an allowed data license | The CVA6 and PULPino designs in the flow are Solderpad Hardware License v0.51, which the policy does not list, and their sub-components mix BSD-3-Clause and Apache-2.0 | ORFS design notices state SHL-0.51 for the CVA6 and PULPino designs; nvidia/cvdp NOTICE lists the same terms |
| circuit-training | c | train | apache-2.0 | allowed | chip-layout | google-research/circuit_training@c417a3a13f40867b649c719c03daaf1b39a909bc | placement wirelength and congestion against the reference placement | Macro-placement environment and netlists released with the Circuit Training paper | github.com/google-research/circuit_training LICENSE is Apache-2.0 |
| analoggym-amp-ldo | d | train | bsd-3-clause | allowed | chip-layout | CODA-Team/AnalogGym@0a9d1390ade361e2b4a2d33181e22367edbb8afc | simulated gain, unity-gain frequency, phase margin, PSRR and dropout against the spec, from ngspice | The amplifier and LDO topologies that AnalogGym runs on ngspice with the open sky130 kit; the sky130 kit itself is Apache-2.0 | github.com/CODA-Team/AnalogGym LICENSE is BSD-3-Clause; the paper's Table 1 marks the amplifier and LDO rows as open-PDK and ngspice capable |
| analoggym-closed-pdk | d | banned | missing | needs_review | - | CODA-Team/AnalogGym | not usable: the testbenches need closed tools | The sensing-front-end, voltage-reference and PLL topologies need Spectre or HSPICE and closed process kits, so no reproducible open grading exists | the AnalogGym paper's Table 1 marks those rows with no open-source PDK |
| cvdp | e | decontamination | cc-by-4.0 apache-2.0 | allowed | chip-synthesis | nvidia/cvdp-benchmark-dataset v1.1.0 | never training: benchmark text joins the decontamination references | Agentic and non-agentic RTL design, verification and debug benchmark published in 2025; it is an evaluation set, and the release withholds reference solutions, so the row is decontamination only | huggingface.co/datasets/nvidia/cvdp-benchmark-dataset LICENSE gives CC BY 4.0 for the data and Apache-2.0 for code, with a per-datapoint NOTICE |
| verilog-eval | e | decontamination | mit | allowed | chip-synthesis | NVlabs/verilog-eval@c498220d0a52248f8e3fdffe279075215bde2da6 | never training: benchmark text joins the decontamination references | RTL generation benchmark with hidden testbenches; an evaluation set, never task data | github.com/NVlabs/verilog-eval LICENSE is MIT (NVIDIA, with the human-eval notice) |
| rtllm | e | decontamination | mit | allowed | chip-synthesis | hkust-zhiyao/RTLLM@51ed553d0ffd32797a1a0a13e051656bf302c81f | never training: benchmark text joins the decontamination references | RTL generation benchmark with reference designs and testbenches; an evaluation set, never task data | github.com/hkust-zhiyao/RTLLM LICENSE is MIT |

## Decontamination references

A `decontamination` row supplies public text, not tasks.
[`../../datakit/decontam/pinned_references.py`](../../datakit/decontam/pinned_references.py)
pins each reference by repository, revision, file, SHA-256 and record count, and
the pipeline refuses to run when a pin is missing or its bytes differ. Adding one
of these rows to that catalog is an in-region step: download the pinned file,
record its SHA-256 and record count, and extend `reference_catalog()` in the same
change. Prepare it from an Iris job, never from a workstation, because the
reference corpus is read where the decontamination pipeline runs.

## Environments

`environment` names a key in
[`datasets/environments.py`](datasets/environments.py), which registers it in
`BUILDABLE_ENVIRONMENTS` for the images build CLI. Each declaration installs only
its own toolchain and is sized for the disk of one Daytona sandbox
(`PER_SANDBOX_MAXIMUM` in `lib/shellbox/.../daytona/usage_cli.py`); the
`hpretl/iic-osic-tools` image is the source of the tool list, never a base image.
The layout image is the largest, so its first build must confirm the size.
The chip families build an image because they need system tools; the quantum and
physics stacks are exact Python pins that prepare a worker environment and pull
no image.

| key | tier | toolchain | where it runs |
| --- | --- | --- | --- |
| chip-synthesis | a, b | iverilog, Yosys, SBY, Verilator, cocotb, SMT solvers | built image |
| chip-layout | c, d | the same netlist toolchain plus OpenROAD, ngspice and the sky130 kit | built image |
| sim-quantum | f | qiskit-aer, Cirq, PennyLane, QuTiP | worker uv environment |
| sim-physics | g | numpy, scipy, PySCF, OpenMM, MuJoCo | worker uv environment |

Build one by identity prefix:

```bash
uv run python -m experiments.post_training.task_curation.images --identity IDENTITY
```
