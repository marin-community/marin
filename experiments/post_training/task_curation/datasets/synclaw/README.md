# BioNeMo-SynClaw offline retrosynthesis environment

The `synclaw:v1` provider gives a Litmus Bench v0.3 Tier 7 retrosynthesis task the seven
BioNeMo-SynClaw v0.1.1 tools inside an offline actor image: `search_building_blocks`,
`similarity`, `mces`, `search_reaction_templates`, `simulate_reaction`,
`simulate_reverse_reaction` and `submit_pathway`. A row's `excluded_tools` removes all but the
required `submit_pathway`; the image carries the pinned SQLite database (501 reaction templates,
eMolecules 2026-12-01 orderable building blocks and 37 common reagents) and the building-block
fingerprint index. No tool request leaves the actor machine.

The tool contract and its state schema live in
[`taskcompendium.synclaw`](../../../../../lib/taskcompendium/src/taskcompendium/synclaw.py); the
rollout provider that keeps one `synclaw_runtime.tool` process per attempt lives in
[`rolloutengine.harness.synclaw`](../../../../../lib/rolloutengine/src/rolloutengine/harness/synclaw.py);
the actor policy in [`environment.py`](environment.py); the image build recipe in
[`RuntimeDockerfile`](RuntimeDockerfile), [`runtime.py`](runtime.py) and
[`scripts/synclaw_image.py`](../../scripts/synclaw_image.py); and the in-image guest protocol and
verifier replay in [`image_runtime/`](image_runtime/).

## Upstream pins and licenses

| Input | Revision | License |
| --- | --- | --- |
| `NVIDIA-BioNeMo/SynClaw` | `94305897e50e05143842b01d10d1942b277b1f82` (v0.1.1) | Apache-2.0 |
| Bundled reaction templates (501) | same revision | OpenMDW-1.1; ORD subset CC-BY-SA-4.0 |
| `eMolecules` orderable building blocks | `2026-12-01` parent catalog | eMolecules free monthly download; **not redistributable** |
| SynClaw common reagents (37) | same revision, `data/building_blocks/common_reagent_building_blocks.txt` | OpenMDW-1.1 |
| `nvidia/Nemotron-RL-litmus-bench-v0.3` | `dc6300b25841ff35b45242c9e4fda20790ca9c8b` | CC-BY-SA-4.0 + OpenMDW-1.1 |

`eMolecules` publishes the dated orderable building-block archive publicly at
`https://downloads.emolecules.com/orderbb/2026-12-01/parent.smi.gz` (archive SHA-256
`f8f2d8126148df0fabd53b75681360e18f9d6974e9821f1b7e66c86f2856dcf2`, 5,439,991 canonical
structures after conversion with RDKit 2026.3.2, output SHA-256
`cd0417d37ddb1421b0a50336a552d0b17c5e624cb17a693eeb211ceed7c49af5`), but BioNeMo-SynClaw's guidance and the provider's
terms prohibit redistributing raw or derived catalog files. The actor image therefore lives in a
**private** `cr.hf.co/open-athena/litmus-synclaw` repository; the Daytona training account has the
registry credential needed to pull it, while anonymous clients receive 401.

## Pinned artifacts

| Artifact | Location | Digest |
| --- | --- | --- |
| Actor and grader image | `cr.hf.co/open-athena/litmus-synclaw@sha256:1ffbc52ff7326bb34b98fbcbd17784407d6f6ac571f11286f2b2a89877edfe8f` | `sha256:1ffbc52ff7326bb34b98fbcbd17784407d6f6ac571f11286f2b2a89877edfe8f` |
| SQLite database | `/opt/synclaw/synclaw.sqlite` | `4781e2032679a20b62d80190e133e29461bf62bc00498c5cd743d28141832761` (3,171,352,576 bytes) |
| Served state | `/opt/synclaw/state.json` | `f1f3951a7e8383d4cf8ce4d73a9d9964b146e205b49d4066d2427557afd21e62` |
| Image push receipt | `s3://marin-us-east-02a/marin/scratch/atlas-manager/bionemo-synclaw/image/2026.12.24.1/push-receipt.json` | receipt |

The image's state file pins the same values every task repeats in its `synclaw:v1` requirement:

```json
{
  "implementation_revision": "94305897e50e05143842b01d10d1942b277b1f82",
  "synclaw_version": "0.1.1",
  "emolecules_release": "2026-12-01",
  "database_sha256": "4781e2032679a20b62d80190e133e29461bf62bc00498c5cd743d28141832761",
  "prompt_fingerprint": "aa06507088fa",
  "hide_target_building_block": true,
  "max_similarity_reward": 0.5
}
```

## Serving and grading

`synclaw_runtime.tool` reads one JSON request per line from stdin and writes one JSON observation
per line to stdout, keeping the loaded tool state and fingerprint index alive across the attempt.
Each request carries the task state; the guest rejects any state that differs from its immutable
`state.json`, blocks excluded tool names, and dispatches the call to SynClaw's own
`synclaw.rollout.loop.call_local_tool` with the target hidden from stock (`hide_target_building_block`).
`submit_pathway` validates each claimed step with RDKit and building-block grounding.

The `ScriptGrader` runs in a fresh `GraderMachine` from the same image and replays every
`submit_pathway` call in `/tests/conversation.json` through SynClaw with the target hidden from
stock. It selects the best accepted submission exactly as SynClaw's loop does and scores it as the
NeMo Gym verifier does: `1.0` for an exact reconstruction (`chem.matches_target`), else
`0.5 * similarity` for an accepted analogue, and `0.0` without an accepted submission. The target,
canonical target and budgets are in the verifier's private `meta.json`; the validation/test split
is never read.

## Rebuilding

`synclaw_image.py` stages the checked-in context from the pinned SynClaw archive, builds the SQLite
database with SynClaw's CLI, compiles a hash lock for the runtime pins, builds with Kaniko and pushes
the private image. Run it in a CoreWeave CPU Iris job with the dedicated HF write secret and the
public download/upload egress rules:

```bash
uv run iris --cluster=marin job run --no-wait --target-cluster cw-us-east-02a \
  --job-name atlas-synclaw-image --enable-extra-resources --cpu 16 --memory 64GB --disk 200GB \
  --egress-policy EGRESS_POLICY_ALLOWLIST \
  --egress-allow downloads.emolecules.com --egress-allow uploader.cr.hf.co --egress-allow '*.cwobject.com' \
  --secret-behavior isolate --secret-ref secret/tasks/users/me/hf-write \
  -- python -m experiments.post_training.task_curation.scripts.synclaw_image
```

The job writes a push receipt with the database digest, state, lock digest, pull check and an
in-container smoke of the tool server and verifier replay.
