---
license: other
pretty_name: CalibForge V1 rebuilt (TaskCompendium)
tags:
- agentic
- reinforcement-learning
- taskcompendium
- calibforge
task_categories:
- text-generation
language:
- en
---

# CalibForge V1 rebuilt

Release `2026.12.16.1` contains 1,294 TaskCompendium tasks for software-agent
reinforcement learning. The private Hub release holds the task data and audit
receipts. [Release files](https://huggingface.co/datasets/open-athena/calibforge-v4-rebuilt-taskcompendium-20261209/tree/883c460ade70afd067d2bca64886e754638368bd)

The upstream `smartie-continuation-20261016/calibforge` cohort is pinned at
`6a6429ccba098e11ea9f6297a70cb43a34670c0f`. The rebuild keeps task instructions,
fixtures and grader assertions, and stages files with their archived modes.
It lowers supported Dockerfile recipes onto digest-pinned bases and applies
the 115-task decontamination list from #10832. The release README records
earlier exclusions and the reasons for the 732 deferred tasks.

## Runtime and qualification

Recipe installs run during online setup. Big Mochi cuts egress before the solver
and grader start. Image builds carry grader dependencies and warm uvx environments.
The release uses 17 Daytona snapshot identities, measured by the production naming
function, including task-specific distro Python and the dedicated Torch and SciPy
images.

The tb2 agent uses its native image and setup to select Python. The grader runs
in a separate seeded virtual environment, and eight graders that explicitly use
distro Python get a task-specific layer. Grading takes place on the agent machine,
where the agent has root access and can modify grader files.

All 563 rebuilt tb2 tasks graded untouched workspaces at zero with exit code
zero and 5,868 executed tests. The receipts record the selected agent
interpreter and independent grader package resolution. The 735 other admitted
task specs match the preceding release byte-for-byte.

## Exclusions in this release

| Task | Reason |
| --- | --- |
| `contrastive_solver/software-engineering_20260513_204848_012` | the tests import RateLimiter and RateLimitManager, but the prompt never names the classes |
| `contrastive_solver/data-processing_20260603_181444_001` | the tests require support in source_systems and stripped title prefixes, while the prompt lists mainframe,crm,web and never mentions honorifics |
| `contrastive_solver/scientific-computing_20260611_210349_004` | the test normalises by the exact spherical shell volume, a convention the prompt does not state |
| `contrastive_solver/debugging_20260604_144210_002` | the grader executes dbread directly although the native archive ships it with mode 0644. The test also requires four rows, while the 32-byte payload fits four or eight rows and the prompt does not specify which header field is correct |
| `contrastive_solver/software-engineering_20260611_210349_005` | the prompt's gcc command omits zlib and the native setup deliberately excludes it. The offline grader unconditionally links with -lz |

## Artifacts

- `tasks.parquet` stores one TaskCompendium spec and its SHA-256 per task.
- `tb2-qualification.jsonl` records the executed-test receipts.
- `tb2-rebuild-manifest.json` records source digests, bake kinds, grader environments and setup needs.

The source tasks retain their upstream terms. The Marin rebuild code is Apache-2.0.
